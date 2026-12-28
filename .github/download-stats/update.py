"""Update the download-stats worktree. Run with Python 3.9+ and gh.

sources.json is the reviewed list of releases. For GitHub, record exact asset
IDs and names, never whole releases. Each initial value is a fallback until
the corresponding page has been refreshed successfully.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

MIN_DOWNLOADS = 1000  # exclusive, applied to a page, not to each file
HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def public_api(url):
    # No GitHub credentials on external hosts.
    request = Request(url, headers={"Accept": "application/json",
                                   "User-Agent": "model-download-statistics/1.0"})
    with urlopen(request, timeout=18) as response:
        return json.load(response)


def get_counts(page):
    url = urlsplit(page["url"])
    path = url.path.strip("/")
    host = url.hostname
    if host == "github.com":
        owner, repo, _, _, tag = path.split("/")
        data = json.loads(subprocess.check_output(
            ["gh", "api", f"repos/{owner}/{repo}/releases/tags/{tag}"],
            timeout=25, stderr=subprocess.PIPE))
        if data["tag_name"] != tag:
            raise ValueError("unexpected release")
        assets = {str(a["id"]): a for a in data["assets"]}
        result = {}
        for key, name in page["weights"].items():
            if assets[key]["name"] != name:
                raise ValueError("asset changed")
            result[key] = assets[key]["download_count"]
        return result
    if host == "huggingface.co":
        dataset = path.startswith("datasets/")
        repo = path.removeprefix("datasets/")
        kind = "datasets" if dataset else "models"
        data = public_api(f"https://huggingface.co/api/{kind}/{repo}?expand%5B%5D=downloadsAllTime")
        if data["id"].casefold() != repo.casefold():
            raise ValueError("unexpected Hugging Face repository")
        count = data["downloadsAllTime"]
    elif host == "modelscope.cn":
        data = public_api("https://modelscope.cn/openapi/v1/" + path)["data"]
        if data["id"].casefold() != path.removeprefix("models/").casefold():
            raise ValueError("unexpected ModelScope repository")
        count = data["downloads"]
    elif host == "civitai.com":
        version = parse_qs(url.query)["modelVersionId"][0]
        data = public_api("https://civitai.com/api/v1/" + path)
        item = next(v for v in data["modelVersions"] if str(v["id"]) == version)
        count = item["stats"]["downloadCount"]
    else:
        raise ValueError("unrecognized source")
    return {"downloads": count}


def valid(counts, keys):
    return (isinstance(counts, dict) and bool(counts) and counts.keys() == keys
            and all(type(x) is int and x >= 0 for x in counts.values()))


def refresh(page, previous, today, fetch=get_counts, attempts=3):
    """Only replace a page when *all* tracked counters can be verified."""
    before = previous["counts"]
    for attempt in range(attempts):
        try:
            counts = fetch(page)
            if not valid(counts, before.keys()):
                raise ValueError("invalid or incomplete counts")
            if any(counts[key] < before[key] for key in before):
                raise ValueError("cumulative count decreased")
            return {"date": today, "counts": counts}
        except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError,
                AttributeError, StopIteration,
                subprocess.SubprocessError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
    print(f"::warning::Kept {previous['date']} counts for {page['url']} ({reason[:90]})")
    return {**previous, "retained": True}


def update(config, previous, today, fetch=get_counts, attempts=3):
    pages = config["pages"]
    if not pages or len({p["url"] for p in pages}) != len(pages):
        raise ValueError("missing or duplicate source pages")
    if previous and previous["project"] != config["project"]:
        raise ValueError("wrong project cache")
    old = previous["pages"] if previous else {}
    seen = set()
    for page in pages:
        ids = page.get("weights", {})
        if ids and (seen.intersection(ids) or ids.keys() != page["initial"].keys()):
            raise ValueError("duplicate or unseeded GitHub asset")
        seen.update(ids)
        if not valid(page["initial"], ids.keys() if ids else {"downloads"}):
            raise ValueError("invalid seed")

    def one(page):
        key = page["url"]
        last = old.get(key, {"date": config["baseline"], "counts": page["initial"]})
        if not valid(last["counts"], page["initial"].keys()):
            raise ValueError("invalid cached counters for " + key)
        return key, refresh(page, last, today, fetch, attempts)

    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = dict(pool.map(one, pages))
    return {"project": config["project"], "pages": pages}


def included(config, state):
    rows = []
    for page in config["pages"]:
        entry = state["pages"][page["url"]]
        value = sum(entry["counts"].values())
        if value > MIN_DOWNLOADS:
            rows.append((page, entry, value))
    return sorted(rows, key=lambda row: -row[2])


def source_name(url):
    host = urlsplit(url).hostname
    if host == "github.com":
        return "GitHub · " + urlsplit(url).path.split("/")[1]
    return {"modelscope.cn": "ModelScope", "huggingface.co": "Hugging Face",
            "civitai.com": "Civitai"}[host]


def details(project, rows, total):
    original = sum(value for page, _, value in rows if page["kind"] == "Original weights")
    breakdown = (f"Original weights and mirrors · **{original:,}** &nbsp; · &nbsp; Community models · **{total - original:,}**"
                 if original and total > original else "")
    lines = [f"# {project} model downloads", "",
             f"**{total:,} downloads** · [Back to {project}](https://github.com/zhengchen1999/{project})",
             "", "Only tracked pages with more than 1,000 downloads are included. "
             "Select a model to open its release page.", "",
             "| Model | Source | Downloads | Last verified |", "| --- | --- | ---: | --- |"]
    if breakdown:
        lines[3:3] = ["", breakdown]
    for page, entry, count in rows:
        url = page["url"]
        date = entry["date"] + (" (cached)" if entry.get("retained") else "")
        lines.append(f"| [{page['model']}]({url}) | {source_name(url)} | {count:,} | {date} |")
    lines += [f"| **Total** | | **{total:,}** | |", ""]
    if any(e.get("retained") for _, e, _ in rows):
        lines += ["Cached entries keep the last verified count until the next successful check.", ""]
    if project == "DOVE":
        lines += ["The roll-ai mirror hosts DOVE weights in a Hugging Face dataset repository. "
                  "Its all-time download count differs from the monthly count shown on the page.", ""]
    else:
        lines += [f"This total includes original weights, community derivatives and other models using "
                  f"the {project} architecture. GitHub totals include only the weight files listed below.", ""]
    lines += ["Multiple formats and repeated requests can count separately. "
              "These figures do not measure unique users or completed transfers.", ""]
    files = [(p, e) for p, e, _ in rows if "weights" in p]
    if any("civitai.com/" in p["url"] for p, _, _ in rows):
        lines += ["Civitai counts are specific to the linked version.", ""]
    if files:
        lines += ["## GitHub weight files", "", "| File | Downloads |", "| --- | ---: |"]
        for page, entry in files:
            for key, name in page["weights"].items():
                lines.append(f"| [`{name}`]({page['url']}) | {entry['counts'][key]:,} |")
        lines.append("")
    return "\n".join(lines)


def badge(project, total):
    label = "Model downloads" if project == "DOVE" else "Model family downloads"
    value = f"{total:,}"
    left = 112 if project == "DOVE" else 145
    right = 12 + 7 * len(value)
    width = left + right
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="20" role="img" aria-label="{label}: {value}">
  <title>{label}: {value}</title>
  <clipPath id="r"><rect width="{width}" height="20" rx="3"/></clipPath>
  <g clip-path="url(#r)"><rect width="{left}" height="20" fill="#555"/><rect x="{left}" width="{right}" height="20" fill="#087f76"/></g>
  <g fill="#fff" font-family="Verdana,DejaVu Sans,sans-serif" font-size="11" text-anchor="middle">
    <text x="{left / 2:g}" y="14">{label}</text>
    <text x="{left + right / 2:g}" y="14">{value}</text>
  </g>
</svg>
'''


def write_results(dest, config, state):
    project = config["project"]
    rows = included(config, state)
    total = sum(r[2] for r in rows)
    outputs = {"counts.json": json.dumps(state, indent=2, ensure_ascii=False) + "\n",
               "downloads.svg": badge(project, total),
               "DOWNLOADS.md": details(project, rows, total)}
    dest.mkdir(parents=True, exist_ok=True)
    for name, body in outputs.items():
        (dest / name).write_text(body, encoding="utf-8")
    failed = sum(bool(e.get("retained")) for e in state["pages"].values())
    print(f"{project}: {total:,} downloads, {len(rows)} qualifying pages, {failed} cached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="download-stats worktree")
    dest = parser.parse_args().output
    config = read_json(HERE / "sources.json")
    cache = dest / "counts.json"
    previous = read_json(cache) if cache.exists() else None
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    state = update(config, previous, today)
    write_results(dest, config, state)


if __name__ == "__main__":
    main()
