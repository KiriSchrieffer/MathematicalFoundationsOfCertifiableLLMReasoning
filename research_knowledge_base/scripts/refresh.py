"""Stage arXiv discoveries and revision checks without changing curated notes or records."""
import argparse
import datetime as dt
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from kb import ARXIV, ROOT, load, persistent_keys, title_key


API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
PAGE_SIZE = 50


def parse_atom(raw):
    feed = ET.fromstring(raw)
    if feed.tag != "{" + NS["a"] + "}feed":
        raise ValueError("expected arXiv Atom feed")
    rows = []
    for entry in feed.findall("a:entry", NS):
        def field(name):
            return " ".join(entry.findtext(f"a:{name}", default="", namespaces=NS).split())
        url = field("id")
        match = ARXIV.search(url)
        if not match:
            raise ValueError(f"unexpected arXiv response entry: {url or field('title')}")
        revision = re.search(r"v([0-9]+)$", url)
        published, updated = (dt.datetime.fromisoformat(field(name)).date().isoformat()
                              for name in ("published", "updated"))
        rows.append({"identifier": "arxiv:" + match.group(1), "version": int(revision[1]) if revision else None,
                     "url": url.replace("http://", "https://", 1), "title": field("title"),
                     "authors": [n.text for n in entry.findall("a:author/a:name", NS)],
                     "first_public": published, "version_date": updated,
                     "categories": [tag.attrib["term"] for tag in entry.findall("a:category", NS)]})
    return rows, int(feed.findtext("o:totalResults", default=str(len(rows)), namespaces=NS))


def fetch(params):
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "CertifiableReasoningKB/1.0"})
    with urllib.request.urlopen(request, timeout=25) as response:
        return response.read(4_000_000), url


def fetch_live(query, since, through, records, max_pages):
    earliest = (dt.date.fromisoformat(since) + dt.timedelta(days=1)).strftime("%Y%m%d")
    latest = dt.date.fromisoformat(through).strftime("%Y%m%d")
    search = f"({query}) AND submittedDate:[{earliest}0000 TO {latest}2359]"
    rows, endpoints, identifiers = [], [], set()
    for r in records:
        identifiers.update(k[6:] for k in persistent_keys(r) if k.startswith("arxiv:"))

    def retrieve(params):
        if endpoints:
            time.sleep(3.1)
        raw, url = fetch(params)
        endpoints.append(url)
        page, total = parse_atom(raw)
        rows.extend(page)
        return page, total

    exhausted = False
    for page_number in range(max_pages):
        start = PAGE_SIZE * page_number
        page, total = retrieve({"search_query": search, "sortBy": "submittedDate",
                                "sortOrder": "descending", "start": start, "max_results": PAGE_SIZE})
        if not page or start + len(page) >= total:
            exhausted = True
            break
    ids = sorted(identifiers)
    for start in range(0, len(ids), PAGE_SIZE):
        batch = ids[start:start + PAGE_SIZE]
        retrieve({"id_list": ",".join(batch), "max_results": len(batch)})
    returned_ids = {r["identifier"][6:] for r in rows}
    return rows, {"mode": "live", "discovery_exhausted": exhausted, "requests": endpoints,
                  "version_ids_requested": len(ids), "missing_version_ids": sorted(identifiers - returned_ids)}


def classify(items, rows, edges, since, through):
    identities, titles = {}, {}
    for row in rows:
        identities.update((key, row) for key in persistent_keys(row))
        titles[title_key(row["title"])] = row
    groups = {"new": [], "revised": [], "pending": []}
    newest = {}
    for item in items:
        if item["version_date"] > through:
            continue
        key = item["identifier"]
        prev = newest.get(key)
        rank = item["version_date"], item["version"] or 0
        if not prev or rank > (prev["version_date"], prev["version"] or 0):
            newest[key] = item
    for key, item in sorted(newest.items()):
        known = identities.get(key)
        if known:
            old = known["version_date"]
            new = item["version_date"]
            if new <= since:
                continue
            if len(old) != 10:
                groups["pending"].append({**item, "local_id": known["id"],
                                          "reason": "precise local revision date unknown"})
            elif new > old:
                related = sorted({e["to"] if e["from"] == known["id"] else e["from"] for e in edges
                                  if known["id"] in (e["from"], e["to"])})
                groups["revised"].append({**item, "local_id": known["id"], "old_version_date": old,
                                          "review_tracks": known["tracks"], "related_ids": related,
                                          "actions": ["verify altered claims and locators", "review edges and topic placement",
                                                      "evaluate knock-on effects on reviews and gaps"]})
            elif new == old and (item["version"] or 0) > 1:
                version = known.get("arxiv_version")
                if version is None or item["version"] > version:
                    groups["pending"].append({**item, "local_id": known["id"],
                                              "reason": "check possible same-day arXiv revision"})
        elif since < item["first_public"] <= through or since < item["version_date"] <= through:
            same_title = titles.get(title_key(item["title"]))
            if same_title:
                groups["pending"].append({**item, "local_id": same_title["id"],
                                          "reason": "same normalized title, confirm alias or distinct work"})
            elif item["first_public"] > since:
                groups["new"].append({**item, "actions": ["verify primary source and relevance",
                                                         "assign topics and propose edges"]})
    return groups


def write_immutable(directory, prefix, payload):
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    path = directory / f"{prefix}-{hashlib.sha256(data).hexdigest()[:16]}.json"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"unexpected digest collision: {path}")
    return path


def archive_payload(root, as_of, rows, edges):
    research_dirs = ("papers", "industry", "topics", "reviews", "research_gaps", "roadmaps")
    documents = {}
    for name in research_dirs:
        for path in sorted((root / name).rglob("*.md")):
            documents[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8-sig")
    return {"as_of": as_of, "papers": rows, "relations": edges, "documents": documents}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    discover = commands.add_parser("discover")
    discover.add_argument("--since", required=True)
    discover.add_argument("--through", required=True)
    source = discover.add_mutually_exclusive_group(required=True)
    source.add_argument("--atom", type=Path, help="saved Atom feed, including test fixtures")
    source.add_argument("--query", help="arXiv query language, e.g. ti:transformer AND abs:certification")
    discover.add_argument("--max-pages", type=int, default=3)
    archive = commands.add_parser("archive")
    archive.add_argument("--as-of", required=True)
    args = parser.parse_args()
    rows, edges = load(args.root)
    if not rows:
        parser.error("the local catalog is empty")
    if args.command == "archive":
        dt.date.fromisoformat(args.as_of)
        path = write_immutable(args.root / "logs" / "history", args.as_of,
                               archive_payload(args.root, args.as_of, rows, edges))
        print(path)
        return
    if dt.date.fromisoformat(args.since) >= dt.date.fromisoformat(args.through) or args.max_pages < 1:
        parser.error("expected since < through and positive max-pages")
    if args.atom:
        items, total = parse_atom(args.atom.read_bytes())
        provenance = {"mode": "saved-atom", "source": args.atom.name, "entries": len(items),
                      "feed_total": total}
    else:
        try:
            items, provenance = fetch_live(args.query, args.since, args.through, rows, args.max_pages)
        except (urllib.error.URLError, TimeoutError) as err:
            parser.exit(1, f"arXiv API request failed: {err}. Retry with API access or use --atom.\n")
    changes = classify(items, rows, edges, args.since, args.through)
    payload = {"since_exclusive": args.since, "through_inclusive": args.through,
               "query": args.query, "provenance": provenance, **changes}
    path = write_immutable(args.root / "logs" / "updates", args.through, payload)
    print(json.dumps({"report": str(path), **{k: len(v) for k, v in changes.items()}}))


if __name__ == "__main__":
    main()
