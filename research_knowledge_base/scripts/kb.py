"""Build and check the curated JSONL catalog, source index and BibTeX."""
import argparse
import collections
import datetime as dt
import json
import re
import sqlite3
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LANES = ("ab", "ce", "d", "fg")
FIELDS = (
    "id title authors affiliations first_public version_date venue status identifier url "
    "artifacts tracks tier tier_reason ratings question method result relevance access "
    "reading verified locator note"
).split()
SCORES = ("relevance", "rigor", "transfer", "novelty", "reproducibility", "frontier")
EDGE_TYPES = "cite method extension compare support limit conflict hypothesis".split()
KEY = re.compile(r"[a-z][a-z0-9-]*")
ARXIV = re.compile(
    r"(?:arxiv[.:/ ]|/abs/|/pdf/|/html/)([0-9]{4}\.[0-9]{4,5}|[a-z.-]+/[0-9]{7})(?:v[0-9]+)?",
    re.I,
)
DOI = re.compile(r"10[.][0-9]{4,9}/[^\s;,<>]+", re.I)
UNKNOWN = {"unknown", "unverified"}


def read_jsonl(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
                rows.append(record)
            except ValueError as err:
                raise ValueError(f"{path}:{i}: {err}") from err
    return rows


def load(root):
    database = root / "database"
    papers = [p for lane in LANES if (p := database / f"{lane}.jsonl").is_file()]
    edges = [p for lane in (*LANES, "cross") if (p := database / f"relations-{lane}.jsonl").is_file()]
    return [row for p in papers for row in read_jsonl(p)], [row for p in edges for row in read_jsonl(p)]


def encode_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def title_key(title):
    normalized = unicodedata.normalize("NFKC", title).casefold()
    return "".join(c for c in normalized if c.isalnum())


def persistent_keys(record):
    keys = set()
    for value in (record.get("identifier", ""), record.get("url", ""), *record.get("aliases", [])):
        value = value.strip().lower().rstrip("/")
        keys.update("arxiv:" + m.group(1).lower() for m in ARXIV.finditer(value))
        keys.update("doi:" + m.group(0).rstrip(".)") for m in DOI.finditer(value))
        if value and value not in UNKNOWN:
            keys.add(value)
    return keys


def valid_date(value):
    if value in UNKNOWN:
        return True
    for form, fmt in [(r"\d{4}", "%Y"), (r"\d{4}-\d{2}", "%Y-%m"), (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d")]:
        if re.fullmatch(form, value):
            try:
                dt.datetime.strptime(value, fmt)
                return True
            except ValueError:
                return False
    return False


def validate(root, rows, edges):
    errors = []
    ids, titles, identities = set(), {}, {}
    seen_notes = set()
    for row in rows:
        key = row.get("id", "<missing>")
        missing = [field for field in FIELDS if field not in row]
        if missing:
            errors.append(f"{key}: missing {', '.join(missing)}")
            continue
        if not all(isinstance(row[field], str) for field in FIELDS if field not in ("ratings", "tracks")):
            errors.append(f"{key}: expected strings for scalar fields")
            continue
        if key in ids or not KEY.fullmatch(key):
            errors.append(f"{key}: duplicate or invalid ID")
        ids.add(key)
        for field in FIELDS:
            if field != "note" and isinstance(row[field], str) and not row[field].strip():
                errors.append(f"{key}: blank {field}")
        if row["identifier"] in UNKNOWN or not row["url"].startswith("https://"):
            errors.append(f"{key}: expected a primary HTTPS source and persistent identifier")
        for identity, index in [(title_key(row["title"]), titles), *((v, identities) for v in persistent_keys(row))]:
            if identity in index and index[identity] != key:
                errors.append(f"{key}: duplicate identity with {index[identity]} ({identity})")
            index[identity] = key
        if row["tier"] not in "S A B C".split():
            errors.append(f"{key}: invalid tier")
        tracks = row["tracks"]
        if not isinstance(tracks, list) or not tracks or any(c not in list("ABCDEFG") for c in tracks):
            errors.append(f"{key}: invalid tracks")
        if any(not valid_date(row[field]) for field in ("first_public", "version_date", "verified")):
            errors.append(f"{key}: invalid date")
        elif row["verified"] in UNKNOWN or len(row["verified"]) != 10:
            errors.append(f"{key}: expected a verification day")
        else:
            for field in ("first_public", "version_date"):
                if row[field] not in UNKNOWN and row[field] > row["verified"]:
                    errors.append(f"{key}: {field} later than verification")
            published, version = row["first_public"], row["version_date"]
            if published not in UNKNOWN and version not in UNKNOWN:
                if version[:len(published)] < published[:len(version)]:
                    errors.append(f"{key}: version before first public date")
        if row["access"] not in ("full-text", "partial", "abstract", "metadata"):
            errors.append(f"{key}: invalid access status")
        if row["reading"] not in ("deep", "targeted", "abstract", "metadata"):
            errors.append(f"{key}: invalid reading status")
        if row["reading"] == "deep" and (row["access"] != "full-text" or not row["note"]):
            errors.append(f"{key}: deep reading needs full text and a note")
        if row["note"]:
            note = PureNote(row["note"])
            if note is None or not (root / note).is_file() or note.stem != key or note in seen_notes:
                errors.append(f"{key}: missing, shared, or invalid note path {row['note']}")
            else:
                seen_notes.add(note)
                content = (root / note).read_text(encoding="utf-8-sig")
                if key not in content or not re.search(r"https://", content):
                    errors.append(f"{key}: note should state ID and link to a primary source")
        ratings = row["ratings"]
        if not isinstance(ratings, dict) or set(ratings) != set(SCORES):
            errors.append(f"{key}: expected six rating dimensions")
        else:
            for score, value in ratings.items():
                if not isinstance(value, str) or (
                    value != "unknown" and not re.fullmatch(r"[0-5]\|\s*\S.{2,}", value)
                ):
                    errors.append(f"{key}: invalid rating evidence for {score}")
    seen_edges = set()
    for edge in edges:
        a, b, kind = (edge.get(field) for field in ("from", "to", "type"))
        key = (a, b, kind)
        if a not in ids or b not in ids or a == b or kind not in EDGE_TYPES:
            errors.append(f"invalid edge {key}")
        if key in seen_edges:
            errors.append(f"duplicate edge {key}")
        if not all(isinstance(edge.get(field), str) and edge[field].strip() for field in ("evidence", "locator")):
            errors.append(f"{key}: missing relation evidence or locator")
        elif kind == "cite" and not re.search(r"https://", edge["locator"]):
            errors.append(f"{key}: citation edges need primary referencing URL and locator")
        seen_edges.add(key)
    for directory in ("reviews", "roadmaps", "topics", "research_gaps", "papers", "industry"):
        for path in (root / directory).rglob("*.md"):
            for ref in re.findall(r"\[@([a-z][a-z0-9-]*)\]", path.read_text(encoding="utf-8-sig")):
                if ref not in ids:
                    errors.append(f"{path.relative_to(root)}: unknown citation {ref}")
    return errors


def PureNote(value):
    path = Path(value)
    if len(path.parts) == 2 and path.parts[0] in {"papers", "industry"} and path.suffix == ".md":
        return path
    return None


def bib_text(value):
    return "".join({"\\": r"\textbackslash{}", "%": r"\%", "&": r"\&", "_": r"\_",
                    "#": r"\#", "{": r"\{", "}": r"\}"}.get(c, c) for c in value)


def bib_entry(row):
    authors = re.split(r"\s+and\s+|\s*[;、]\s*", row["authors"])
    if len(authors) == 1 and ", " in authors[0]:
        authors = authors[0].split(", ")
    fields = {"title": row["title"], "author": " and ".join(authors), "howpublished": row["venue"],
              "url": row["url"], "note": row["identifier"] + " · " + row["status"]}
    if row["first_public"] not in UNKNOWN:
        fields["year"] = row["first_public"][:4]
    if doi := DOI.search(row["identifier"]):
        fields["doi"] = doi.group(0)
    if arxiv := ARXIV.search(row["identifier"]):
        fields.update(archivePrefix="arXiv", eprint=arxiv.group(1))
    rendered = [f"  {key} = {{{bib_text(value)}}}" for key, value in fields.items()]
    rendered[0] = f"  title = {{{{{bib_text(row['title'])}}}}}"
    return "@misc{" + row["id"] + ",\n" + ",\n".join(rendered) + "\n}\n"


def outputs(rows, edges):
    sorted_rows = sorted(rows, key=lambda row: row["id"])
    source = ["# 原始来源索引", "", "由结构化主库生成。访问状态对应本次实际读取范围。", "",
              "| 文献 ID | 主来源 | 读取 | 定位 |", "| --- | --- | --- | --- |"]
    for row in sorted_rows:
        title = row["title"].replace("|", r"\|").replace("[", r"\[").replace("]", r"\]")
        locator = row["locator"].replace("|", r"\|").replace("\n", " ")
        note = row["note"]
        key = f"[{row['id']}](../{note})" if note else row["id"]
        source.append(f"| {key} | [{title}]({row['url']}) | {row['reading']} | {locator} |")
    return {
        "database/papers.jsonl": encode_rows(sorted_rows),
        "database/relations.jsonl": encode_rows(sorted(edges, key=lambda e: (e["from"], e["to"], e["type"]))),
        "bibliography/library.bib": "\n".join(bib_entry(row) for row in sorted_rows),
        "sources/index.md": "\n".join(source) + "\n",
    }


def relational_check(rows, edges):
    with sqlite3.connect(":memory:") as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("CREATE TABLE paper(id TEXT PRIMARY KEY, tier TEXT NOT NULL)")
        db.execute("CREATE TABLE relation(src TEXT REFERENCES paper, dst TEXT REFERENCES paper, "
                   "kind TEXT NOT NULL, PRIMARY KEY(src,dst,kind))")
        db.executemany("INSERT INTO paper VALUES (?,?)", [(r["id"], r["tier"]) for r in rows])
        db.executemany("INSERT INTO relation VALUES (?,?,?)", [(e["from"], e["to"], e["type"]) for e in edges])
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite relational integrity check failed")


def summarize(rows, edges):
    return {
        "records": len(rows), "tiers": dict(collections.Counter(r["tier"] for r in rows)),
        "deep": [r["id"] for r in rows if r["reading"] == "deep"], "edges": len(edges),
        "edge_types": dict(collections.Counter(e["type"] for e in edges)),
        "tracks": dict(collections.Counter(t for r in rows for t in r["tracks"])),
        "reading": dict(collections.Counter(r["reading"] for r in rows)),
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--phase1", action="store_true", help="enforce Phase 1 coverage and numeric targets")
    args = parser.parse_args()
    root = args.root
    rows, edges = load(root)
    errors = validate(root, rows, edges)
    if not rows:
        errors.append("no curated records")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    summary = summarize(rows, edges)
    if args.phase1 and (len(rows) < 100 or sum(r["tier"] in ("S", "A") for r in rows) < 30
                        or len(summary["deep"]) < 15 or set(summary["tracks"]) != set("ABCDEFG") or not edges):
        parser.exit(1, "Phase 1 catalog targets unmet\n" + json.dumps(summary) + "\n")
    relational_check(rows, edges)
    for name, data in outputs(rows, edges).items():
        path = root / name
        if args.command == "build":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data, encoding="utf-8", newline="\n")
        elif not path.is_file() or path.read_text(encoding="utf-8") != data:
            errors.append(f"missing or stale generated artifact: {name}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    run()
