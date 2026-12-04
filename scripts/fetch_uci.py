"""Download the UCI Roman Urdu Data Set (id 458, CC BY 4.0) and write data/raw/roman_urdu.csv.

The UCI file has no header row and some rows carry a trailing empty column.
This script keeps the first two fields (comment, sentiment), adds a header and
records the SHA-256 of the downloaded archive in data/raw/SOURCE.json.
Standard library only.
"""
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/458/roman+urdu+data+set.zip"
OUT = Path("data/raw/roman_urdu.csv")


def to_rows(raw: bytes):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    rows = []
    for rec in csv.reader(io.StringIO(text)):
        if len(rec) < 2:
            continue
        comment, label = rec[0].strip(), rec[1].strip()
        if comment.lower() in ("comment", "text") and label.lower() in ("sentiment", "label"):
            continue  # a header row, if there is one
        if comment and label:
            rows.append((comment, label))
    return rows


def main(url: str = URL) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "roman-robust research (github.com/MHKhan50)"})
    with urllib.request.urlopen(req, timeout=120) as f:
        blob = f.read()
    sha = hashlib.sha256(blob).hexdigest()
    zf = zipfile.ZipFile(io.BytesIO(blob))
    members = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt")) and not n.startswith("__MACOSX")]
    if not members:
        sys.exit(f"no CSV in the archive: {zf.namelist()}")
    rows = to_rows(zf.read(members[0]))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comment", "sentiment"])
        w.writerows(rows)
    labels = {}
    for _, lab in rows:
        labels[lab] = labels.get(lab, 0) + 1
    meta = {"source": url, "doi": "10.24432/C58325", "licence": "CC BY 4.0", "archive_sha256": sha,
            "member": members[0], "rows": len(rows), "raw_labels": labels}
    (OUT.parent / "SOURCE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
