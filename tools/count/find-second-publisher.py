#!/usr/bin/env python3
"""Find GGUF publishers other than bartowski whose files can be checked.

Looks at the most-downloaded GGUF repositories on Hugging Face and lists the
ones that publish the three inputs a rebuild needs:
  1. a full-precision GGUF file (bf16, f16 or f32)
  2. a calibration file (imatrix)
  3. the llama.cpp build used, named on the model card (bNNNN)

Read-only: it only downloads repository listings and model cards.
Usage: python3 find-second-publisher.py [--top N] [--exclude AUTHOR ...]
"""
import argparse
import collections
import datetime
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

API = ("https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1"
       "&limit={limit}&expand[]=siblings&expand[]=downloads&expand[]=gguf")
FULL = re.compile(r"(?i)(^|[-_./])(bf16|f16|fp16|f32)([-_.]|$)")
BUILD = re.compile(r"llama\.cpp[^\n]{0,200}?\b(b\d{4,5})\b")


def fetch(url, headers=False):
    args = ["curl", "-4", "-gsfL", "--max-time", "120"]
    if headers:
        args.append("-D-")
    return subprocess.run(args + [url], capture_output=True, check=True).stdout.decode("utf8", "replace")


def list_repos(top):
    """Return the top N GGUF repositories, following Hugging Face's page links."""
    repos, url = [], API.format(limit=min(top, 1000))
    while url and len(repos) < top:
        raw = fetch(url, headers=True)
        head, _, body = raw.rpartition("\r\n\r\n")
        repos += json.loads(body)
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', head)
        url = nxt.group(1) if nxt else None
    return repos[:top]


def inputs(repo):
    files = [s["rfilename"] for s in repo.get("siblings", [])]
    ggufs = [f for f in files if f.lower().endswith(".gguf")
             and "mmproj" not in f.lower() and "imatrix" not in f.lower()]
    full = [f for f in ggufs if FULL.search(f)]
    imatrix = [f for f in files if "imatrix" in f.lower()]
    return bool(full), bool(imatrix)


def card_build(repo_id):
    try:
        text = fetch(f"https://huggingface.co/{repo_id}/raw/main/README.md")
    except subprocess.CalledProcessError:
        return "ERROR"
    m = BUILD.search(text)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=1000, help="how many repositories to check (default 1000)")
    ap.add_argument("--exclude", nargs="*", default=["bartowski"], help="publishers to leave out")
    a = ap.parse_args()

    me = open(__file__, "rb").read()
    print("find-second-publisher.py, sha256", hashlib.sha256(me).hexdigest())
    print("run at", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    print(f"checking the top {a.top} GGUF repositories on Hugging Face, leaving out: {', '.join(a.exclude)}")
    print()

    repos = list_repos(a.top)
    rows = []
    for rank, r in enumerate(repos, 1):
        author = r["id"].split("/")[0]
        full, imatrix = inputs(r)
        if author in a.exclude or not (full and imatrix):
            continue
        params = ((r.get("gguf") or {}).get("total") or 0) / 1e9
        rows.append([rank, r["id"], r.get("downloads", 0), params, None])
    with ThreadPoolExecutor(6) as ex:
        for row, build in zip(rows, ex.map(card_build, [row[1] for row in rows])):
            row[4] = build

    ready = [r for r in rows if r[4] and r[4] != "ERROR"]
    no_build = [r for r in rows if not r[4]]
    errors = [r for r in rows if r[4] == "ERROR"]

    print(f"repositories checked: {len(repos)}")
    print(f"publish full-precision and imatrix files: {len(rows)}")
    print(f"  ...and name the llama.cpp build on the card (all three inputs): {len(ready)}")
    print(f"  ...but no llama.cpp build on the card: {len(no_build)}")
    if errors:
        print(f"  model card could not be read: {len(errors)}")
    print()

    def table(title, items):
        print(title)
        if not items:
            print("  none")
        for rank, rid, dl, p, build in items:
            size = f"{p:.1f}B" if p else "size unknown"
            print(f"  #{rank:<5} {rid:<60} {dl:>9} downloads  {size:<12} {build or '-'}")
        print()

    table("ALL THREE INPUTS (candidates for a second-publisher rebuild):", ready)
    by_author = collections.Counter(r[1].split("/")[0] for r in ready)
    print("by publisher:", ", ".join(f"{k} {v}" for k, v in by_author.most_common()) or "none")
    print()
    table("FULL-PRECISION AND IMATRIX, NO BUILD ON THE CARD (would need asking):", no_build[:30])
    if len(no_build) > 30:
        print(f"  ...and {len(no_build) - 30} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
