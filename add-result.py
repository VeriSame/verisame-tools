#!/usr/bin/env python3
"""Put a finished rebuild on verisame.com: charts, home page entry, result page, preview, then publish.

  python3 add-result.py MODEL RUN              for example: bartowski-nemotron-bolt-e4b run1
  python3 add-result.py MODEL RUN --mismatch   also accept a file that is not a whole-file match

MODEL is a settings file in models/, without ".conf". RUN is the run name you gave verify-gguf.sh
or verify-convert.sh.
Nothing goes live until you type "publish" after looking at the preview.
The note add-a-result.md explains each step.
"""
import argparse
import datetime
import getpass
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

import yaml

PROJECT = pathlib.Path(__file__).resolve().parent
CHECKER = PROJECT / "tools/ggufcheck.py"
GEMS = PROJECT / ".preview-gems"
PORT = 4000


def die(message):
    sys.exit(f"ERROR: {message}")


def settings(path):
    """Read a models/*.conf file the same way the verify scripts do: as shell settings."""
    names = "WORK_NAME REPO REVISION NAME QUANTS MODEL_DIR LLAMA_TAG LLAMA_COMMIT SHA256SUMS RECIPE_PATH " \
            "TARGET_SHA256 ORIG_REPO DISCLOSED NOT_DISCLOSED NO_IMATRIX IMATRIX_PATH QUANT_SOURCE_TAG " \
            "METHOD SOURCE_REPO SOURCE_REVISION CONVERTER_REPO CONVERTER_COMMIT CONVERTER ORIGINAL_TEXT ABOUT " \
            "NOT_SHOWN LICENCES FAMILY FAMILY_TITLE FAMILY_MAKER FAMILY_ABOUT FAMILY_MORE MODEL_TITLE MODEL_ABOUT " \
            "CONVERSIONS THREADS TARGET_REPO TARGET_REVISION ORIG_REVISION".split()
    script = 'set -e; . "$1"; shift; for n in "$@"; do printf "%s\\0" "${!n:-}"; done'
    done = subprocess.run(["bash", "-c", script, "_", str(path), *names], capture_output=True, text=True)
    if done.returncode:
        die(f"could not read {path}: {done.stderr.strip()}")
    return dict(zip(names, done.stdout.split("\0")))


def read_compare(path):
    """Turn a compare.txt written by ggufcheck.py into facts."""
    if not path.is_file():
        die(f"no comparison found: {path}")
    text = path.read_text()
    want = {
        "published": r"^published  ([0-9a-f]{64})  (\d+) bytes$",
        "rebuilt": r"^rebuilt    ([0-9a-f]{64})  (\d+) bytes$",
        "tensors": r"^tensors    (\d+)/(\d+) identical$",
        "metadata": r"^metadata   (\d+)/(\d+) identical$",
    }
    facts = {}
    for key, pattern in want.items():
        found = re.search(pattern, text, re.M)
        if not found:
            die(f"{path} has no '{key}' line, so this run has no usable verdict")
        facts[key] = found.groups()
    result = re.search(r"^RESULT     (.+)$", text, re.M)
    results = {"MATCH, whole file": "matched", "NO MATCH": "different"}
    line = result.group(1) if result else ""
    facts["result"] = "tensors" if line.startswith("MATCH, tensors only") else results.get(line)
    if not facts["result"]:
        die(f"{path} has no verdict: {line or 'no RESULT line'}")
    same_hash = facts["published"][0] == facts["rebuilt"][0]
    if same_hash != (facts["result"] == "matched"):
        die(f"{path} contradicts itself: its hashes and its verdict disagree")
    # Differences outside the tensors. A changed chat template or hidden data must never read as a match.
    after = text.split("\nmetadata ", 1)[1]
    facts["other"] = re.findall(r"^  DIFFERS  (.+)$", after, re.M)
    return facts


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def check_files(jobs):
    """Both files must still be the ones that were compared. A changed label can keep the same size."""
    for published, rebuilt, _, f in jobs:
        for path, (digest, _) in ((published, f["published"]), (rebuilt, f["rebuilt"])):
            if not path.is_file() or file_sha256(path) != digest:
                die(f"{path} is missing or has changed since the comparison")


def read_attempts(work, quant):
    """Describe every conversion run of this file, also failed and interrupted ones, oldest first."""
    found = []
    for run_dir in work.iterdir():
        if not run_dir.is_dir() or run_dir.name in ("packed", "inputs", "source", "published", "image"):
            continue
        record, status = run_dir / "used/run.txt", run_dir / "used/status.txt"
        text = record.read_text() if record.is_file() else ""
        state = status.read_text().strip() if status.is_file() else "unfinished"
        reason = re.search(r"^reason: (.+)$", text, re.M)
        packages = run_dir / "used/image-build/environment.txt"
        versions = re.findall(r"^(Python \S+|(?:gguf|numpy|onnx)==\S+)$",
                              packages.read_text() if packages.is_file() else "", re.M)
        report, details = run_dir / f"{quant}-compare.txt", []
        if not state.startswith("finished"):
            result = "Stopped before it finished, no verdict"
        elif report.is_file():
            facts = read_compare(report)
            result = {"matched": "Whole file matched", "tensors": "Tensors match, whole file differs",
                      "different": "Different"}[facts["result"]]
            details = re.findall(r"^  (?:DIFFERS  |(?=\.\.\. and ))(.+)$", report.read_text(), re.M)
            result += f"; {facts['tensors'][0]} of {facts['tensors'][1]} tensors identical"
        elif (run_dir / f"{quant}-compare-error.txt").is_file():
            result = "The comparison failed, no verdict"
        else:
            result = "The conversion failed, no verdict"
        order = (record if record.is_file() else run_dir).stat().st_mtime_ns
        found.append((order, {"run": run_dir.name, "versions": ", ".join(versions) or "not recorded",
                                         "reason": reason.group(1) if reason else "not recorded",
                                         "result": result, "details": details}))
    return [attempt for _, attempt in sorted(found, key=lambda item: item[0])]


def day(moment, short=True):
    return f"{moment.day} {moment:%b %Y}" if short else f"{moment.day} {moment:%B %Y}"


def slug(text):
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")


def original(inputs):
    """Look for a finished verify-lineage.sh run on the same full-precision file."""
    for conf in sorted((PROJECT / "models").glob("*.conf")):
        s = settings(conf)
        if not s["TARGET_SHA256"] or s["TARGET_SHA256"] not in inputs:
            continue
        reports = sorted((PROJECT / "runs" / s["WORK_NAME"]).glob("*/compare.txt"), key=lambda p: p.stat().st_mtime)
        if reports:
            facts = read_compare(reports[-1])
            if facts["published"][0] != s["TARGET_SHA256"]:
                die(f"{reports[-1]} compared a different file than {conf.name} names")
            same, total = facts["tensors"]
            texts = {"matched": "Matched byte for byte",
                     "tensors": "Tensors match, but the whole file does not",
                     "different": f"Not a full match: {same} of {total} tensors identical"}
            moment = datetime.datetime.fromtimestamp(reports[-1].stat().st_mtime)
            # "rounding" is for a difference whose cause is known. Only a person can write that, in _data/files.yml.
            return {"original": "matched" if facts["result"] == "matched" else "different",
                    "original_text": texts[facts["result"]], "original_date": day(moment)}, (conf, s, reports[-1].parent)
    return {"original": "unchecked", "original_text": "Not checked"}, None


def straight_from_original(found, main):
    """The files that a verify-lineage.sh run made straight from the original model, as (type, file, paths, facts)."""
    if not found or not found[1]["CONVERSIONS"]:
        return []
    conf_path, conf, run_dir = found
    snapshot = run_dir / "used" / conf_path.name
    if not snapshot.is_file():
        die(f"the run did not save its settings: {snapshot}")
    then = settings(snapshot)
    moved = [n for n in ("CONVERSIONS", "THREADS", "ORIG_REPO", "ORIG_REVISION", "LLAMA_COMMIT") if then[n] != conf[n]]
    if moved:
        die(f"{conf_path.name} has changed since {run_dir.name} ({', '.join(moved)}); run verify-lineage.sh again first")
    if (conf["TARGET_REPO"], conf["TARGET_REVISION"]) != (main["REPO"], main["REVISION"]):
        die(f"{conf_path.name} names another published repository or revision than the compressed file's settings")
    files = []
    for i, line in enumerate(filter(str.strip, conf["CONVERSIONS"].splitlines())):
        name, target, sha = line.split()[:3]
        facts = read_compare(run_dir / ("compare.txt" if i == 0 else f"compare-{name.removesuffix('.gguf')}.txt"))
        if facts["published"][0] != sha:
            die(f"{name}: the compared file is not the one named in {conf_path.name}")
        kind = " ".join(part for part in name.removesuffix(".gguf").replace(main["NAME"], "").split("-") if part)
        files.append((kind, name, PROJECT / "runs" / conf["WORK_NAME"] / target, run_dir / name, facts))
    return files


def check_family(site, conf, model):
    """Return the model's family, and what must still be written for a new family or a new model."""
    if not (site / "_families").is_dir():
        die("this website copy has no family pages yet")
    family, new = conf["FAMILY"], {}
    known = ", ".join(sorted(p.stem for p in (site / "_families").glob("*.md")))
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", family):
        die(f"add FAMILY to the settings file, in small letters. Families on the site: {known}")
    page = site / "_families" / f"{family}.md"
    if not page.exists():
        missing = [n for n in ("FAMILY_TITLE", "FAMILY_MAKER", "FAMILY_ABOUT") if not conf[n]]
        if missing:
            die(f"{family} is a new family, so the settings file also needs {', '.join(missing)}. "
                f"If that is a typing mistake, the families on the site are: {known}")
        lines = {"title": conf["FAMILY_TITLE"], "maker": conf["FAMILY_MAKER"], "about": conf["FAMILY_ABOUT"]}
        if conf["FAMILY_MORE"]:
            lines["more"] = conf["FAMILY_MORE"]
        new[page] = "---\n" + "".join(f"{k}: {json.dumps(v, ensure_ascii=False)}\n" for k, v in lines.items()) + "---\n"
    models = site / "_data/models.yml"
    if model not in (yaml.safe_load(models.read_text()) or {}):
        missing = [n for n in ("MODEL_TITLE", "MODEL_ABOUT") if not conf[n]]
        if missing:
            die(f"{model} is new on the site, so the settings file also needs {' and '.join(missing)}")
        q = lambda text: json.dumps(text, ensure_ascii=False)
        new[models] = models.read_text().rstrip("\n") + \
            f"\n{q(model)}: {{title: {q(conf['MODEL_TITLE'])}, about: {q(conf['MODEL_ABOUT'])}}}\n"
    return family, new


def clean(data, source):
    """Take local paths out of a file, and stop if the computer's user name is still in it."""
    data = data.replace(str(PROJECT).encode(), b"<project>").replace(str(pathlib.Path.home()).encode(), b"~")
    if re.search(rb"\b" + re.escape(getpass.getuser().encode()) + rb"\b", data):
        die(f"{source} still contains your computer user name after cleaning; look at it before publishing")
    return data


def find_recordings(run, hashes, extra):
    """Find the asciinema recordings of this run in logs/: they show its name and a published file's hash."""
    found = {}
    extra = [path.resolve() for path in extra]   # shown first, in the order given
    for path in [*extra, *(p for p in sorted((PROJECT / "logs").glob("*.cast")) if p not in extra)]:
        try:
            data = path.read_bytes()
            events = [json.loads(line) for line in data.splitlines()[1:] if line.strip()]
            shown = "".join(e[2] for e in events if e[1] == "o")
        except (OSError, ValueError, IndexError, TypeError) as problem:
            if path in extra:
                die(f"could not read the recording {path}: {problem}")
            print(f"skipped {path.name}: not a complete recording")
            continue
        if path not in extra and not (f"== {run} " in shown and any(h in shown for h in hashes)):
            continue
        # A path can be split over two events, where cleaning cannot see it. Check the text as a viewer reads it.
        data = clean(data, path)
        shown = "".join(e[2] for e in map(json.loads, data.splitlines()[1:]) if e[1] == "o")
        clean(shown.encode(), path)
        if str(pathlib.Path.home()) in shown:
            die(f"{path} shows a local folder path that could not be removed")
        found[path.name] = data
    return found


def collect_evidence(run_dir, only_known=False):
    """Read the run's logs and scripts, without model files, and take out local paths. Logs may hold raw bytes."""
    files = {}
    known = re.compile(r"used/.+|[^/]+-(rebuild\.log|compare\.txt|compare-error\.txt|tamper-test\.txt)")
    for source in sorted(run_dir.rglob("*")):
        if source.is_dir() or ".gguf" in source.name:
            continue
        # A failed converter can leave anything behind, so take only the files verify-convert.sh writes.
        if only_known and not known.fullmatch(source.relative_to(run_dir).as_posix()):
            continue
        if source.stat().st_size > 5_000_000:
            die(f"{source} is too large to publish as evidence; move it out of the run folder first")
        files[source.relative_to(run_dir)] = clean(source.read_bytes(), source)
    return files


def write_page(folder, conf, run_dir, moment, entries, facts, method, model_id, evidence, casts, attempts, straight, found):
    """Write the result page and copy its evidence, without model files or local paths."""
    for run, files in evidence.items():
        for name, data in files.items():
            target = folder / "runs" / run / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    for name, data in casts.items():
        (folder / "recordings").mkdir(parents=True, exist_ok=True)
        (folder / "recordings" / name).write_bytes(data)
    licence = next(iter(sorted(folder.parent.glob("*/LICENSE.txt"))), None)
    if licence and not (folder / "LICENSE.txt").exists():
        shutil.copy(licence, folder / "LICENSE.txt")

    page = folder / "README.md"
    if page.exists():
        print(f"kept your existing page: {page}")
        return
    model, e0 = entries[0]["model"], entries[0]
    words = {"matched": "**Matched**, whole file", "tensors": "**Tensors match**, whole file differs",
             "different": "**Different**"}
    rows = "\n".join(f"| {e['type']} | {f['tensors'][0]}/{f['tensors'][1]} | {f['metadata'][0]}/{f['metadata'][1]} "
                     f"| {words[f['result']]} |" for e, f in zip(entries, facts))
    hashes = "\n".join(f"{f['published'][0]}  published {e['type']}\n{f['rebuilt'][0]}  rebuilt {e['type']}"
                       for e, f in zip(entries, facts))
    inputs = "\n".join(line for line in conf["SHA256SUMS"].splitlines() if "  published/" not in line)
    others = [f"- **{e['type']}:** {item}" for e, f in zip(entries, facts) for item in f["other"]]
    differences = "\n## Differences outside the tensors\n\n" + "\n".join(others) + "\n" if others else ""
    review = "\n**Awaiting review.** This result is not a whole-file match, and no outside reviewer has confirmed it " \
             "yet.\n" if any(f["result"] != "matched" for f in facts) else ""
    watch = "\n## Watch it run\n\nTerminal recordings, with long pauses shortened to 2 seconds.\n\n" + "\n\n".join(
        f"[Recording: {name[:-5]}](recordings/{name})" for name in casts) + "\n" if casts else ""
    if method == "convert":
        page.write_text(convert_page(conf, run_dir, moment, model, e0, model_id, folder, attempts,
                                     rows, hashes, inputs, differences, review, watch))
        return
    direct = ""
    if straight:
        names = [f"`{name}`" for _, name, *_ in straight]
        direct = f"\nI made {', '.join(names)} straight from the original model, " \
                 f"[{found[1]['ORIG_REPO']}](https://huggingface.co/{found[1]['ORIG_REPO']}/tree/{found[1]['ORIG_REVISION']}), " \
                 f"with `verify-lineage.sh` and llama.cpp commit `{found[1]['LLAMA_COMMIT']}`. The evidence is in " \
                 f"`runs/original-{found[2].name}/`.\n"
    how = {"recipe": "with the compression type of each tensor set one by one",
           "plain": "with llama.cpp's standard settings"}[method]
    label = "Not disclosed" if conf["NOT_DISCLOSED"] else "Not disclosed, read from the file itself"
    folder_row = "" if conf["NO_IMATRIX"] else \
        f"| Calibration file path | `{conf['IMATRIX_PATH']}` |\n" if conf["IMATRIX_PATH"] else \
        f"| Folder path | `{conf['MODEL_DIR']}` |\n"
    tag = conf["QUANT_SOURCE_TAG"]
    source_row = f"| Changed source file | bartowski's own `llama-quant.cpp`, from tag " \
                 f"[`{tag}`](https://github.com/bartowski1182/quantization-config/tree/{tag}/llama.cpp) |\n" if tag else ""
    page.write_text(f"""# {model}: rebuilt from its published inputs

By Daniel Andrei R. Garcia, working with AI coding agents.\\
Rebuilt: {day(moment, False)}.
{review}
## Result

I rebuilt {e0['publisher']}'s compressed files {how}, and compared them with the published files.

| File | Tensors identical | Metadata identical | Result |
| --- | --- | --- | --- |
{rows}
{direct}{differences}
**Traced to the original model:** {e0['original_text']}.
{watch}
## What the rebuild used

| | |
| --- | --- |
| Repository | [{conf['REPO']}](https://huggingface.co/{conf['REPO']}) |
| Revision | `{conf['REVISION']}` |
| llama.cpp | `{conf['LLAMA_TAG']}`, commit `{conf['LLAMA_COMMIT']}` |
{source_row}{folder_row}| Disclosed by the publisher | {e0['disclosed']} |
| {label} | {e0['not_disclosed']} |

```text
{hashes}

{inputs}
```

## What this does not show

- That the model is safe, or how it was trained.
- Who made the published files.
- That the same result would happen on another type of processor.

## Evidence

[`runs/{run_dir.name}/`](https://github.com/VeriSame/verisame.github.io/tree/main/{folder.relative_to(folder.parents[1])}/runs/{run_dir.name}) holds the comparison, the rebuild log and, in `used/`, the exact script, checker,
settings and build details. Model files are not included. Local folder paths were replaced with `<project>`.

To repeat it, download the same revision and run `verify-gguf.sh setup {model_id}`, then
`verify-gguf.sh rebuild {model_id} NEW_NAME {method}`.

## Licence

The scripts are licensed under the [Apache License 2.0](LICENSE.txt). This text and the results are licensed under
[Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). © {moment.year} Daniel Andrei R. Garcia.
""")


def convert_page(conf, run_dir, moment, model, entry, model_id, folder, attempts,
                 rows, hashes, inputs, differences, review, watch):
    """The result page for a file rebuilt with a conversion script (verify-convert.sh)."""
    listed = []
    for a in attempts:
        listed.append(f"- **`{a['run']}`:** {a['result']}. Versions: {a['versions']}. Reason: {a['reason']}.")
        listed += [f"  - Differs: {item}" for item in a["details"]]
    tried = "\n".join(listed)
    source = f"https://huggingface.co/{conf['SOURCE_REPO']}/tree/{conf['SOURCE_REVISION']}"
    script = f"https://github.com/{conf['CONVERTER_REPO']}/blob/{conf['CONVERTER_COMMIT']}/{conf['CONVERTER']}"
    means = "These inputs, with the package versions I chose, can produce the published file. That does not prove " \
            "that the publisher made it this way.\n" if entry["result"] == "matched" else ""
    return f"""# {model}: rebuilt from its published inputs

By Daniel Andrei R. Garcia, working with AI coding agents.\\
Rebuilt: {day(moment, False)}.
{review}
{conf['ABOUT']}

## Result

I ran the conversion script from {conf['CONVERTER_REPO']} on the inputs named in the published file, and compared the new file with
the published one.

| File | Tensors identical | Metadata identical | Result |
| --- | --- | --- | --- |
{rows}

{means}{differences}
**Traced to the original model:** {entry['original_text']}.
{watch}
## What the rebuild used

| | |
| --- | --- |
| Published file | [{conf['REPO']}](https://huggingface.co/{conf['REPO']}), revision `{conf['REVISION']}` |
| Rebuilt from | [{conf['SOURCE_REPO']}]({source}), revision `{conf['SOURCE_REVISION']}` |
| Rebuilt with | [`{conf['CONVERTER']}`]({script}) in {conf['CONVERTER_REPO']}, commit `{conf['CONVERTER_COMMIT']}` |
| Disclosed by the publisher | {entry['disclosed']} |
| Not disclosed | {entry['not_disclosed']} |

```text
{hashes}

{inputs}
```

## Every attempt

{tried}

## What this does not show

- That the model is safe.
{conf['NOT_SHOWN']}
- Who made the published file.
- That the same result would happen on another type of processor.

## Evidence

[`runs/`](https://github.com/VeriSame/verisame.github.io/tree/main/{folder.relative_to(folder.parents[1])}/runs) holds every attempt: its logs, its comparison if it got that far and, in `used/`, the exact script, checker,
settings and build details. Model files are not included. Local folder paths were replaced with `<project>`.

To repeat it, run `verify-convert.sh setup {model_id}`, then `verify-convert.sh rebuild {model_id} NEW_NAME`.

## Licences

{conf['LICENCES']}

VeriSame's scripts are licensed under the [Apache License 2.0](LICENSE.txt). This text and the results are licensed under
[Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). © {moment.year} Daniel Andrei R. Garcia.
"""


def append(path, entry):
    """Add one entry at the end, keeping comments and hand edits above it."""
    lines = [f"{'- ' if i == 0 else '  '}{k}: {json.dumps(v, ensure_ascii=False)}" for i, (k, v) in enumerate(entry.items())]
    text = path.read_text()
    path.write_text(text.rstrip("\n") + "\n" + "\n".join(lines) + "\n")
    yaml.safe_load(path.read_text())


def git(site, *args, check=True):
    done = subprocess.run(["git", "-C", str(site), *args], capture_output=True, text=True)
    if check and done.returncode:
        die(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout.rstrip("\n")


def changed(site):
    out = git(site, "status", "--porcelain", "--untracked-files=all", "--no-renames")
    return [line[3:].strip('"') for line in out.splitlines()]


def check_leftovers(site, jobs, model, families, page):
    """Stop if the site folder holds unpublished changes of another result. They must never go live with this one."""
    def entries(name, old):
        return yaml.safe_load(git(site, "show", f"HEAD:_data/{name}.yml") if old else
                              (site / f"_data/{name}.yml").read_text()) or []

    unsent = git(site, "log", "--format=%h %s", "origin/main..HEAD")
    if unsent:
        die("publish/site has commits that are not online yet, and publishing would send them too:\n  "
            + "\n  ".join(unsent.splitlines()) + "\nLook at them, then run 'git push' in publish/site if they may go live")
    hashes, charts = {f["published"][0] for *_, f in jobs}, {chart for _, _, chart, _ in jobs}
    before, now = entries("files", True), entries("files", False)
    pages = {page} | {e["rebuilt_details"] for e in now if e["sha256"] in hashes and "rebuilt_details" in e}
    found = [f"_data/files.yml: {e['model']} {e['type']}" for e in [*(e for e in now if e not in before),
             *(e for e in before if e not in now)] if e["sha256"] not in hashes]
    before, now = entries("writeups", True), entries("writeups", False)
    found += [f"_data/writeups.yml: {e['title']}" for e in [*(e for e in now if e not in before),
              *(e for e in before if e not in now)] if e["url"] not in pages]
    before, now = dict(entries("models", True)), dict(entries("models", False))
    found += [f"_data/models.yml: {k}" for k in {**before, **now} if before.get(k) != now.get(k) and k != model]
    for name in changed(site):
        path = pathlib.PurePosixPath(name)
        if (name.startswith("results/") and not name.startswith(tuple(pages))
                or name.startswith("_families/") and path.stem not in families
                or name.startswith(("_data/tensors/", "_includes/charts/")) and path.stem not in charts):
            found.append(name)
    if found:
        die("publish/site holds unpublished changes that do not belong to this result:\n  "
            + "\n  ".join(dict.fromkeys(found)) + "\nPublish that result first, or set it aside with "
            "'git stash push --include-untracked' in publish/site. See add-a-result.md")


def preview(site, port):
    """Build with GitHub's own page builder and serve it on this computer only."""
    if not (GEMS / "jekyll.rb").is_file():
        die("the preview tools are missing; see 'If the preview does not start' in add-a-result.md")
    env = dict(os.environ, GEM_HOME=str(GEMS), GEM_PATH=str(GEMS), PAGES_REPO_NWO="VeriSame/verisame.github.io")
    for name in [n for n in env if n.startswith("BUNDLE_") or n == "RUBYOPT"]:
        del env[name]
    out = PROJECT / (".preview-site" if port == PORT else f".preview-site-{port}")
    out.mkdir(exist_ok=True)
    log = open(out.with_suffix(".log"), "w")
    server = subprocess.Popen(["ruby", str(GEMS / "jekyll.rb"), "serve", "-s", str(site), "-d", str(out), "--no-watch",
                               "--host", "127.0.0.1", "--port", str(port)], cwd=PROJECT, env=env, stdout=log, stderr=log)
    address = f"http://localhost:{port}/"
    for _ in range(60):
        if server.poll() is not None:
            die(f"the preview did not start; see {log.name}. Is something else using port {port}?")
        try:
            page = urllib.request.urlopen(address, timeout=5).read().decode()
            # Another program could own the port, so wait for our own server to say it is running.
            if "Server running" in pathlib.Path(log.name).read_text():
                return server, address, page
        except OSError:
            pass
        time.sleep(1)
    server.terminate()
    die(f"the preview did not start in time; see {log.name}")


def family_pages(address, families, end=""):
    """The text of these family pages, joined. Every checked file's hash is on its family page."""
    return "".join(urllib.request.urlopen(f"{address}models/{name}/{end}", timeout=20).read().decode()
                   for name in sorted(families))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("run")
    p.add_argument("--mismatch", action="store_true", help="accept a result that is not a whole-file match")
    p.add_argument("--cast", type=pathlib.Path, action="append", default=[], metavar="FILE",
                   help="also embed this recording, for example of the setup")
    p.add_argument("--site", type=pathlib.Path, default=PROJECT / "publish/site", help=argparse.SUPPRESS)
    p.add_argument("--port", type=int, default=PORT, help=argparse.SUPPRESS)
    a = p.parse_args()
    site = a.site.resolve()
    for word in (a.model, a.run):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", word):
            die(f"bad name: {word}")
    conf_path = PROJECT / "models" / f"{a.model}.conf"
    if not conf_path.is_file():
        die(f"no settings file: {conf_path}")
    conf = settings(conf_path)
    if not conf["QUANTS"]:
        die(f"{conf_path.name} is not a rebuild settings file (it has no QUANTS)")
    work = PROJECT / "runs" / conf["WORK_NAME"]
    run_dir = work / a.run
    if not (run_dir / "used/run.txt").is_file():
        die(f"no finished run here: {run_dir}")
    if git(site, "branch", "--show-current") != "main":
        die("the site folder is not on its main branch")
    git(site, "fetch", "--quiet")
    if git(site, "rev-list", "HEAD..origin/main"):
        die("the live site has newer changes; run 'git pull' in publish/site first")
    before = set(changed(site))

    print("== 1/4 Check the run")
    used = (run_dir / "used/run.txt").read_text()
    method = re.search(r"^method: (recipe|plain|convert)$", used, re.M)
    if not method:
        die(f"{run_dir / 'used/run.txt'} does not say which method was used")
    method = method.group(1)
    if (method == "convert") != (conf["METHOD"] == "convert"):
        die(f"{conf_path.name} and the run disagree about the method")
    if method == "convert":
        # The page must describe what this run used, not what the settings file says today.
        snapshot = run_dir / "used" / conf_path.name
        if not snapshot.is_file():
            die(f"the run did not save its settings: {snapshot}")
        then = settings(snapshot)
        moved = [n for n in "WORK_NAME REPO REVISION NAME QUANTS SHA256SUMS SOURCE_REPO SOURCE_REVISION CONVERTER_REPO "
                 "CONVERTER_COMMIT CONVERTER".split() if then[n] != conf[n]]
        if moved:
            die(f"{conf_path.name} has changed since this run ({', '.join(moved)}); rebuild under a new name first")
        status = run_dir / "used/status.txt"
        if not status.is_file() or not re.fullmatch(r"finished, exit code [013]\s*", status.read_text()):
            die(f"{a.run} did not finish with a verdict")
    started = re.search(r"^started: (\S+ \S+) UTC$", used, re.M).group(1)
    moment = datetime.datetime.fromisoformat(started + "+00:00").astimezone()
    sums = dict(reversed(line.split(None, 1)) for line in conf["SHA256SUMS"].splitlines())
    model = conf["NAME"].split("_", 1)[-1]
    publisher = conf["REPO"].split("/")[0]
    listed = yaml.safe_load((site / "_data/files.yml").read_text()) or []
    trace, found = original({h for path, h in sums.items() if path.startswith("inputs/")})
    if conf["ORIGINAL_TEXT"] and trace["original"] == "unchecked":
        trace["original_text"] = conf["ORIGINAL_TEXT"]
    page = f"results/{moment:%Y-%m-%d}-{slug(model)}/"
    straight = straight_from_original(found, conf) if method != "convert" else []
    if straight:
        trace["original_details"] = page
    family, new_files, families = None, {}, set()
    entries, facts, jobs = [], [], []
    for quant in conf["QUANTS"].split():
        file = f"{conf['NAME']}-{quant}.gguf"
        f = read_compare(run_dir / f"{quant}-compare.txt")
        published, rebuilt = work / "published" / file, run_dir / file
        if f["published"][0] != sums.get(f"published/{file}"):
            die(f"{quant}: the compared file is not the one named in {conf_path.name}")
        if f["result"] != "matched" and not a.mismatch:
            hint = " It was made without the recipe: was it only a test that had to fail?" if method == "plain" else ""
            die(f"{quant} is not a whole-file match ({f['tensors'][0]}/{f['tensors'][1]} tensors).{hint}\n"
                "       Contact the publisher and look into it first. To show it anyway, marked as awaiting review, "
                "add --mismatch")
        chart = f"{slug(model)}-{slug(quant)}"
        if any(e["chart"] == chart and e["sha256"] != f["published"][0] for e in listed):
            chart = f"{slug(publisher)}-{chart}"   # another publisher's copy of the same model
        jobs.append((published, rebuilt, chart, f))
        old = next((e for e in listed if e["sha256"] == f["published"][0]), None)
        if old:
            if old.get("result") != f["result"]:
                die(f"{model} {quant} is already on the page with another result; edit _data/files.yml yourself")
            print(f"{model} {quant}: already on the page; its entry stays as it is")
            families.add(old["family"])
            continue
        if not family:
            family, new_files = check_family(site, conf, model)
            families.add(family)
        if any(e["chart"] == chart for e in listed):
            die(f"another file already uses the chart name {chart}")
        disclosed = ["llama.cpp version", "full-precision file", "calibration file"]
        entry = {"model": model, "family": family, "type": quant, "publisher": publisher,
                 "size": f"{int(f['published'][1]) / 1e9:.2f} GB", "tensors": int(f["tensors"][1]),
                 "tensors_same": int(f["tensors"][0]), "chart": chart, "result": f["result"],
                 "url": f"https://huggingface.co/{conf['REPO']}/blob/{conf['REVISION']}/{file}",
                 "sha256": f["published"][0], "rebuilt": day(moment), "rebuilt_details": page, **trace}
        if f["result"] != "matched":
            entry.update(rebuilt_sha256=f["rebuilt"][0], review="awaiting")
            if f["other"]:
                entry["other_differences"] = "; ".join(f["other"])
        if conf["RECIPE_PATH"]:
            disclosed.append("per-tensor types")
        entry["disclosed"] = ", ".join(disclosed)
        entry["not_disclosed"] = "Per-tensor types, folder path" if method == "recipe" and not conf["RECIPE_PATH"] \
            else "Folder path"
        entry["disclosed"] = conf["DISCLOSED"] or entry["disclosed"]
        entry["not_disclosed"] = conf["NOT_DISCLOSED"] or entry["not_disclosed"]
        if method == "plain" and f["result"] == "matched" and not conf["RECIPE_PATH"]:
            entry["not_needed"] = "per-tensor types"
        entries.append(entry)
        facts.append(f)
    for kind, name, published, rebuilt, f in straight:
        old = next((e for e in listed if e["sha256"] == f["published"][0]), None)
        chart = old["chart"] if old else f"{slug(model)}-{slug(kind)}"
        if old:
            if old.get("result") != f["result"]:
                die(f"{name} is already on the page with another result; edit _data/files.yml yourself")
            print(f"{name}: already on the page; its entry stays as it is")
            families.add(old["family"])
            jobs.append((published, rebuilt, chart, f))
            continue
        if f["result"] != "matched" and not a.mismatch:
            die(f"{name} is not a whole-file match ({f['tensors'][0]}/{f['tensors'][1]} tensors).\n"
                "       Look into it first. To show it anyway, marked as awaiting review, add --mismatch")
        if any(e["chart"] == chart for e in [*listed, *entries]):
            chart = f"{slug(publisher)}-{chart}"
            if any(e["chart"] == chart for e in [*listed, *entries]):
                die(f"another file already uses the chart name {chart}")
        if not family:
            family, new_files = check_family(site, conf, model)
            families.add(family)
        jobs.append((published, rebuilt, chart, f))
        matched = f["result"] == "matched"
        when = datetime.datetime.fromtimestamp((found[2] / "compare.txt").stat().st_mtime)
        entry = {"model": model, "family": family, "type": kind, "publisher": publisher,
                 "size": f"{int(f['published'][1]) / 1e9:.2f} GB", "tensors": int(f["tensors"][1]),
                 "tensors_same": int(f["tensors"][0]), "chart": chart, "result": f["result"],
                 "url": f"https://huggingface.co/{conf['REPO']}/blob/{conf['REVISION']}/{name}",
                 "sha256": f["published"][0], "rebuilt": day(when), "rebuilt_details": page,
                 "original": "matched" if matched else "different",
                 "original_text": "We made this file straight from the original model" +
                                  ("" if matched else ", and it came out different"),
                 "original_details": page}
        if not matched:
            entry.update(rebuilt_sha256=f["rebuilt"][0], review="awaiting")
            if f["other"]:
                entry["other_differences"] = "; ".join(f["other"])
        entry["disclosed"] = found[1]["DISCLOSED"] or conf["DISCLOSED"] or die(f"add DISCLOSED to {conf_path.name}")
        entry["not_disclosed"] = found[1]["NOT_DISCLOSED"] or conf["NOT_DISCLOSED"] or die(f"add NOT_DISCLOSED to {conf_path.name}")
        entries.append(entry)
        facts.append(f)

    check_leftovers(site, jobs, model, families, page)
    check_files(jobs)

    attempts = read_attempts(work, conf["QUANTS"]) if method == "convert" else []
    # A conversion result shows every attempt, so its evidence holds them all.
    evidence = {name: collect_evidence(work / name, method == "convert") for name in [a["run"] for a in attempts] or [run_dir.name]}
    if straight:
        evidence[f"original-{found[2].name}"] = collect_evidence(found[2])
    casts = find_recordings(a.run, [f["published"][0] for f in facts], a.cast)
    print("Recordings: " + (", ".join(casts) or "none found in logs/; add one with --cast FILE"))

    print("== 2/4 Read every tensor and draw the charts (large files take a few minutes)")
    (site / "_data/tensors").mkdir(parents=True, exist_ok=True)
    for published, rebuilt, chart, f in jobs:
        out = site / f"_data/tensors/{chart}.json"
        fresh = out.with_suffix(".new")
        done = subprocess.run([sys.executable, str(site / "tools/export-tensors.py"), str(CHECKER), str(published),
                               str(rebuilt), str(fresh)])
        if done.returncode:
            fresh.unlink(missing_ok=True)
            die("the tensors could not be exported; nothing was added to the page")
        rows = json.loads(fresh.read_text())
        if (sum(r["same"] for r in rows), len(rows)) != tuple(map(int, f["tensors"])):
            fresh.unlink()
            die(f"{chart}: this check disagrees with the run's own comparison; nothing was added to the page")
        fresh.replace(out)
    if subprocess.run([sys.executable, str(site / "tools/make-charts.py")], stdout=subprocess.DEVNULL).returncode:
        die("the charts could not be drawn")

    print("== 3/4 Write the page entry and the result page")
    for path, text in new_files.items():
        path.write_text(text)
    if entries:
        write_page(site / page, conf, run_dir, moment, entries, facts, method, a.model, evidence, casts, attempts,
                   straight, found)
        for entry in entries:
            append(site / "_data/files.yml", entry)
        writeups = site / "_data/writeups.yml"
        if page not in writeups.read_text():
            good = sum(e["result"] == "matched" for e in entries)
            append(writeups, {"title": f"{model}: rebuilt from its published inputs", "url": page,
                              "text": f"{day(moment, False)}. {good} of {len(entries)} "
                                      f"{'file' if len(entries) == 1 else 'files'} matched byte for byte."})
    ours = sorted(set(changed(site)) - before)

    print("== 4/4 Preview")
    server, address, html = preview(site, a.port)
    try:
        shown = family_pages(address, families)
        if not all(f["published"][0] in shown for _, _, _, f in jobs):
            die("the preview does not show the new file on its family page")
        if not all(f'href="/models/{name}/"' in html for name in families):
            die("the preview's home page does not show the family")
        if entries:
            urllib.request.urlopen(address + page, timeout=20).close()
            e = entries[0]
            print(f"\nCheck these claims about {publisher}; the command filled them in, it did not verify them:")
            print(f"  discloses:         {e['disclosed']}\n  does not disclose: {e['not_disclosed']}")
            print("  To correct them, edit _data/files.yml and the result page in publish/site, then run this again.")
        print(f"\nPreview: {address}")
        for name in sorted(families):
            print(f"Family page: {address}models/{name}/")
        print(f"Result page: {address}{page if entries else ''}")
        if not ours:
            print("Nothing new to publish from this run." + (" The site folder has older unpublished changes." if before else ""))
        if sys.stdin.isatty() and sys.stdout.isatty():
            subprocess.Popen(["xdg-open", address], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            answer = input('\nType "publish" to put it live, or press Enter to stop: ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
    finally:
        server.terminate()
        server.wait()
    if answer != "publish":
        print("\nNot published. The changes are still in publish/site, only on this computer.")
        return
    check_files(jobs)   # again, because the preview can stay open for a long time
    check_leftovers(site, jobs, model, families, page)
    files = changed(site)
    # Allowed: what this command writes. Anything else was changed by hand and needs its own look.
    allowed = re.compile(r"(_data/(files|models|writeups)\.yml|_families/[a-z0-9-]+\.md|_data/tensors/|_includes/charts/|results/)")
    strange = [f for f in files if not allowed.match(f)]
    if strange:
        die("not published: these other changes are waiting in publish/site:\n  " + "\n  ".join(strange))
    if not files:
        print("Nothing to publish.")
        return
    print("Publishing:\n  " + "\n  ".join(files))
    git(site, "add", "--", *files)
    git(site, "commit", "--quiet", "-m", f"feat: add result for {model} ({a.run})")
    git(site, "push", "--quiet", "origin", "main")
    if "github.com" not in git(site, "remote", "get-url", "origin"):
        print("Pushed.")
        return
    print("Pushed. Waiting for GitHub to build the site...")
    for _ in range(36):
        try:
            live = family_pages("https://verisame.com/", families, f"?t={int(time.time())}")
            if all(f["published"][0] in live for _, _, _, f in jobs):
                print("Live: https://verisame.com/")
                return
        except OSError:
            pass
        time.sleep(5)
    print("Pushed, but the new page is not visible yet. Look again in a few minutes: https://verisame.com/")


if __name__ == "__main__":
    main()
