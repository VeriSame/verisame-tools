#!/usr/bin/env python3
"""Compare two safetensors files. Standard library only.

  safetensorscheck.py compare PUBLISHED.safetensors REBUILT.safetensors
  safetensorscheck.py tamper  REBUILT.safetensors   OUT.safetensors   (copy with one bit changed, to test compare)

compare exit codes, the same as ggufcheck.py:
  0  every byte of the two files is identical
  3  all tensors are identical, but the metadata or layout differs (each difference is listed)
  1  at least one tensor differs
  2  error (bad file, unknown type, wrong usage); never a verdict

Each file is read once, from start to end. Gaps, overlaps and extra bytes are errors, because the format forbids them.
"""
import hashlib
import json
import math
import os
import shutil
import struct
import sys

# bits per value, from the safetensors format
BITS = {"BOOL": 8, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8, "U16": 16, "I16": 16, "F16": 16, "BF16": 16,
        "U32": 32, "I32": 32, "F32": 32, "U64": 64, "I64": 64, "F64": 64}
MAX_HEADER = 100_000_000   # the limit in the official library


def no_duplicates(pairs):
    found = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"duplicate name in the header: {key}")
        found[key] = value
    return found


def whole(x):
    return type(x) is int and x >= 0


def read_header(f, path):
    """Return the raw header, its metadata, its tensors in file order, and where the data starts."""
    size = os.fstat(f.fileno()).st_size
    first = f.read(8)
    if len(first) != 8:
        raise ValueError(f"{path} is too short to be a safetensors file")
    length = struct.unpack("<Q", first)[0]
    if length > min(MAX_HEADER, size - 8):
        raise ValueError(f"{path} has a header length that is not valid")
    raw = f.read(length)
    if len(raw) != length:
        raise ValueError("file ends too early")
    if not raw.startswith(b"{"):
        raise ValueError(f"{path} is not a safetensors file")
    header = json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates)
    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("the metadata is not valid")

    tensors = {}
    for name, t in header.items():
        if not isinstance(t, dict) or set(t) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"tensor {name}: its header entry is not valid")
        kind, shape, offsets = t["dtype"], t["shape"], t["data_offsets"]
        if not isinstance(kind, str) or kind not in BITS:
            raise ValueError(f"tensor {name}: unknown type {kind}; add it to BITS")
        if not isinstance(shape, list) or not all(map(whole, shape)):
            raise ValueError(f"tensor {name}: shape {shape} is not valid")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(map(whole, offsets)):
            raise ValueError(f"tensor {name}: offsets {offsets} are not valid")
        if offsets[1] - offsets[0] != math.prod(shape) * BITS[kind] // 8:
            raise ValueError(f"tensor {name}: its size does not fit its type and shape")
        tensors[name] = {"type": kind, "shape": shape, "begin": offsets[0], "end": offsets[1]}

    at = 0
    tensors = dict(sorted(tensors.items(), key=lambda item: (item[1]["begin"], item[1]["end"])))
    for name, t in tensors.items():
        if t["begin"] != at:
            raise ValueError(f"tensor {name}: starts at {t['begin']}, expected {at}")
        at = t["end"]
    if 8 + length + at != size:
        raise ValueError(f"the tensors end at byte {8 + length + at}, but the file has {size} bytes")
    return first + raw, meta, tensors, 8 + length


def read(path):
    with open(path, "rb") as f:
        raw, meta, tensors, _ = read_header(f, path)
        file_hash = hashlib.sha256(raw)
        for t in tensors.values():
            h, left = hashlib.sha256(), t["end"] - t["begin"]
            while left:
                chunk = f.read(min(left, 1 << 24))
                if not chunk:
                    raise ValueError("file ends too early")
                h.update(chunk)
                file_hash.update(chunk)
                left -= len(chunk)
            t["sha256"] = h.hexdigest()
        if f.read(1):
            raise ValueError("the file grew while it was being read")
        return {"raw": raw, "meta": meta, "tensors": tensors, "sha256": file_hash.hexdigest(), "size": f.tell()}


def tamper(src, out):
    """Copy a file and change one bit in the middle of its largest tensor."""
    with open(src, "rb") as f:
        _, _, tensors, start = read_header(f, src)
    name, t = max(tensors.items(), key=lambda item: item[1]["end"] - item[1]["begin"])
    if t["begin"] == t["end"]:
        raise ValueError("the file has no tensor data to change")
    if os.path.lexists(out):
        raise ValueError(f"{out} already exists")
    shutil.copyfile(src, out)
    at = start + (t["begin"] + t["end"]) // 2
    with open(out, "r+b") as f:
        f.seek(at)
        old = f.read(1)[0]
        f.seek(at)
        f.write(bytes([old ^ 1]))
    print(f"changed one bit in tensor {name}, at file byte {at}")
    return 0


def compare(a_path, b_path):
    a, b = read(a_path), read(b_path)
    print(f"published  {a['sha256']}  {a['size']} bytes")
    print(f"rebuilt    {b['sha256']}  {b['size']} bytes")

    names = sorted(set(a["tensors"]) | set(b["tensors"]))
    bad = []
    for n in names:
        x, y = a["tensors"].get(n), b["tensors"].get(n)
        if x is None or y is None:
            bad.append((n, "only in " + ("rebuilt" if x is None else "published")))
            continue
        why = [k for k in ("shape", "type", "sha256") if x[k] != y[k]]
        if why:
            bad.append((n, ", ".join(why)))
    print(f"tensors    {len(names) - len(bad)}/{len(names)} identical")
    for n, why in bad:   # all of them: which tensors changed is the point when checking an edited model
        print(f"  DIFFERS  {n}: {why}")

    keys = sorted(set(a["meta"]) | set(b["meta"]))
    diff = [k for k in keys if a["meta"].get(k) != b["meta"].get(k)]
    print(f"metadata   {len(keys) - len(diff)}/{len(keys)} identical")
    for k in diff:
        x, y = (repr(side["meta"][k][:150]) if k in side["meta"] else "(missing)" for side in (a, b))
        print(f"  DIFFERS  {k}\n    published: {x}\n    rebuilt:   {y}")

    moved = list(a["tensors"]) != list(b["tensors"])
    print(f"layout     {'identical' if a['raw'] == b['raw'] else 'different'}")
    if moved:
        print("  DIFFERS  order of the tensors in the file")
    elif a["raw"] != b["raw"]:
        print("  DIFFERS  header text")

    if bad or not names:
        print("RESULT     NO MATCH")
        return 1
    if a["sha256"] == b["sha256"]:
        print("RESULT     MATCH, whole file")
        return 0
    if a["raw"] == b["raw"]:
        raise ValueError("the files differ, but no difference was found; this is a bug in safetensorscheck.py")
    print("RESULT     MATCH, tensors only (explain every difference listed above)")
    return 3


COMMANDS = {"compare": compare, "tamper": tamper}

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in COMMANDS:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    try:
        code = COMMANDS[sys.argv[1]](sys.argv[2], sys.argv[3])
    except Exception as e:  # any failure is an error, and must never look like exit code 1
        print(f"RESULT     ERROR, no verdict: {type(e).__name__}: {e}", file=sys.stderr)
        code = 2
    sys.exit(code)
