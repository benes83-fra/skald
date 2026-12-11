"""Reference check of skald voice bundles (.skald), written from the format
description in skald/infer/bundle.odin, independent of the Odin reader.

    python tools/ref/bundle_ref.py BUNDLE [--acoustic FILE] [--vocoder FILE] [--g2p FILE] [--lexicon FILE]

Checks the magic, version and section layout, recomputes the SHA-256 with
hashlib, and compares the models with wotan parameter files (the weights
equal, or equal after rounding to f32 for an f32 bundle; the metadata
fields equal, the file version aside) and the
dictionary with a CMUdict file. A zero-shot bundle's speaker embedding must
have length 1. Exit code 1 if a check fails.
"""

import argparse
import hashlib
import struct
import sys

import numpy as np

MAGIC = b"skald-voice\n"


def read_wotan(path):
    """A wotan parameter file: (metadata, [arrays])."""
    with open(path, "rb") as f:
        d = f.read()
    assert d[:10] == b"WOTAN_CKPT", f"{path}: not a wotan file"
    pos = 10

    def i32():
        nonlocal pos
        v = struct.unpack_from("<i", d, pos)[0]
        pos += 4
        return v

    assert i32() == 40, f"{path}: not a parameter list"
    n = i32()
    meta = d[pos:pos + n].decode()
    pos += n
    tensors = []
    for _ in range(i32()):
        i32()  # frozen flag
        rows, cols = i32(), i32()
        tensors.append(np.frombuffer(d, "<f8", rows * cols, pos).reshape(rows, cols))
        pos += 8 * rows * cols
    return meta, tensors


def parse_bundle(data):
    assert data[:len(MAGIC)] == MAGIC, "wrong magic"
    body, digest = data[:-32], data[-32:]
    ok_sum = hashlib.sha256(body).digest() == digest
    pos = len(MAGIC)
    version, count = struct.unpack_from("<II", body, pos)
    pos += 8
    sections = []
    for _ in range(count):
        (n,) = struct.unpack_from("<I", body, pos)
        pos += 4
        name = body[pos:pos + n].decode()
        pos += n
        (size,) = struct.unpack_from("<Q", body, pos)
        pos += 8
        sections.append((name, body[pos:pos + size]))
        pos += size
    assert pos == len(body), "trailing bytes after the sections"
    return version, ok_sum, sections


def parse_model(payload):
    pos = 0
    (n,) = struct.unpack_from("<I", payload, pos)
    pos += 4
    meta = payload[pos:pos + n].decode()
    pos += n
    width, count = struct.unpack_from("<II", payload, pos)
    pos += 8
    dtype = {4: "<f4", 8: "<f8"}[width]
    tensors = []
    for _ in range(count):
        rows, cols = struct.unpack_from("<II", payload, pos)
        pos += 8
        tensors.append(np.frombuffer(payload, dtype, rows * cols, pos).reshape(rows, cols))
        pos += width * rows * cols
    assert pos == len(payload), "trailing bytes in a model section"
    return meta, width, tensors


def meta_fields(meta):
    """The format name and key=value fields of a metadata line; the version
    is left out (a bundle writes the current one, and older acoustic files
    lack `voice`, which then is 0)."""
    words = meta.split()
    fields = dict(w.split("=", 1) for w in words[2:])
    if words[0] == "skald-acoustic":
        fields.setdefault("voice", "0")
    return words[0], fields


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--acoustic")
    ap.add_argument("--vocoder")
    ap.add_argument("--g2p")
    ap.add_argument("--lexicon")
    a = ap.parse_args()
    failures = 0

    def check(ok, msg):
        nonlocal failures
        print(("    ok   " if ok else "    FAIL ") + msg)
        failures += 0 if ok else 1

    with open(a.bundle, "rb") as f:
        data = f.read()
    version, ok_sum, sections = parse_bundle(data)
    names = [n for n, _ in sections]
    print(f"{a.bundle}: version {version}, {len(data)} bytes, sections {names}")
    check(version == 1, f"version {version}")
    check(ok_sum, "SHA-256 (hashlib) matches the stored checksum")
    check(names[:5] == ["info", "acoustic", "vocoder", "g2p", "lexicon"], "section order info, acoustic, vocoder, g2p, lexicon")
    sec = dict(sections)
    info = [line.split("=", 1) for line in sec["info"].decode().splitlines() if line]
    print("    info:", "; ".join(f"{k}={v}" for k, v in info))
    widths = set()
    for name, ref in (("acoustic", a.acoustic), ("vocoder", a.vocoder), ("g2p", a.g2p)):
        meta, width, tensors = parse_model(sec[name])
        widths.add(width)
        if ref is None:
            continue
        rmeta, rtensors = read_wotan(ref)
        check(meta_fields(meta) == meta_fields(rmeta), f"{name}: metadata fields equal the model file's")
        same_shapes = len(tensors) == len(rtensors) and all(x.shape == y.shape for x, y in zip(tensors, rtensors))
        check(same_shapes, f"{name}: {len(tensors)} tensors of the model file's shapes")
        if same_shapes:
            if width == 8:
                bad = sum(int(np.sum(x != y)) for x, y in zip(tensors, rtensors))
                check(bad == 0, f"{name}: f64 weights equal to the model file ({bad} differ)")
            else:
                bad = sum(int(np.sum(x != y.astype(np.float32))) for x, y in zip(tensors, rtensors))
                worst = max(float(np.max(np.abs(x.astype(np.float64) - y))) for x, y in zip(tensors, rtensors))
                check(bad == 0, f"{name}: f32 weights equal to the model file rounded by numpy ({bad} differ; largest change {worst:.2e})")
    check(len(widths) == 1, f"one precision for all models ({sorted(widths)})")
    prec = dict(info).get("precision")
    check(prec == {4: "f32", 8: "f64"}.get(widths.pop() if len(widths) == 1 else 0), f"info precision={prec} matches the stored values")
    if a.lexicon:
        with open(a.lexicon, "rb") as f:
            check(f.read() == sec["lexicon"], "dictionary equals the CMUdict file")
    if "speaker" in sec:
        p = sec["speaker"]
        (n,) = struct.unpack_from("<I", p, 0)
        e = np.frombuffer(p, "<f8", n, 4)
        check(len(p) == 4 + 8 * n and abs(np.linalg.norm(e) - 1) < 1e-12, f"speaker embedding: {n} values, length {np.linalg.norm(e):.15f}")
    print("all checks passed" if failures == 0 else f"{failures} check(s) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
