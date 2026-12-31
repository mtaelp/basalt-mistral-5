"""Deduplicate byte-for-byte identical looped layers in a .basalt model file's `experts` section.

Usage:
    python tools/dedup_looped_layers.py --in SRC.basalt --out DST.basalt

For looped-depth models (such as Agnes 3.1 Pro, where layers 24-27 and 28-31 are byte-for-byte copies of layers 20-23),
this tool:
  1. Hashes every layer's expert slice in `experts` AND verifies 100% tensor-for-tensor byte identity in `gguf` and
     `dense` (`dense.index`) before aliasing any layer `l` to an earlier canonical layer `l0 < l`.
  2. Writes a valid v2 `.basalt` pack whose `experts` section stores only the unique canonical layers (saving 10.55 GiB
     on Agnes 3.1 Pro), while `experts.layout` maps aliased layers `l` directly to `l0`'s byte offset.
  3. Copies every other section byte-for-byte with full SHA-256 verification.

Requires Basalt built with looped-layer alias support in `expert_layout_load_text` (our `mistral5` branch).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from model_file import COPY_CHUNK, ModelFile, ModelWriter  # noqa: E402


def sha256_slice(path: str, offset: int, size: int) -> str:
    h = hashlib.sha256()
    left = size
    with open(path, "rb") as f:
        f.seek(offset)
        while left > 0:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise IOError(f"Short read at offset {offset} ({left} bytes remaining)")
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def parse_dense_index(text: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        out[parts[0]] = (int(parts[3]), int(parts[4]))
    return out


def verify_non_expert_layer_equal(
    m: ModelFile,
    meta: dict,
    dense_bytes: bytes,
    dense_idx: dict[str, tuple[int, int]],
    l0: int,
    l1: int,
) -> bool:
    p0, p1 = f"blk.{l0}.", f"blk.{l1}."
    # 1. Check `dense` pool tensors
    k0 = sorted(k[len(p0):] for k in dense_idx if k.startswith(p0))
    k1 = sorted(k[len(p1):] for k in dense_idx if k.startswith(p1))
    if k0 != k1:
        return False
    for suf in k0:
        o0, s0 = dense_idx[p0 + suf]
        o1, s1 = dense_idx[p1 + suf]
        if s0 != s1 or dense_bytes[o0:o0 + s0] != dense_bytes[o1:o1 + s1]:
            return False

    # 2. Check `gguf` tensors
    tens = meta.get("tensors", {})
    g0 = sorted(k[len(p0):] for k in tens if k.startswith(p0))
    g1 = sorted(k[len(p1):] for k in tens if k.startswith(p1))
    if g0 != g1:
        return False
    g_file, g_sec_off, _ = m.at("gguf")
    for suf in g0:
        t0, t1 = tens[p0 + suf], tens[p1 + suf]
        if t0.get("bytes") != t1.get("bytes") or t0.get("type") != t1.get("type") or t0.get("shape") != t1.get("shape"):
            return False
        if sha256_slice(g_file, g_sec_off + int(t0["offset"]), int(t0["bytes"])) != sha256_slice(
            g_file, g_sec_off + int(t1["offset"]), int(t1["bytes"])
        ):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", required=True, help="Input unrolled .basalt file")
    ap.add_argument("--out", dest="dst", required=True, help="Output deduplicated .basalt file")
    ap.add_argument("--force", action="store_true", help="Overwrite output file if it exists")
    args = ap.parse_args()

    if os.path.exists(args.dst) and not args.force:
        raise SystemExit(f"Output exists: {args.dst} (pass --force to overwrite)")

    t0 = time.time()
    m = ModelFile(args.src)
    meta = json.loads(m.read("meta"))
    layout_text = m.read("experts.layout").decode("utf-8")
    dense_bytes = m.read("dense")
    dense_idx = parse_dense_index(m.read("dense.index").decode("utf-8"))

    kv = meta.get("gguf_kv", {})
    arch = kv.get("general.architecture", "qwen4exp")
    n_expert = int(kv.get(f"{arch}.expert_count", 0))
    n_layers = int(kv.get(f"{arch}.block_count", 0))
    if n_expert <= 0 or n_layers <= 0:
        raise SystemExit(f"Model has no routed experts ({n_layers} layers x {n_expert} experts)")

    header_lines: list[str] = []
    layer_rows: list[tuple[int, int, int, int, int, list[str]]] = []
    for line in layout_text.splitlines():
        if not line.strip() or line.startswith("#"):
            header_lines.append(line)
            continue
        if line.startswith(("e ", "e\t")):
            raise SystemExit("Per-expert v8 variable-size layouts are not supported by this script yet")
        cols = line.split()
        l, gu, dt, off, blob = int(cols[0]), int(cols[1]), int(cols[2]), int(cols[3]), int(cols[4])
        layer_rows.append((l, gu, dt, off, blob, cols[5:]))

    layer_rows.sort(key=lambda r: r[0])
    if len(layer_rows) != n_layers:
        raise SystemExit(f"Expected {n_layers} layer lines in experts.layout, found {len(layer_rows)}")

    exp_file, exp_sec_off, exp_sec_bytes = m.at("experts")
    print(f"Scanning {n_layers} layers ({exp_sec_bytes / 1024**3:.2f} GiB experts) for byte-identical looped blocks...", flush=True)

    canon_hashes: dict[str, int] = {}
    canon_of: dict[int, int] = {}
    layer_size_map: dict[int, int] = {}
    old_off_map: dict[int, int] = {}

    for l, gu, dt, off, blob, extra in layer_rows:
        lbytes = blob * n_expert
        layer_size_map[l] = lbytes
        old_off_map[l] = off
        digest = sha256_slice(exp_file, exp_sec_off + off, lbytes)
        key = f"{gu}:{dt}:{blob}:{':'.join(extra)}:{digest}"
        if key in canon_hashes:
            cand = canon_hashes[key]
            if verify_non_expert_layer_equal(m, meta, dense_bytes, dense_idx, cand, l):
                canon_of[l] = cand
                print(f"  Layer {l:2d} == Layer {cand:2d} (100% byte-identical experts + gguf + dense, saving {lbytes / 1024**3:.3f} GiB)", flush=True)
                continue
        canon_hashes[key] = l
        canon_of[l] = l

    aliases = {l: c for l, c in canon_of.items() if l != c}
    if not aliases:
        raise SystemExit("No byte-identical duplicated layers found; nothing to deduplicate.")

    new_offsets: dict[int, int] = {}
    expert_parts: list[tuple[str, int, int]] = []
    running_off = 0
    for l, gu, dt, off, blob, extra in layer_rows:
        c = canon_of[l]
        if c == l:
            new_offsets[l] = running_off
            lbytes = layer_size_map[l]
            expert_parts.append((exp_file, exp_sec_off + old_off_map[l], lbytes))
            running_off += lbytes
        else:
            new_offsets[l] = new_offsets[c]

    saved_bytes = exp_sec_bytes - running_off
    print(
        f"Deduplicating {len(aliases)} aliased layers -> {n_layers - len(aliases)} unique layers: "
        f"{exp_sec_bytes / 1024**3:.3f} GiB -> {running_off / 1024**3:.3f} GiB (saving {saved_bytes / 1024**3:.3f} GiB)",
        flush=True,
    )

    new_header_lines = [
        re.sub(r"\btotal\s+\d+", f"total {running_off}", hl) if hl.startswith("# experts ") else hl
        for hl in header_lines
    ]
    new_layout_lines = list(new_header_lines)
    for l, gu, dt, _off, blob, extra in layer_rows:
        tail = (" " + " ".join(extra)) if extra else ""
        new_layout_lines.append(f"{l} {gu} {dt} {new_offsets[l]} {blob}{tail}")
    new_layout_bytes = ("\n".join(new_layout_lines) + "\n").encode("utf-8")

    meta["looped_layer_dedup"] = {
        "total_layers": n_layers,
        "unique_layers": n_layers - len(aliases),
        "aliases": {str(k): v for k, v in sorted(aliases.items())},
        "saved_expert_bytes": saved_bytes,
    }
    new_meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    tmp_dst = args.dst + ".partial"
    w = ModelWriter(tmp_dst)
    try:
        for sec in m.names():
            ts = time.time()
            if sec == "experts":
                w.add_parts("experts", expert_parts, align=1)
                sz = running_off
            elif sec == "experts.layout":
                w.add_bytes("experts.layout", new_layout_bytes)
                sz = len(new_layout_bytes)
            elif sec == "meta":
                w.add_bytes("meta", new_meta_bytes)
                sz = len(new_meta_bytes)
            else:
                sf, so, sz = m.at(sec)
                w.add_file(sec, sf, so, sz)
            dt_s = max(1e-6, time.time() - ts)
            if sz >= (16 << 20):
                print(f"  wrote {sec:24s} {sz / 1024**3:8.3f} GiB  ({sz / 1024**2 / dt_s:6.0f} MiB/s)", flush=True)
        w.close()
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        if os.path.exists(tmp_dst):
            os.remove(tmp_dst)
        raise

    os.replace(tmp_dst, args.dst)
    v = ModelFile(args.dst)
    if not v.verify("experts.layout") or not v.verify("meta"):
        raise SystemExit("Verification failed on output pack!")
    old_fsize = os.path.getsize(args.src)
    new_fsize = os.path.getsize(args.dst)
    print(
        f"Done in {time.time() - t0:.1f}s: {old_fsize / 1024**3:.3f} GiB -> {new_fsize / 1024**3:.3f} GiB "
        f"(saved {(old_fsize - new_fsize) / 1024**3:.3f} GiB / {(old_fsize - new_fsize) / 1e9:.3f} GB) -> {args.dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
