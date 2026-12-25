#!/usr/bin/env python3
"""Repack TP=2 shards (main_shard0/1.glim) into PP=2 shards.

PP layout:
  pp_shard0.glim: token_embd.weight [202048, 6656] + layers 0..25 (FULL dims)
  pp_shard1.glim: layers 26..51 (FULL dims) + output_norm.weight + output.weight

TP sharding rules (from convert_gguf_to_glim.py):
  - Column-parallel (row split): attn_q, attn_k, attn_v, attn_gate,
    ffn_gate, ffn_up  -> concat along ROWS (shard0 rows, then shard1 rows)
  - Row-parallel (col split): attn_output, ffn_down -> concat along COLS
    (per output row: shard0 blocks, then shard1 blocks; split cols are
     multiples of 64, so block boundaries align)
  - token_embd / output.weight: row split by vocab -> concat along ROWS
  - Norms (1D F32): identical in both shards -> take from shard0 (verified)

Q4_W64 blocks are independent per (row, 64-col block), so concatenation is
byte-exact with no requantization -> zero precision loss.
"""
import os, struct, argparse

DTYPE_F32, DTYPE_F16, DTYPE_Q4_W64 = 0, 1, 2
BLOCK_BYTES = 34  # BlockQ4W64

COL_SPLIT = ("attn_q.weight", "attn_k.weight", "attn_v.weight",
             "attn_gate.weight", "ffn_gate.weight", "ffn_up.weight")
ROW_SPLIT = ("attn_output.weight", "ffn_down.weight")

def read_index(path):
    with open(path, "rb") as f:
        magic, ver, sid, ns, nl, nt = struct.unpack("<4s5I", f.read(24))
        assert magic == b"GLIM", f"{path}: bad magic {magic!r}"
        infos = {}
        for _ in range(nt):
            name, dt, r, c, off, sz = struct.unpack("<64sIIIQQ", f.read(92))
            infos[name.rstrip(b"\0").decode()] = (dt, r, c, off, sz)
    return infos

def read_tensor(f, info):
    f.seek(info[3], 0)
    return f.read(info[4])

def concat_cols_q4(data0, r0, c0, data1, r1, c1):
    """Concat Q4_W64-packed matrices along columns. Split must be block-aligned."""
    assert r0 == r1, f"rows mismatch {r0} vs {r1}"
    assert c0 % 64 == 0 and c1 % 64 == 0, "col split not block-aligned"
    nb0, nb1 = c0 // 64, c1 // 64
    row_bytes0, row_bytes1 = nb0 * BLOCK_BYTES, nb1 * BLOCK_BYTES
    assert len(data0) == r0 * row_bytes0 and len(data1) == r1 * row_bytes1
    out = bytearray()
    for i in range(r0):
        out += data0[i * row_bytes0:(i + 1) * row_bytes0]
        out += data1[i * row_bytes1:(i + 1) * row_bytes1]
    return bytes(out)

def write_glim_file(path, shard_id, num_shards, num_layers, tensors):
    cur_offset = 24 + len(tensors) * 92
    pad0 = (64 - (cur_offset % 64)) % 64
    cur_offset += pad0
    entries = []
    for name, dtype, rows, cols, data in tensors:
        entries.append((name, dtype, rows, cols, cur_offset, len(data), data))
        cur_offset += len(data) + ((64 - (len(data) % 64)) % 64)
    with open(path, "wb") as f:
        f.write(struct.pack("<4s5I", b"GLIM", 1, shard_id, num_shards, num_layers, len(tensors)))
        for name, dtype, rows, cols, offset, sz, _ in entries:
            f.write(struct.pack("<64sIIIQQ", name.encode()[:63].ljust(64, b"\0"), dtype, rows, cols, offset, sz))
        if pad0 > 0:
            f.write(b"\0" * pad0)
        for *_, sz, data in entries:
            f.write(data)
            pad = (64 - (sz % 64)) % 64
            if pad > 0:
                f.write(b"\0" * pad)
    print(f"[repack] Wrote {path} ({os.path.getsize(path) / (1024**3):.3f} GB, {len(entries)} tensors)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/glimmer-gfx906/weights"))
    ap.add_argument("--split-at", type=int, default=26, help="first layer of pp_shard1")
    args = ap.parse_args()

    idx0 = read_index(f"{args.weights}/main_shard0.glim")
    idx1 = read_index(f"{args.weights}/main_shard1.glim")
    assert set(idx0) == set(idx1), "shard tensor sets differ"
    f0 = open(f"{args.weights}/main_shard0.glim", "rb")
    f1 = open(f"{args.weights}/main_shard1.glim", "rb")

    pp0, pp1 = [], []

    # --- globals ---
    for name in ("token_embd.weight", "output.weight"):
        d0, r0, c0, _, _ = idx0[name]
        d1, r1, c1, _, _ = idx1[name]
        assert d0 == d1 and c0 == c1
        if d0 == DTYPE_F16:
            # Rows are contiguous -> byte concatenation restores full matrix
            data = read_tensor(f0, idx0[name]) + read_tensor(f1, idx1[name])
            pp0.append((name, d0, r0 + r1, c0, data))
        else:
            assert d0 == DTYPE_Q4_W64
            data = read_tensor(f0, idx0[name]) + read_tensor(f1, idx1[name])
            pp1.append((name, d0, r0 + r1, c0, data))
    # output_norm only in pp_shard1 (take from shard0, verify shard1 identical)
    n0 = read_tensor(f0, idx0["output_norm.weight"])
    n1 = read_tensor(f1, idx1["output_norm.weight"])
    assert n0 == n1, "output_norm differs between shards!"
    pp1.append(("output_norm.weight", DTYPE_F32, idx0["output_norm.weight"][1], idx0["output_norm.weight"][2], n0))

    # --- layers ---
    for lid in range(52):
        prefix = f"blk.{lid}."
        target = pp0 if lid < args.split_at else pp1
        for name in sorted(k for k in idx0 if k.startswith(prefix)):
            dt, r0, c0, _, _ = idx0[name]
            _, r1, c1, _, _ = idx1[name]
            suf = name[len(prefix):]
            if dt == DTYPE_F32:  # norms: verify identical, take shard0
                b0, b1 = read_tensor(f0, idx0[name]), read_tensor(f1, idx1[name])
                assert b0 == b1, f"{name}: norms differ between shards!"
                target.append((name, dt, r0, c0, b0))
            elif any(suf == s for s in COL_SPLIT):
                assert dt == DTYPE_Q4_W64 and c0 == c1 and r0 == r1
                target.append((name, dt, r0 + r1, c0,
                               read_tensor(f0, idx0[name]) + read_tensor(f1, idx1[name])))
            elif any(suf == s for s in ROW_SPLIT):
                assert dt == DTYPE_Q4_W64 and r0 == r1
                target.append((name, dt, r0, c0 + c1,
                               concat_cols_q4(read_tensor(f0, idx0[name]), r0, c0,
                                              read_tensor(f1, idx1[name]), r1, c1)))
            else:
                raise ValueError(f"unhandled tensor {name} dtype={dt} shape=({r0},{c0})")
        if (lid + 1) % 13 == 0 or lid == 51:
            print(f"[repack] layers 0..{lid} done")

    f0.close(); f1.close()
    write_glim_file(f"{args.weights}/pp_shard0.glim", 0, 2, args.split_at, pp0)
    write_glim_file(f"{args.weights}/pp_shard1.glim", 1, 2, 52 - args.split_at, pp1)

if __name__ == "__main__":
    main()
