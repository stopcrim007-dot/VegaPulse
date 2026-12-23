#!/usr/bin/env python3
import os, sys, struct, argparse
import numpy as np
import gguf

HIDDEN_SIZE, INTERMEDIATE_SIZE, VOCAB_SIZE = 6656, 19968, 202048
NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 32, 2, 128
ROPE_THETA, RMS_EPS = 500000.0, 1e-5
DTYPE_F32, DTYPE_F16, DTYPE_Q4_W64 = 0, 1, 2

def pack_q4_w64(mat_f32: np.ndarray) -> bytes:
    rows, cols = mat_f32.shape
    assert cols % 64 == 0, f"cols ({cols}) must be divisible by 64"
    num_blocks = cols // 64
    blocks = mat_f32.reshape(rows, num_blocks, 64).astype(np.float32)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float32)
    inv_scales = np.where(scales > 0.0, 1.0 / scales, 0.0)
    q = (np.clip(np.round(blocks * inv_scales[..., None]), -8, 7).astype(np.int16) + 8).astype(np.uint8)
    qs = q[:, :, :32] | (q[:, :, 32:64] << 4)
    scales_fp16 = scales.astype(np.float16).view(np.uint8).reshape(rows, num_blocks, 2)
    return np.concatenate([scales_fp16, qs], axis=-1).tobytes()

def write_glim_file(path: str, shard_id: int, num_shards: int, num_layers: int, tensors: list):
    cur_offset = 24 + len(tensors) * 92
    pad0 = (64 - (cur_offset % 64)) % 64
    cur_offset += pad0
    entries = []
    for name, dtype, rows, cols, data in tensors:
        sz = len(data)
        entries.append((name, dtype, rows, cols, cur_offset, sz, data))
        cur_offset += sz + ((64 - (sz % 64)) % 64)
    with open(path, "wb") as f:
        f.write(struct.pack("<4s5I", b"GLIM", 1, shard_id, num_shards, num_layers, len(tensors)))
        for name, dtype, rows, cols, offset, sz, _ in entries:
            f.write(struct.pack("<64sIIIQQ", name.encode("utf-8")[:63].ljust(64, b"\x00"), dtype, rows, cols, offset, sz))
        if pad0 > 0: f.write(b"\x00" * pad0)
        for _, _, _, _, _, sz, data in entries:
            f.write(data)
            pad = (64 - (sz % 64)) % 64
            if pad > 0: f.write(b"\x00" * pad)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-gguf", default="/home/ivan/ai/Strata-data/models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    parser.add_argument("--out-dir", default=os.path.expanduser("~/glimmer-gfx906/weights"))
    parser.add_argument("--max-layers", type=int, default=52)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    reader = gguf.GGUFReader(args.main_gguf, mode="r")
    tensor_map = {t.name: t for t in reader.tensors}
    shards = [[], []]

    col_suf = ("attn_q.weight", "attn_gate.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight")
    row_suf = ("attn_output.weight", "ffn_down.weight")

    # 1. Глобальные тензоры (token_embd, output_norm, output.weight)
    for gname in ("token_embd.weight", "output_norm.weight", "output.weight"):
        if gname not in tensor_map: continue
        t = tensor_map[gname]
        w = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
        if gname == "output_norm.weight":
            for s in range(2): shards[s].append((gname, DTYPE_F32, 1, w.shape[0], w.tobytes()))
        else:
            if w.shape == (HIDDEN_SIZE, VOCAB_SIZE): w = w.T  # [202048, 6656]
            half_v = VOCAB_SIZE // 2
            w0, w1 = np.ascontiguousarray(w[:half_v, :]), np.ascontiguousarray(w[half_v:, :])
            if gname == "token_embd.weight":
                shards[0].append((gname, DTYPE_F16, half_v, HIDDEN_SIZE, w0.astype(np.float16).tobytes()))
                shards[1].append((gname, DTYPE_F16, half_v, HIDDEN_SIZE, w1.astype(np.float16).tobytes()))
            else:
                shards[0].append((gname, DTYPE_Q4_W64, half_v, HIDDEN_SIZE, pack_q4_w64(w0)))
                shards[1].append((gname, DTYPE_Q4_W64, half_v, HIDDEN_SIZE, pack_q4_w64(w1)))
        print(f"[convert] Packed global {gname}")

    # 2. Слои 0 .. max_layers-1
    for layer_idx in range(args.max_layers):
        prefix = f"blk.{layer_idx}."
        for name in sorted(k for k in tensor_map if k.startswith(prefix)):
            t = tensor_map[name]
            w = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
            if w.ndim == 2:
                if name.endswith(("attn_q.weight", "attn_gate.weight")) and w.shape == (HIDDEN_SIZE, 4096): w = w.T
                elif name.endswith(("attn_k.weight", "attn_v.weight")) and w.shape == (HIDDEN_SIZE, 256): w = w.T
                elif name.endswith("attn_output.weight") and w.shape == (4096, HIDDEN_SIZE): w = w.T
                elif name.endswith(("ffn_gate.weight", "ffn_up.weight")) and w.shape == (HIDDEN_SIZE, INTERMEDIATE_SIZE): w = w.T
                elif name.endswith("ffn_down.weight") and w.shape == (INTERMEDIATE_SIZE, HIDDEN_SIZE): w = w.T

            if w.ndim == 1:
                for s in range(2): shards[s].append((name, DTYPE_F32, 1, w.shape[0], w.tobytes()))
            elif any(name.endswith(suf) for suf in col_suf):
                hr = w.shape[0] // 2
                w0, w1 = np.ascontiguousarray(w[:hr, :]), np.ascontiguousarray(w[hr:, :])
                shards[0].append((name, DTYPE_Q4_W64, w0.shape[0], w0.shape[1], pack_q4_w64(w0)))
                shards[1].append((name, DTYPE_Q4_W64, w1.shape[0], w1.shape[1], pack_q4_w64(w1)))
            elif any(name.endswith(suf) for suf in row_suf):
                hc = w.shape[1] // 2
                w0, w1 = np.ascontiguousarray(w[:, :hc]), np.ascontiguousarray(w[:, hc:])
                shards[0].append((name, DTYPE_Q4_W64, w0.shape[0], w0.shape[1], pack_q4_w64(w0)))
                shards[1].append((name, DTYPE_Q4_W64, w1.shape[0], w1.shape[1], pack_q4_w64(w1)))
        if (layer_idx + 1) % 10 == 0 or layer_idx == args.max_layers - 1:
            print(f"[convert] Layers 0..{layer_idx} packed")

    for s in range(2):
        out_p = os.path.join(args.out_dir, f"main_shard{s}.glim")
        write_glim_file(out_p, s, 2, args.max_layers, shards[s])
        print(f"[convert] Wrote {out_p} ({os.path.getsize(out_p)/(1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
