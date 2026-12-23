#!/usr/bin/env python3
import os, sys, struct, argparse
import numpy as np
import gguf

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
    parser.add_argument("--dflash-gguf", default="/home/ivan/ai/Strata-data/models/Muse-Glimmer-1.5-30B/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    parser.add_argument("--out-path", default=os.path.expanduser("~/glimmer-gfx906/weights_test/dflash_gpu0.glim"))
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    reader = gguf.GGUFReader(args.dflash_gguf, mode="r")
    out_tensors = []

    for t in reader.tensors:
        name = t.name
        w_f32 = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
        if w_f32.ndim == 2:
            if name == "fc.weight" and w_f32.shape == (33280, 6656): w_f32 = w_f32.T
            elif name == "selector_hidden.weight" and w_f32.shape == (6656, 256): w_f32 = w_f32.T
            elif name in ("selector_predecessor.weight", "selector_successor.weight") and w_f32.shape == (256, 202048): w_f32 = w_f32.T
            elif name.endswith("conv_proj.weight") and w_f32.shape == (6656, 1664): w_f32 = w_f32.T
            elif name.endswith("attn_q.weight") and w_f32.shape == (6656, 4096): w_f32 = w_f32.T
            elif name.endswith(("attn_k.weight", "attn_v.weight")) and w_f32.shape == (6656, 1024): w_f32 = w_f32.T
            elif name.endswith("attn_output.weight") and w_f32.shape == (4096, 6656): w_f32 = w_f32.T
            elif name.endswith(("ffn_gate.weight", "ffn_up.weight")) and w_f32.shape == (6656, 19968): w_f32 = w_f32.T
            elif name.endswith("ffn_down.weight") and w_f32.shape == (19968, 6656): w_f32 = w_f32.T

        if t.tensor_type.name == "Q4_K" and w_f32.ndim == 2:
            out_tensors.append((name, DTYPE_Q4_W64, w_f32.shape[0], w_f32.shape[1], pack_q4_w64(np.ascontiguousarray(w_f32))))
        elif t.tensor_type.name == "BF16":
            w_f16 = np.ascontiguousarray(w_f32.astype(np.float16))
            r, c = (w_f16.shape[0], w_f16.shape[1]) if w_f16.ndim == 2 else (1, w_f16.size)
            out_tensors.append((name, DTYPE_F16, r, c, w_f16.tobytes()))
        else:
            w_c = np.ascontiguousarray(w_f32.astype(np.float32))
            r, c = (w_c.shape[0], w_c.shape[1] * w_c.shape[2]) if w_c.ndim == 3 else ((w_c.shape[0], w_c.shape[1]) if w_c.ndim == 2 else (1, w_c.size))
            out_tensors.append((name, DTYPE_F32, r, c, w_c.tobytes()))

    write_glim_file(args.out_path, 0, 1, 5, out_tensors)
    print(f"[dflash] Packed {len(out_tensors)} tensors -> {args.out_path} ({os.path.getsize(args.out_path)/(1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
