# glimmer-gfx906

Custom bare-metal **C++20 / HIP** LLM inference engine engineered from scratch for **dual AMD Radeon Instinct MI50 32GB (`gfx906`, `wave64`)** on consumer motherboards (B760 `PCIe x16 + x4` without hardware P2P). Zero external ML runtime dependencies (`no llama.cpp, no PyTorch, no rocBLAS`).

## Key Engineering Highlights
- **Custom `Q4_W64` Wave64 Kernels (`src/kernels_wave64.hip`):**
  - Interleaved 64-element block layout eliminating LDS bank conflicts and VGPR spilling on Vega 20 (`gfx906`).
  - **Fused `QKVGate` (`4352` rows)** and **Fused `Gate + Up + SwiGLU`** kernels cutting per-layer Q4 launches in half and avoiding redundant HBM2 reads.
  - Up to **8-way register-unrolled batch GEMM (`acc[0..7]`)** and **2D-batched QK-Norm / RoPE / Gated Attention**.
- **Zero-Copy Host-Mapped `TP=2` AllReduce (`src/comm_b760.hpp`):**
  - Automatically detects PCIe P2P (`hipDeviceCanAccessPeer`); falls back to lock-free pinned host-mapped memory (`hipHostMallocMapped`) with `hipEventRecord` / `hipStreamWaitEvent` across asymmetric `x16 + x4` slots.
- **Speculative Decoding (`DFlash-2`, `src/dflash.hpp`, `src/kernels_dflash.hip`):**
  - 5-layer target-hidden-conditioned drafter (`t_layer_inp` from layers `{2, 14, 26, 38, 50}`) with dynamic grouped short-conv (`k=2`, `16` groups) and `16x16` `Selector Lattice Walk`.
  - Single-pass batch verification (`[cur_tok, draft_0..K-1]`) with exact `TP=2` KV-cache rollback and multi-token drafter KV injection.
- **OpenAI-Compatible HTTP / SSE Server (`src/server.hpp`, `src/tokenizer.hpp`):**
  - Native POSIX socket server supporting `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (`stream: true` via `text/event-stream` and `stream: false`) with built-in GPT-2 byte-level BPE tokenizer.

- **Pipeline Parallelism (`PP=2`, `src/pp_engine.hpp`, `tools/repack_tp_to_pp.py`):**
  - Repacks the `TP=2` shards into `PP=2` (GPU0 = `token_embd` + layers `0..25`, GPU1 = layers `26..51` + head) by byte-exact concat — **no requantization, zero precision loss**.
  - Exactly **one** inter-GPU handoff per forward pass (`d_x [batch, 6656]` through a pinned host buffer) instead of 104 PCIe AllReduce barriers.
  - All projections use the hardware `sdot4` (`v_dot4_i32_i8`) `Q4_W64 × Q8_W64` batch GEMM.

## Benchmarks (`Muse-Glimmer-1.5-30B` Dense 30B, 52 Layers, `2x MI50 16GB`)

| Mode | Precision / Layout | Speed | Latency | Avg Accepted |
| :--- | :--- | :---: | :---: | :---: |
| llama.cpp reference (`--spec-draft`) | `Q4_K_XL` + DFlash draft | 37.9 tok/s | — | — |
| TP=2 Standard Decode (`bs=1`) | `Q4_W64` + Fused `QKVGate` / `GateUpSwiGLU` + `uint4` PCIe | **27.23 tok/s** | `36.72 ms/tok` | `1.00 tok/step` |
| TP=2 Speculative (`--spec`, `DFlash-2`) | `Q4_W64` + Batched `FP16` Conv + GPU `Top-16` | **27.44 tok/s** | `36.45 ms/tok` | `2.42 tok/step` |
| PP=2 Standard Decode (`--pp`, `bs=1`) | `sdot4` `Q4×Q8` + single handoff | **22.51 tok/s** | `44.43 ms/tok` | `1.00 tok/step` |
| PP=2 Speculative (`--pp --spec`, `block=16`) | `sdot4` + full `block_size=16` window | **8.04 tok/s** | `124.37 ms/tok` | `2.98 tok/step` |

> **Summary:** `TP=2` (`27.19 tok/s` on `bs=1`, `26.62 tok/s` on `--spec`) outperforms `PP=2` because both MI50 cards read HBM2 concurrently, whereas full `block_size=16` verification increases acceptance to `2.98 tok/step` at the cost of 4x larger verification batch latency.

## Build & Run
```bash
# Build inside ROCm gfx906 container
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j\$(nproc)

# Standard CLI decode (bs=1)
./glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128

# Speculative DFlash-2 CLI decode
./glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --spec

# Pipeline Parallelism (PP=2) — requires repacked weights:
python3 tools/repack_tp_to_pp.py --weights ~/glimmer-gfx906/weights
./glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --pp
./glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --pp --spec

# OpenAI-compatible HTTP/SSE server with DFlash-2
./glimmer-cli --weights /work/weights --port 8089 --spec
```
