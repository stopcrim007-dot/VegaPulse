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

## Benchmarks (`Muse-Glimmer-1.5-30B` Dense 30B, 52 Layers, `2x MI50 32GB`)

| Mode | Precision / Layout | Speed | Latency | Avg Accepted |
| :--- | :--- | :---: | :---: | :---: |
| Standard Decode (`bs=1`) | `Q4_W64` + Fused `QKVGate` / `GateUpSwiGLU` | **24.92 tok/s** | `40.14 ms/tok` | `1.00 tok/step` |
| Speculative (`--spec`, `DFlash-2`) | `Q4_W64` + `FP16` Conv + Single-Pass Verify | **26.54 tok/s** | `37.67 ms/tok` | `2.42 tok/step` |

## Build & Run
```bash
# Build inside ROCm gfx906 container
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j\$(nproc)

# Standard CLI decode (bs=1)
./glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128

# Speculative DFlash-2 CLI decode
./glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --spec

# OpenAI-compatible HTTP/SSE server with DFlash-2
./glimmer-cli --weights /work/weights --port 8089 --spec
```
