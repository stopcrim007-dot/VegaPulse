# glimmer-gfx906

**Native C++20 / HIP inference engine for Muse-Glimmer-1.5-30B (Dense 27.8B) + DFlash-2 on dual AMD Instinct MI50 (gfx906 / Vega 20).**

Target speed: ~105–135 tok/s (code), ~85–105 tok/s (text), up to 512K context in pure HBM2 (FP16). End goal: OpenAI-compatible HTTP server (`/v1/chat/completions`) for Hermes Agent + open-source release on GitHub and a Habr article.

---

## Architectural Highlights

### Hybrid TP=2 AllReduce (`src/comm_b760.hpp`)
Auto-detection between **Direct P2P** (server boards `x8+x8` / `x16+x16`) and **Event-Driven Host-Mapped Zero-Copy** (`hipHostMallocMapped` + `hipEventRecord` + `hipStreamWaitEvent`) for desktop boards without P2P (e.g., B760 `x16 + x4`). Measured latency: **2.16 ms for 104 barriers** (52-layer model, TP=2).

### Native wave64 kernels (`src/kernels_wave64.hip`)
- `BlockQ4W64` packing: 34 bytes per 64 weights (FP16 scale + 32× nibble pairs).
- Fused 4× RMSNorm (Gemma-style pre/post norms), QK-Norm, Gated Attention, and Softcapping (`scale=0.19611613`, `cap=20.0`).
- GEMV/GEMM kernels for batch sizes 1–16, optimized for Vega 20 wave64 width.

### Hybrid KV Cache (`src/kv_cache.hpp`)
- **39 SWA layers**: ring buffer of 2048 slots (FP16), ~80 MB total.
- **13 Global layers**: full FP16 buffer (up to 512K context).
- `rollback()` support for speculative decoding.

### DFlash-2 block-diffusion drafter (`src/kernels_dflash.hip`)
Runs entirely on **GPU0** (PCIe 4.0 x16 CPU) to avoid B760 bus contention. 5 layers, non-causal attention (`causal=0`), `block_size=16`, `target_layers=[2, 14, 26, 38, 50]`, short-conv (`k=2, g=16`), selector head (`rank=256`, `top_k=16`).

---

## Directory Structure

```
src/
  model_spec.hpp          # Constants, BlockQ4W64, GlimHeader
  comm_b760.hpp           # CommBackend (P2P / Event Host-Mapped)
  kv_cache.hpp            # HybridKVCache (SWA ring + Global FP16)
  kernels_wave64.hip      # GEMV/GEMM, RMSNorm, RoPE, Gated Attention, Softcap
  kernels_dflash.hip      # DFlash-2 short-conv, non-causal attention, selector
  engine.hpp              # 52-layer GlimmerEngine graph (bs=1)
  main.cpp                # glimmer-cli runner

tools/
  convert_gguf_to_glim.py # GGUF -> .glim (main model, TP=2 split)
  convert_dflash_to_glim.py # GGUF -> .glim (DFlash-2 drafter)
  export_vocab.py         # GGUF tokenizer -> vocab.bin

tests/
  bench_event_b760.cpp    # Event-Driven AllReduce benchmark (104 barriers)
  test_layer0.cpp         # Layer 0 accuracy test (cosine similarity > 0.999)

docs/
  spec/
    SPEC_REPORT.md        # Full model spec (Muse-Glimmer-1.5-30B + DFlash-2)
    main_model.gguf.json  # 731 tensor shapes + metadata
    dflash.gguf.json      # 81 tensor shapes + metadata

weights/                  # Converted weights (18 GB total, gitignored)
  main_shard0.glim        # 7.9 GB (TP=2 shard 0)
  main_shard1.glim        # 7.9 GB (TP=2 shard 1)
  dflash_gpu0.glim        # 1.7 GB (DFlash-2 drafter)
  vocab.bin               # 3.2 MB (202,048 tokens)
```

---

## Reproduction Instructions

### Prerequisites
- **Hardware**: Dual AMD Instinct MI50 (gfx906), B760 or server board.
- **Software**: Podman, ROCm 7.14, Python 3.10+.
- **Container**: `ghcr.io/g0ldd1/ruby-gfx906:2.2.0` (includes `hipcc --offload-arch=gfx906`).

### Step 1: Convert GGUF weights to `.glim` format
```bash
# Main model (Muse-Glimmer-1.5-30B, TP=2 split)
python3 tools/convert_gguf_to_glim.py \
  --input /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --output weights/ \
  --tp 2

# DFlash-2 drafter
python3 tools/convert_dflash_to_glim.py \
  --input /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --output weights/dflash_gpu0.glim

# Vocabulary
python3 tools/export_vocab.py \
  --input /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --output weights/vocab.bin
```

### Step 2: Build with CMake + hipcc (inside container)
```bash
podman run --rm -v ~/glimmer-gfx906:/work:Z \
  ghcr.io/g0ldd1/ruby-gfx906:2.2.0 \
  bash -c "cd /work && mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc)"
```

### Step 3: Run tests and inference
```bash
# Layer 0 accuracy test (requires GPU)
podman run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  -v ~/glimmer-gfx906:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.0 \
  timeout 30s /work/build/test_layer0

# Full inference (52 layers, bs=1, 64 tokens)
podman run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  -v ~/glimmer-gfx906:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.0 \
  timeout 60s /work/build/glimmer-cli --weights /work/weights --tokens 64
```

---

## Roadmap

- [x] **Stage 0**: PCIe topology validation (`x16 + x4`), Event-Driven AllReduce benchmark (2.16 ms), GGUF shape extraction.
- [x] **Stage 1**: Repository initialization, model inventory, `CONTEXT_ANCHOR.md`.
- [x] **Stage 2**: Core headers (`model_spec.hpp`, `comm_b760.hpp`, `kv_cache.hpp`), full weight conversion (18 GB).
- [x] **Stage 3**: CPU build complete — `kernels_wave64.hip`, 52-layer engine graph, `test_layer0` and `glimmer-cli` binaries compiled. **Awaiting GPU availability for accuracy/speed tests.**
- [ ] **Stage 4**: `DFlashDrafter` C++ class, `hidden_states` extraction from layers `[2, 14, 26, 38, 50]`, batch verification (`bs=7..8`), KV-cache rollback.
- [ ] **Stage 5**: BPE tokenizer (prompt encoding), OpenAI API HTTP server (`/v1/chat/completions`), cold-start latency matrix (`16K -> 256K`), GitHub release.

---

## License

Apache 2.0 (model weights follow upstream Muse-Glimmer license).

---

**Current status**: Stages 0–3 complete (CPU build), commit `9642ad1`. Next: GPU validation tests, then DFlash-2 integration.
