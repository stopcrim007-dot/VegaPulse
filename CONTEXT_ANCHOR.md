# glimmer-gfx906

> **Текущий статус: VegaPulse v1.1.0** (27.12.2026). Ключевые замеры: Decode **53.28 tok/s** (пик, ctx=17), 45.01 tok/s @ 4K, Prefill **145.67 tok/s**, PP=2 **33.93–36.19 tok/s**. Полный журнал экспериментов v0.1 → v1.1.0 — в разделе «Журнал экспериментов» ниже; оперативный статус — [`STATUS-2026-12-27.md`](STATUS-2026-12-27.md).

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

> **Исторический срез (этап v0.x, до v1.1.0).** Актуальные показатели v1.1.0 — в «Журнале экспериментов, проверенных гипотез и замеров» ниже и в README.

| Mode | Precision / Layout | Speed | Latency | Avg Accepted |
| :--- | :--- | :---: | :---: | :---: |
| llama.cpp reference (`--spec-draft`) | `Q4_K_XL` + DFlash draft | 37.9 tok/s | — | — |
| TP=2 Standard Decode (`bs=1`) | `Q4_W64` + Fused `QKVGate` / `GateUpSwiGLU` + `uint4` PCIe | **27.23 tok/s** | `36.72 ms/tok` | `1.00 tok/step` |
| TP=2 Speculative (`--spec`, `DFlash-2`) | `Q4_W64` + Batched `FP16` Conv + GPU `Top-16` | **27.44 tok/s** | `36.45 ms/tok` | `2.42 tok/step` |
| PP=2 Standard Decode (`--pp`, `bs=1`) | `sdot4` `Q4×Q8` + single handoff | **22.51 tok/s** | `44.43 ms/tok` | `1.00 tok/step` |
| PP=2 Speculative (`--pp --spec`, `block=16`) | `sdot4` + full `block_size=16` window | **8.04 tok/s** | `124.37 ms/tok` | `2.98 tok/step` |

> **Summary:** `TP=2` (`27.19 tok/s` on `bs=1`, `26.62 tok/s` on `--spec`) outperforms `PP=2` because both MI50 cards read HBM2 concurrently, whereas full `block_size=16` verification increases acceptance to `2.98 tok/step` at the cost of 4x larger verification batch latency.

## Журнал экспериментов, проверенных гипотез и замеров (v0.1 → v1.1.0)

> **Стенд:** 2× AMD Radeon Pro VII (`gfx906`, 32 GB HBM2), материнская плата B760, PCIe без XGMI/P2P.
> **Модель:** Muse Glimmer 1.5 30B (52 слоя) + DFlash-2. Все замеры — на реальном железе, воспроизводимы CLI-флагами из README.

### Базовая линия (v0.1)

| Режим | Замер |
| :--- | :---: |
| TP=2 + DFlash-2 (`--spec`) | **19.25 tok/s** (51.95 ms/tok) |
| TP=2 Prefill (по-токенный) | ~35.00 tok/s |
| PP=2 + DFlash-2 (`--pp --spec`) | **8.04 tok/s** |

### Успешные инженерные решения (подтверждены замерами, вошли в кодовую базу)

1. **Zero-LDS Register-Only `sdot4` GEMM** (`__builtin_amdgcn_sdot4`, `src/kernels_wave64.hip`; коммиты `c99fa5e` → `ee2a0ea` → `c62309b`): отказ от LDS-тайлинга и `__syncthreads()` поднял пропускную способность LM Head `[101024 × 6656]` с 122.3 GB/s (LDS 32×8) и 2.598 ms (rocBLAS FP16) до **257.7 GB/s** (0.396–1.386 ms).
2. **Баланс регистров 2-Row High-Occupancy `sdot4` (8 VGPR) + 2D-грид `blockIdx.y * 4`** (коммиты `1046080`, `b0991e8`): раздельная диспетчеризация dec4 (8 float-аккумуляторов) и pf8 дала рост 35.80 → 37.88 → **43.16 tok/s**; 2D-грид по batch снял ограничение на размер батча верификации без spilling VGPR.
3. **Fused SwiGLU + Quantize Q8** (`fused_swiglu_quantize_q8_kernel`): вычисление `(gate * sigmoid(gate)) * up` + квантование в BlockQ8W64 за один проход без промежуточного FP16-буфера — экономия **~540 МБ** трафика HBM2 на шаг.
4. **Zero-PCIe VRAM Pipeline для DFlash-2 + локальный VRAM lookup** (`embed_lookup_rmsnorm_kernel`; коммит `e0c571e`): перенос `target_feats`, `anchor_embd` и `block_norm` на прямые D2D-копии в HBM2 GPU0 и поиск эмбеддингов в VRAM подняли скорость с 43.16 до **45.19 tok/s**.
5. **Custom PCIe AllReduce** (`src/comm_b760.hpp`; коммит `6fd567f`) под wave64: размер блока 64 потока загрузил все 64 CU чипа вместо четверти.
6. **8-волновой векторизованный `__half2` Flash-Decoding** (`gated_attn_batch_f16_kernel`, 512 потоков/голову): параллельный онлайн-softmax по 8 волнам с векторизованным чтением `half2` ускорил шаг на длинном контексте и поднял пик генерации на коротком контексте до **53.28 tok/s** (18.77 ms/tok). *(v1.1.0)*
7. **Исправление кольцевого буфера DFlash-2** (`src/dflash.hpp` + `src/kernels_dflash.hip`): ограничение диапазона внимания `t_start = max(0, cache_len - max_slots)` и разбиение записи `hipMemcpyAsync` на границе `max_slots = 2048` устранили перезапись соседних слоёв и 64-кратное перечитывание кольца при `pos > 2048` — на 4K контекста TP=2 вырос до **45.01 tok/s**, PP=2 — до **36.19 tok/s**. *(v1.1.0)*
8. **Пакетный Prefill `PF_CHUNK = 256`**: увеличение чанка префилла с 64 до 256 токенов подняло скорость префилла на 1024 токенах с 138.96 до **145.67 tok/s** (7.03 s). *(v1.1.0)*

### Провальные гипотезы и антипаттерны (НЕ повторять!)

1. **4-Row `sdot4` (20 float-аккумуляторов)**: проигрывает 2-Row (`1.54 ms` / `178.5 GB/s` против `1.386 ms` / `257.7 GB/s`) из-за падения SIMD wave occupancy на `gfx906` (коммит `ee2a0ea`, заменён в `c62309b`).
2. **Квантование матриц динамической свёртки драфтера (`attn_conv_proj`, `ffn_conv_proj`) в Q4_W64**: убивает качество драфтера (avg tok/step падает с 2.46 до 1.00, скорость рушится с 45.19 до 19.08 tok/s). Эти 10 матриц строго держать в FP16.
3. **Расширение окна обучения драфтера `active_block = 8` вместо 6**: снижает среднее принятие (2.13 против 2.46 tok/step), так как драфтер обучен на блоке длины 6. Оптимально: `active_block = 6`, передача до 5 черновых токенов (batch = 6).

### Сравнительный бенчмарк с пропатченным llama.cpp-rocm7 (llama-muse)

Конфигурация llama-muse: `--model-draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-draft-n-max 6 --split-mode layer --tensor-split 44,56 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`

| Система | Prefill | Decode |
| :--- | :--- | :--- |
| llama-muse (1K..128K) | 181.92–269.23 tok/s | 69.56 tok/s (1K); 30.20–36.50 tok/s (4K..128K) |
| **VegaPulse v1.1.0** | **145.67 tok/s** | **53.28 tok/s** (ctx=17, **+40.6%** быстрее ванильного llama.cpp 37.9 tok/s); 45.01 tok/s (ctx=4096, код); 33.78 tok/s (ctx=16384, код); PP=2: 33.93–36.19 tok/s |

Полные таблицы контекстного масштабирования: [`bench_128k_results.md`](bench_128k_results.md) (VegaPulse) и [`llama_cpp_128k_results.md`](llama_cpp_128k_results.md) (llama-muse).

### Главные резервы для v1.2.0

1. Перевод KV-кэша с FP16 на Q8_0 — 2× меньше трафика HBM2 на 16K–128K.
2. Top-1 argmax-ядро для LM Head верификатора вместо Top-16.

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
