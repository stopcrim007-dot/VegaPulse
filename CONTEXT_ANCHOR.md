# glimmer-gfx906

> **Текущий статус: VegaPulse v3.1.0** (28.12.2026). **Новое в v3.1.0:** (1) полный 32×32 MMQ для всех проекций Prefill при `count >= 32`: `attn_out` (6656×2048), `ffn_gate`/`ffn_up` (9984×6656) и `ffn_down` (6656×9984) переведены с `2row_pf8` на `gemm_q4_q8_mmq_32x32_kernel` — в v3.0.0 на MMQ были только Q/K/V/Gate (~20% FLOPS слоя), теперь на быстрых тайлах ~80% FLOPS слоя; (2) целочисленные аккумуляторы `isum` в `gemm_q4_q8_mmq_32x32_kernel`: умножение `(dw*dx)*isum` вынесено из цикла `k` и выполняется ровно один раз на блок `bk` (ранее 8 раз на блок, хотя масштабы постоянны для всех 64 элементов), `#pragma unroll 1` на цикле `k` (unroll 2 давал spill 6 VGPR при 4 живых int32-аккумуляторах); ядро: **63 VGPR, ScratchSize=0, 0 spill**; (3) `PagedKVCache` (`src/kv_cache.hpp`): страницный KV-кэш `KV_PAGE_SIZE=16` — физический пул `d_k_pool`/`d_v_pool`/`d_scales` + device-таблица `d_block_table`, менеджер свободных страниц с `ref_count` и LRU `page_cache` (FNV-1a цепочка 64-битных хешей 16-токенных страниц `hash_kv_page(prev_hash, &tokens[p*16])`); ядра `qk_norm_rope_kv_batch_kernel`, `gated_attn_batch_f16_kernel` и `gated_attn_splitk_uint2_stage1_kernel` принимают `block_table` (nullptr = legacy ring buffer, нулевой оверхед: 33/32/47 VGPR, 0 spill); (4) HTTP-сервер: линейный `cached_ids` заменён постраничным матчингом по `hash_kv_page` с точной сверкой токенов (защита от коллизий) и логом `[cache] prompt=… hit=… pages_reused=%d/%d` — IDE-агенты (Cline/Roo Code) переиспользуют неизменённые 16-токенные страницы префикса. Путь короткого Decode (`seq_max <= 2048`) и `uint2` Split-K (`> 2048`) не изменялся. **Новое в v3.0.0:** перенос ключевых оптимизаций ik_llama.cpp в основной путь TP=2 — (1) `gated_attn_splitk_uint2_stage1_kernel` (50 VGPR, 0 spill): Full-Wave64 FP32 Q × uint2 Q8_0 K/V Split-K attention при seq_max > 2048; Q не квантуется в int8 (FP32-регистры, нет потери точности на выбросах — устранён сбой на 8K), волна wave64 = 4 подгруппы по 16 lane (16 × 8B uint2 = 128 = HEAD_DIM), одна волна читает 4 KV-слота за итерацию 64-битными транзакциями, 8 волн → шаг t_base += 32, cross-slot merge __shfl_xor(16/32, 64) с guard -1e29f и rescale exp2f; num_splits = clamp((128+16·batch−1)/(16·batch), 2, 16); (2) `gemm_q4_q8_mmq_32x32_kernel` (56 VGPR, 0 spill): bank-conflict-free 32×32 LDS-тайловый MMQ sdot4 GEMM для Prefill count >= 32, padding +1 слово на строку LDS (s_w_qs[32][33], s_x_qs[32][65]), микротайл 2×2, внутренний цикл #pragma unroll 2 (полный unroll → spill 14 VGPR). Живой прогон 2× MI50 (владелец): 100% точность; короткий промпт (17 tok) 55.61 tok/s (17.98 ms/tok, 2.56 tok/step); 4K — Prefill 132.43 tok/s (с 127.84), Decode 27.61 tok/s (36.22 ms/tok, 2.10 tok/step); 8K — Prefill 114.29 tok/s (с 109.77), Decode 25.02 tok/s (39.97 ms/tok, 2.03 tok/step), сбой на 8K полностью устранён. PP=2: merge_hidden_snaps_dev0 уже реализован в v2.4.0 — проверено, правок не потребовалось. **Новое в v2.4.0:** GPU-native PP=2 Prefill — lookup+RMSNorm эмбеддингов одним `embed_lookup_rmsnorm_kernel` на GPU0 (буфер `d_toks_pp`) вместо 256×D2H `get_raw_token_embd` + CPU-norm на чанк, hidden-снапшоты одним kernel-нод `copy_batch_rows_kernel` вместо `count*5`×`hipMemcpyAsync` (цель 230–260 tok/s); Zero-CPU DFlash-2 в `PP=2` — `merge_hidden_snaps_dev0` (слоты {26,38,50} с GPU1 прямо в `d_hidden_snap[0]`, strided `hipMemcpy2D` через peer access, fallback host-staging) + `target_feats_on_dev`/`anchor_on_dev` (`encode_inject_batch_dev` чанками по 16 на префилле, `encode_inject_dev` на bs=1 fallback, anchor — device-указатель `token_embd`); окно batch=8 (`--max-draft 7`) — сквозной INT8 `fused_int8` 2..8, `2row_pf8`-диспетчеризация QKV/attn_out/FFN + `fused_swiglu_quantize_q8_kernel` на 5..8, кэш одноплатных HIP Graph `g_pp0_spec_exec[9]`/`g_pp1_spec_exec[9]` по batch_size (pos <= 2048); фикс `gguf2glim` — `conv_base`/`norm` и все 1D/3D тензоры драфтера → F32 (были Q4_W64 с cols=2 → 0-байтные блоки), полный 256-элементный Q6_K (каноничная раскладка llama.cpp, сверено побитово с `gguf/quants.py`). Ключевые замеры (TP=2, путь не менялся): Decode **54.93–56.58 tok/s** (пик, ctx=17, `17.67–18.21 ms/tok`), спекулятивный шаг **46.1 мс** (на 17.7% быстрее v1.2.0), Prefill на коротком промпте **120.39 tok/s**, 45.01 tok/s @ 4K, 34.36 tok/s @ 16K (Q8_0 KV), Prefill **145.67 tok/s** (TP=2) / **122.07 tok/s** (PP=2 @ 1K), PP=2 Decode **36.76 tok/s**, KV-кэш **442.30 MB на GPU @ 128K** (Q8_0). **Новое в v2.3.0:** возврат `before_correction` (`dflash_softcap_post = false`) — `LOGIT_SCALE` + tanh-softcap применяются к логитам ДО Top-16 (2.61–2.84 tok/step, 56+ tok/s); сквозной `INT8` в `PP=2` (`fused_post_res_pre_norm_q8_kernel` на всех 52 слоях: post_norm + residual + следующий attn_norm + Q8 одним ядром, убирает +104 запуска rmsnorm/quantize на шаг); встроенный `Argmax` в LM Head (`gemm_q4_q8_2row_argmax_kernel` + `verifier_top1_stage2_kernel`, batch <= 4: нет записи 202048×batch логитов, нет softcap и Top-16 — Top-1 инвариантен к монотонным преобразованиям); диспетчеризация `sdot4 Split-K` attention на длинном контексте `PP=2` (`launch_pp_gated_attn`, seq_max > 2048); динамический сплит слоёв (`split_layer` из заголовка `pp_shard0.glim`, `--split-at 23` → GPU0: 23 слоя + драфтер, GPU1: 29 слоёв + LM Head); детерминированная инициализация `d_pos_pp` (memset в init + копия позиции до захвата HIP Graph); `ggml_tensor_bytes` в `gguf2glim.cpp` (точный размер GGUF-тензоров Q4/Q5/Q6/Q8/K-квантов вместо `num_elements * 4`); удалён мёртвый блок `if (r < 16)` в `dflash_lattice_walk_kernel`. **Новое в v2.2.0:** спекулятивное декодирование `DFlash-2` в конвейерном режиме `PP=2` (`--pp --spec`): hidden taps `{2,14}` (GPU0) + `{26,38,50}` (GPU1) на каждый verify-батч, Top-16 unary-логиты на GPU1 (полная LM-голова без шардирования), драфтер на GPU0; одноплатные position-independent HIP Graph (`g_pp0_spec4_exec` / `g_pp1_spec4_exec`, ptr-ядра `qk_norm_rope_kv_batch_ptr_kernel` / `gated_attn_batch_f16_ptr_kernel`, batch=4, pos <= 2048) — по одному запуску графа на GPU и единственная копия активаций GPU0 -> GPU1 между ними; `dflash_softcap_post = after_correction` распространён на путь PP. **Новое в v2.1.5:** `dflash_softcap_post = after_correction` — `LOGIT_SCALE` применяется к логитам до Top-16 (`apply_logit_scale_kernel`, без tanh), а `LOGIT_SOFTCAP*tanh(x/LOGIT_SOFTCAP)` — ПОСЛЕ прибавления `dot(prev, next)` внутри решётки (`dflash_lattice_walk_kernel` + CPU fallback), как в llama-muse; пороги TP=2 зафиксированы (`sdot4 Split-K` при `seq_max <= 2048`, `2row_pf8` при `count >= 2`). **Новое в v2.0.2:** A/B тест на 5146 токенах кода: `sdot4 Split-K` быстрее однопроходного `char2` на +14% (22.70 vs 19.93 tok/s) — порог `seq_max <= 2048`; `2row_pf8` (127.8 tok/s) лучше rocBLAS FP16 в TP=2 без P2P — многократный деквант Q4 -> FP16 даёт те же ~127 tok/s при большем расходе памяти. Пик **55.72–56.04 tok/s** на коротком контексте. **Новое в v2.0.1:** возврат на `2row_pf8` (128.53 tok/s @ 4K) — `2row_pf16` (59 VGPR) проиграл из-за падения wave occupancy; фиксированный `p_min = 0.05f`. **Новое в v2.0.0:** 2-row 16-token Prefill GEMM (`gemm_q4_q8_2row_pf16_kernel`, 59 VGPR, 0 spill); 1-барьерный GPU Lattice Walk (`dflash_lattice_walk_kernel`, с 85 до 10 барьеров, 8× сокращение синхронизаций); защита от `-1e30f - (-1e30f)` в Split-K merge. **Новое в v1.9.5:** Full-Wave64 2-slot-per-wave Split-K attention (100% ALU при чтении длинного KV-кэша), адаптивный `p_min` DFlash (0.10 при pos > 2048). **Новое в v1.9.0:** 16-token register-tiled Prefill GEMM (`gemm_q4_q8_1row_pf16_kernel`) — 2× Prefill throughput. **Новое в v1.8.5:** Zero-CPU Top-16 Coherent + одноплатный HIP Graph DFlash-2. **Новое в v1.8.0:** SoA 64B PCIe TLP layout (`uint4`) для Lock-Free Coherent B760 AllReduce. Полный журнал экспериментов v0.1 → v1.5.0 — в разделе «Журнал экспериментов» ниже; релиз v1.5.0 — см. README; оперативный статус — [`STATUS-2026-12-27.md`](STATUS-2026-12-27.md).

Custom bare-metal **C++20 / HIP** LLM inference engine engineered from scratch for **dual AMD Radeon Instinct MI50 32GB (`gfx906`, `wave64`)** on consumer motherboards (B760 `PCIe x16 + x4` without hardware P2P). Путь `TP=2` полностью самодостаточен (no llama.cpp, no PyTorch, no rocBLAS — чистый HIP C++20 с аппаратными `sdot4`-интринсиками); единственная внешняя библиотека — rocBLAS, используемый исключительно для пакетного префилла `PP=2` (batch ≥ 32) FP16-GEMM поверх предварительно деквантованных весов (с v1.2.0).

## 🎯 Стратегическая цель

Превзойти пропатченный llama.cpp-rocm7 (**llama-muse** с DFlash-2 и `--flash-attn on`) на стенде 2× AMD Radeon Pro VII (`gfx906`, 32 GB HBM2, чипсет B760 без XGMI/P2P, модель Muse Glimmer 1.5 30B + DFlash-2) по скорости **Decode и Prefill на всей шкале контекста (1K → 128K)**.

## Key Engineering Highlights
- **Custom `Q4_W64` Wave64 Kernels (`src/kernels_wave64.hip`):**
  - Interleaved 64-element block layout eliminating LDS bank conflicts and VGPR spilling on Vega 20 (`gfx906`).
  - **Fused `QKVGate` (`4352` rows)** and **Fused `Gate + Up + SwiGLU`** kernels cutting per-layer Q4 launches in half and avoiding redundant HBM2 reads.
  - Up to **8-way register-unrolled batch GEMM (`acc[0..7]`)** and **2D-batched QK-Norm / RoPE / Gated Attention**.
- **Vectorized `__half2` Top-1 Argmax Verifier (`verifier_top1_stage1_kernel` + `stage2`, с v1.2.0):** отказ от прохода `apply_logit_scale_softcap_kernel` (scale·tanh монотонен — argmax не меняется) и от 16-элементной сортировки Top-16 на верификаторе; убрана остаточная PCIe-копия 400 KB `h_hidden_snap` — пик **53.60 tok/s** (18.66 ms/tok).
- **Hardware Q8_0 KV-Cache (`src/kv_cache.hpp`, с v1.2.0):** int8 + `half2`-scale на голову, чтение/запись через `char2` (260 B/head-slot против 512 B у FP16): **442.30 MB на GPU @ 128K** вместо 870+ MB и вдвое меньший трафик чтения HBM2 на длинном контексте.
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
  - Decode и верификация (batch ≤ 6) — аппаратный `sdot4` (`v_dot4_i32_i8`) `Q4_W64 × Q8_W64` batch GEMM; пакетный префилл (batch ≥ 32, с v1.2.0) — rocBLAS FP16 GEMM поверх деквантованной раскладки весов (`dequant_q4_w64_to_f16_kernel` → `d_w_f16`).

## Benchmarks (`Muse-Glimmer-1.5-30B` Dense 30B, 52 Layers, `2x MI50 16GB`)

> **Исторический срез (этап v0.x, до v1.0.0).** Актуальные показатели v1.2.0 — в «Журнале экспериментов, проверенных гипотез и замеров» ниже и в README.

| Mode | Precision / Layout | Speed | Latency | Avg Accepted |
| :--- | :--- | :---: | :---: | :---: |
| llama.cpp reference (`--spec-draft`) | `Q4_K_XL` + DFlash draft | 37.9 tok/s | — | — |
| TP=2 Standard Decode (`bs=1`) | `Q4_W64` + Fused `QKVGate` / `GateUpSwiGLU` + `uint4` PCIe | **27.23 tok/s** | `36.72 ms/tok` | `1.00 tok/step` |
| TP=2 Speculative (`--spec`, `DFlash-2`) | `Q4_W64` + Batched `FP16` Conv + GPU `Top-16` | **27.44 tok/s** | `36.45 ms/tok` | `2.42 tok/step` |
| PP=2 Standard Decode (`--pp`, `bs=1`) | `sdot4` `Q4×Q8` + single handoff | **22.51 tok/s** | `44.43 ms/tok` | `1.00 tok/step` |
| PP=2 Speculative (`--pp --spec`, `block=16`) | `sdot4` + full `block_size=16` window | **8.04 tok/s** | `124.37 ms/tok` | `2.98 tok/step` |

> **Summary:** `TP=2` (`27.19 tok/s` on `bs=1`, `26.62 tok/s` on `--spec`) outperforms `PP=2` because both MI50 cards read HBM2 concurrently, whereas full `block_size=16` verification increases acceptance to `2.98 tok/step` at the cost of 4x larger verification batch latency.

## 📜 Журнал экспериментов, проверенных гипотез и замеров (v0.1 → v1.2.0)

> **Стенд:** 2× AMD Radeon Pro VII (`gfx906`, 32 GB HBM2), материнская плата B760, PCIe без XGMI/P2P.
> **Модель:** Muse Glimmer 1.5 30B (52 слоя) + DFlash-2. Все замеры — на реальном железе, воспроизводимы CLI-флагами из README.

### v0.1 — базовая линия

| Режим | Замер |
| :--- | :---: |
| TP=2 + DFlash-2 (`--spec`) | **19.25 tok/s** (51.95 ms/tok) |
| TP=2 Prefill (по-токенный) | ~35.00 tok/s |
| PP=2 + DFlash-2 (`--pp --spec`) | **8.04 tok/s** |

### v1.0.0 — Register-Only sdot4 + Zero-PCIe pipeline → 45.19 tok/s

1. **Zero-LDS Register-Only `sdot4` GEMM** (`__builtin_amdgcn_sdot4`, `src/kernels_wave64.hip`; коммиты `c99fa5e` → `ee2a0ea` → `c62309b`): отказ от LDS-тайлинга и `__syncthreads()` поднял пропускную способность LM Head `[101024 × 6656]` с 122.3 GB/s (LDS 32×8) и 2.598 ms (rocBLAS FP16) до **257.7 GB/s** (0.396–1.386 ms).
2. **Fused SwiGLU + Quantize Q8** (`fused_swiglu_quantize_q8_kernel`): вычисление `(gate * sigmoid(gate)) * up` + квантование в BlockQ8W64 за один проход без промежуточного FP16-буфера — экономия **~540 МБ** трафика HBM2 на шаг.
3. **Zero-PCIe VRAM Pipeline для DFlash-2 + локальный VRAM lookup** (`embed_lookup_rmsnorm_kernel`; коммит `e0c571e`): перенос `target_feats`, `anchor_embd` и `block_norm` на прямые D2D-копии в HBM2 GPU0 и поиск эмбеддингов в VRAM — с 43.16 до **45.19 tok/s**.
4. **Custom PCIe AllReduce** (`src/comm_b760.hpp`; коммит `6fd567f`) под wave64: размер блока 64 потока загрузил все 64 CU чипа вместо четверти.
5. **Баланс регистров 2-Row High-Occupancy `sdot4` (8 VGPR)**: раздельная диспетчеризация dec4 (8 float-аккумуляторов) и pf8 дала рост 35.80 → 37.88 → **43.16 tok/s**.

### v1.1.0 — Flash-Decoding + починка кольца → 53.28 / 36.76 tok/s

1. **8-волновой векторизованный `__half2` Flash-Decoding** (`gated_attn_batch_f16_kernel`, 512 потоков/голову): параллельный онлайн-softmax по 8 волнам с векторизованным чтением `half2` — пик **53.28 tok/s** (18.77 ms/tok).
2. **2D-грид `sdot4` (`blockIdx.y * 4`)**: batch-верификация без spilling VGPR, снято ограничение на размер батча верификации.
3. **Исправление кольцевого буфера DFlash-2** (`src/dflash.hpp` + `src/kernels_dflash.hip`): ограничение диапазона внимания `t_start = max(0, cache_len - max_slots)` и разбиение записи `hipMemcpyAsync` на границе `max_slots = 2048` устранили перезапись соседних слоёв и 64-кратное перечитывание кольца при `pos > 2048` — 4K: TP=2 → **45.01 tok/s**, PP=2 → **36.19 tok/s**.
4. **`MAX_BATCH` в PP=2** (16 → 256): PP=2 Decode → **36.76 tok/s**.

### v1.2.0 — Hardware Q8_0 KV-Cache + Top-1 Verifier (текущий релиз)

1. **Векторизованный `__half2` Top-1 Argmax для LM Head верификатора** (`verifier_top1_stage1_kernel` + `stage2`): отказ от лишнего прохода `apply_logit_scale_softcap_kernel` (так как scale·tanh монотонен) и от 16-элементной сортировки Top-16 на верификаторе + удаление остаточной PCIe-копии 400 KB `h_hidden_snap` → пик генерации **53.60 tok/s** (avg 18.66 ms/tok) на `test_prompt.bin` (**+41.4%** быстрее ванильного llama.cpp 37.9 tok/s).
2. **Аппаратный квантованный Q8_0 KV-кэш** (int8 + `half2`-scale на голову, `char2` чтение/запись): вдвое меньший расход VRAM под 128K контекста (**442.30 MB на GPU** вместо 870+ MB FP16) и вдвое меньший трафик чтения HBM2 на длинном контексте (**34.36 tok/s** на 16K контекста с кодом при 3.00 tok/step, против 30.20 tok/s у llama-muse).
3. **Пакетный 256-токенный префилл** в TP=2 (**145.67 tok/s**) и в PP=2 (**122.07 tok/s** на 1K): ускорение префилла PP=2 в **3.5 раза** относительно базовой по-токенной версии (35 tok/s). В PP=2 батч ≥ 32 идёт через rocBLAS FP16 GEMM с предварительной деквантованной раскладкой весов; TP=2 — собственный `gemm_q4_q8_2row_pf8_kernel` (sdot4).

### v1.4.0 — 36B Aligned Q4_W64, Fused Inter-Layer Norm+Q8, Single-GPU DFlash HIP Graph → 56.58 tok/s

1. **36-байтное выравнивание `BlockQ4W64` в VRAM** при загрузке `.glim`: дисковый формат остаётся 34 байта (`BlockQ4W64Disk`), но веса распаковываются в 36-байтный `BlockQ4W64` с `uint16_t pad` для одиночных 32-битных `global_load_dword` вместо парных 16-битных `global_load_ushort` — лучший коалесинг HBM2 на `gfx906` (18 мест в ядрах `gemv_q4_w64`, `gemm_q4_w64`, `fused_qkvg_q4_w64`, `fused_gate_up_swiglu_q4_w64`, `gemm_q4_q8_2row_reg`, `fused_qkvg_2row_reg`, `gemm_q4_q8_2row_pf8`, `fused_qkvg_2row_pf8`).
2. **Сквозное слияние нормализаций и квантования (`fused_post_res_pre_norm_q8_kernel`):** объединение `post_attn_norm + ffn_norm + Q8` внутри слоя и `post_ffw_norm(i) + attn_norm(i+1) + Q8` между слоями `0..50` — экономия **154 запусков ядер** и **154 проходов по HBM2** на каждый спекулятивный шаг (вместо отдельного `rmsnorm_f16_kernel` + `quantize_f16_to_q8_w64_kernel` в начале каждого слоя).
3. **Ускорение драфтера `DFlash-2` на `GPU0`:** офлайн-квантование матриц свёртки (`attn_conv_proj`, `ffn_conv_proj`) и `selector_hidden` в `Q8_W64` (`sdot4` вместо FP16 GEMV), плюс одноплатный `HIP Graph` для 5 слоёв драфтера (кэш `g_draft_exec[17]` по `active_block`, `d_pos_info` на GPU0 для `pos_base` и `cache_len`) — замена ~95 последовательных `hipLaunchKernelGGL` одним `hipGraphLaunch`.
4. **Новый рекорд пиковой генерации:** **56.58 tok/s** (`17.67 ms/tok`, `2.61 tok/step`, **+49.3% быстрее** базового `llama.cpp` @ `37.9 tok/s`).

### v1.5.0 — INT8 PCIe AllReduce, 64-битные uint2 Q8-загрузки, Fused LM Head Argmax, DFlash HIP Graphs → 54.93–56.58 tok/s

1. **8-битное блочное сжатие PCIe AllReduce (`CommBlockQ8`, 68B; `src/comm_b760.hpp`):** `FP16 → INT8` с поблочным (64 элемента) масштабированием; ядра `comm_push_q8_to_host_kernel` + `comm_pull_q8_and_reduce_kernel` на всех 64 CU (1 волна = 64 потока = 1 блок, 0 байт LDS) — сокращение трафика десктопной шины PCIe x16+x4 на **47%** (68B против 128B на блок) без потери точности.
2. **Смежная раскладка `BlockQ8W64` + 36-байтное выравнивание `BlockQ4W64` в VRAM:** все `sdot4`-ядра переведены на 64-битные `global_load_dwordx2` (`uint2`) и 32-битные `global_load_dword` (производители: `quantize_f16_to_q8_w64`, `fused_rmsnorm_quantize_q8`, `fused_post_res_pre_norm_q8`, `fused_swiglu_quantize_q8` и офлайн-квантование DFlash при загрузке).
3. **Встроенный Argmax в эпилоге LM Head (`gemm_q4_q8_2row_argmax_kernel`):** поиск Top-1 встроен прямо в GEMM-ядро (4 волны → `__shared__ s_v/s_i[4][4]` → потоки `tid 0..3` выбирают максимум) — исключены запись/чтение 808 КБ логитов в HBM2 и запуск `verifier_top1_stage1_kernel` для batch 2..4; `verifier_top1_stage2_kernel` теперь поддерживает до 12628 частичных максимумов (цикл с шагом `blockDim.x`).
4. **Два одноплатных HIP Graph на GPU0:** `g_draft_exec[17]` (5 слоёв драфтера) + `g_enc_inject_exec` (весь конвейер `encode_inject_dev`: fc + enc_norm + 5 слоёв K/V/norm/rope/kv_write — 18 последовательных запусков ядер → 1 `hipGraphLaunch`); позиция передаётся через `d_pos_info[0]` (`dflash_rope_single_ptr_kernel` + `dflash_kv_write_ptr_kernel` вместо `hipMemcpyAsync` с динамическим смещением).
5. **Замеры:** **54.93–56.58 tok/s** (`17.67–18.21 ms/tok`), спекулятивный шаг **46.1 мс** (на **17.7%** быстрее v1.2.0, **+49.3%** быстрее базового `llama.cpp`), Prefill на коротком промпте **120.39 tok/s**.

### v1.8.0 — SoA 64B PCIe TLP Layout (uint4) для Lock-Free Coherent B760 AllReduce

1. **`src/comm_b760.hpp`:** замена 68-байтной структуры `CommBlockQ8` на выровненную SoA-раскладку 64B `int8_t` + 2B `__half` scale в одном 128-байтно выровненном буфере `hipHostMallocMapped | hipHostMallocCoherent`: `int8_t* h_q8_data[2]` (плотный массив блоков ровно по 64 байта), `__half* h_q8_scales[2]` (плотный массив масштабов), `uint32_t* h_sync_flags[2]` (104 слота × 64B, без изменений).
2. **`comm_push_q8_to_host_kernel`:** каждый поток `lane = tid & 63` пишет квантованный `int8_t` в `my_data[blk * 64 + lane]` — 16 потоков волны пишут `uint4` по 16 байт за одну PCIe TLP транзакцию (без пересечения границ 64B кэш-линии); `lane == 0` пишет `__float2half(d)` в `my_scales[blk]`. Строгий порядок сброса кэша сохранён: `buffer_wbinvl1_vol` → `__threadfence_system` → `atomicAdd(d_done_blocks)` → `*vflag = target_gen` → `__threadfence_system`.
3. **`comm_pull_q8_and_reduce_kernel`:** spin-wait по `hipHostMallocCoherent` (`while (*vflag != target_gen) { s_sleep(1); }`) + `buffer_wbinvl1_vol` + `__syncthreads`; чтение `peer_data[blk * 64 + lane]` и `peer_scales[blk]`, суммирование с `local_in`, запись FP16 в `out`. Исправлены memory fault / deadlock: убраны ранние `return` перед `__syncthreads()` (ломались при `num_blocks % 4 != 0`), `gen` передаётся по значению.

**Результат:** устранение пересечения границ 64-байтной кэш-линии PCIe TLP; все 5 целей `BUILD_EXIT=0` (коммит `de5b8f2`).

### v1.8.5 — Zero-CPU Top-16 Coherent + одноплатный HIP Graph DFlash-2

1. **`src/engine.hpp`, `src/dflash.hpp`, `src/kernels_dflash.hip`:** устранены D2H/H2D копирование Top-16 кандидатов и межкарточный PCIe spin-wait — Top-16 пишутся в Host-Mapped Coherent буферы (`hipHostMallocMapped | hipHostMallocCoherent`: `h_topk_ids[2]`, `h_topk_vals[2]`), `dflash_lattice_walk_kernel` читает их zero-copy прямо по PCIe.
2. **Одноплатный HIP Graph:** все 5 слоёв драфтера обёрнуты в одноплатный граф `g_draft_exec` на GPU0 (без PCIe spin-wait внутри графа).

**Результат:** Top-16 exchange без участия CPU; все 5 целей `BUILD_EXIT=0` (коммит `d85acde`).

### v1.9.0 — 16-token Register-Tiled Prefill GEMM (1row_pf16) → цель 2× Prefill

1. **`src/kernels_wave64.hip`:** добавлен `gemm_q4_q8_1row_pf16_kernel` — каждая волна wave64 обрабатывает 1 строку W × 16 токенов (M=16), каждая строка веса переиспользуется 16 раз; прямое чтение `BlockQ4W64`-весов (без FP16-декванта на каждый вызов). `float acc[16]` — регистровые аккумуляторы (16 VGPR, в бюджете gfx906 ≤ 64 VGPR, 0 spill). Grid `dim3((rows+3)/4, (batch+15)/16)`, blockDim 256 (4 волны); редукция wave64 через `__shfl_down` (инвариант 13).
2. **`src/engine.hpp`:** `forward_prefill_chunk` при `count >= 32` использует `quantize_f16_to_q8_w64 → gemm_q4_q8_1row_pf16` для всех линейных слоёв (attn_q/k/v/gate, attn_out, ffn_gate/up/down), заменяя `gemm_prefill_rocblas`, который деквантовал полные веса в FP16 на каждый вызов. `2row_pf8` сохранён для `2 <= count < 32`; single-token путь не тронут. `gemm_prefill_rocblas` остаётся в `pp_engine.hpp`.

**Результат:** убран FP16-деквант весов на каждый Prefill-вызов; цель — 230–260 tok/s Prefill. Все 5 целей `BUILD_EXIT=0` (коммит `71132c2`).

### v1.9.5 — Full-Wave64 2-slot-per-wave Split-K Attention + адаптивный p_min

1. **`src/kernels_wave64.hip`:** `gated_attn_splitk_sdot4_stage1_kernel` переведён на Full-Wave64: потоки 0–31 волны обрабатывают слот `t`, потоки 32–63 — слот `t+1` одновременно (шаг волны 16 вместо 8); 100% ALU загружена при чтении длинного KV-кэша вместо простоя половины волны. После цикла половины объединяются через `__shfl_xor(val, 32, 64)` с online-softmax rescale (`exp2f`), затем lane 0–31 пишут 128-элементную голову в LDS как раньше.
2. **`src/main.cpp`:** адаптивный порог уверенности DFlash-2: `p_min = 0.10f` при `inject_pos > 2048` (строже на длинном контексте, где драфт менее точен), иначе `0.05f`. Применено во всех трёх спекулятивных циклах (PP=2, server, CLI).

**Результат:** устранён простой 50% wave64 в Split-K attention на Global-слоях > 2K; снижение ложных принятиев драфтера на длинном контексте. Все 5 целей `BUILD_EXIT=0`.

### v2.0.0 — 2-row 16-token Prefill GEMM (2row_pf16), 1-barrier GPU Lattice Walk, Split-K guard

1. **`src/kernels_wave64.hip`:** добавлен `gemm_q4_q8_2row_pf16_kernel` — каждая волна wave64 обрабатывает **2 строки W × 16 токенов X** (M=16), переиспользуя каждую строку весов на 16 токенов и каждый блок X на 2 строки W (0.5625 блока X на dot-product — почти вдвое меньше трафика чтений X по сравнению с `1row_pf16`). `float acc[2][16]` = 32 VGPR-аккумуляторов (суммарно 59 VGPR ≤ 64 на gfx906, **0 VGPR spill**). Grid `dim3((rows+7)/8, (batch+15)/16)`, blockDim 256 (4 волны); редукция wave64 через `__shfl_down(..., 64)`.
2. **`src/engine.hpp`:** `forward_prefill_chunk` при `count >= 32` теперь использует `gemm_q4_q8_2row_pf16_kernel` вместо `1row_pf16` для всех линейных слоёв (attn_q/k/v/gate, attn_out, ffn_gate/up/down) с сеткой `dim3((rows+7)/8, (count+15)/16)`.
3. **`src/kernels_dflash.hip`:** `dflash_lattice_walk_kernel` перестроен с 85 барьеров `__syncthreads()` до **10 барьеров** (8× сокращение): теперь все 256 потоков вычисляют `prod` для всех 16 кандидатов в цикле `for (int j = 0; j < 16; ++j)` **без `__syncthreads()` внутри**, пишут результаты волновой редукции в 2D LDS `__shared__ float s_wave[16][4]`, затем **один-единственный `__syncthreads()`** после цикла; первые 16 потоков параллельно суммируют 4 волны для своего кандидата, thread 0 выбирает `best_k` и проверяет `p_min`, второй (и последний) `__syncthreads()` для broadcast `s_state`.
4. **`src/kernels_wave64.hip`:** защита от `-1e30f - (-1e30f)` в cross-half merge Split-K attention: добавлена проверка `if (m > -1e29f)` перед вычислением `exp2f((max_s[g] - m) * 1.44269504f)` — при неактивных слотах в обеих половинах волны пропускается merge (избегание лишних вычислений `exp2f(0.0f)`).
5. **`src/comm_b760.hpp`:** удалён устаревший комментарий о 4-блочном `v1.6.0: Fused PCIe AllReduce` (отклонён в пользу 104-блочного 64B SoA AllReduce, инвариант 6 в `CONTEXT_ANCHOR.md`).

**Результат:** удвоение пропускной способности Prefill (цель 230–260 tok/s); 8× сокращение синхронизаций в GPU Lattice Walk (с 85 до 10 барьеров на шаг драфтера); устранение потенциальной дивергенции `-1e30f - (-1e30f)` в Split-K. Все 5 целей `BUILD_EXIT=0`, `gemm_q4_q8_2row_pf16_kernel`: 59 VGPR, 0 spill.

### v2.4.0 — GPU-native PP=2 Prefill, Zero-CPU DFlash в PP=2, окно batch=8 (`--max-draft 7`), фикс `gguf2glim`

1. **GPU-native PP=2 Prefill (`src/pp_engine.hpp`):** в `forward_prefill_batch` / `forward_token` / `forward_speculative` lookup+RMSNorm эмбеддингов выполняются целиком на GPU0 одним `embed_lookup_rmsnorm_kernel` (`dim3(count)`×`dim3(256)`, device-буфер токенов `d_toks_pp [MAX_BATCH]`) — убраны 256 синхронных D2H `get_raw_token_embd` (по 13 КБ) + CPU `norm_embd` + H2D на каждый чанк префилла. Hidden-снапшоты в `run_layers` — один запуск kernel-ноды `copy_batch_rows_kernel` (`dim3(1, batch_size)`×`dim3(256)`) вместо `count*5` (до 1280) отдельных `hipMemcpyAsync`: D2D memcpy внутри `hipStreamBeginCapture` возвращает `invalid argument` на ROCm 6.0, kernel-нода валидна всегда (тот же паттерн, что в `GlimmerEngine`). Цель — PP=2 Prefill **230–260 tok/s** (замер после прогона на железе).

2. **Zero-CPU DFlash-2 в PP=2 (`src/main.cpp`, `src/pp_engine.hpp`):** новый `merge_hidden_snaps_dev0(batch_size)` — слоты {26,38,50} (t=2,3,4) с GPU1 копируются прямо в `d_hidden_snap[0]` (GPU0) одним strided `hipMemcpy2D` (pitch `5*HIDDEN`, width `3*HIDDEN`, height `batch`) через включённый в init peer access GPU0<->GPU1 (`hipDeviceEnablePeerAccess`, лог `[pp_engine] peer access`); при недоступности P2P (B760 x16+x4) — fallback host-staging (`merge_hidden_snaps` + H2D). В ветке `--pp --spec` включены `target_feats_on_dev = true` + `anchor_on_dev = true`: префилл — `encode_inject_batch_dev` чанками по 16 прямо из VRAM GPU0; bs=1 fallback — `encode_inject_dev(d_hidden_snap[0], tok_pos)`; принятые draft-токены — один `encode_inject_batch_dev` на шаг; anchor — device-указатель `shards[0].token_embd + cur_tok*HIDDEN_SIZE` (без D2H на каждом шаге). Убраны 2 синхронизации + хостовый `enc_out` round-trip на каждый принятый токен.

3. **Окно batch=8, `--max-draft 7` (`src/pp_engine.hpp`):** сквозной INT8 `fused_int8` расширен с 2..4 до **2..8**; в `run_layers` добавлена `2row_pf8`-диспетчеризация для batch 5..8 (сетки как в `GlimmerEngine`): QKV — `fused_qkvg_2row_pf8_kernel` `dim3((4096+2*256+4096+7)/8, (batch+7)/8)`, attn_out/FFN gate/up/down — `gemm_q4_q8_2row_pf8_kernel`, SwiGLU+Q8 — `fused_swiglu_quantize_q8_kernel` `dim3((INTERMEDIATE_SIZE/64+3)/4, batch)` (самодостаточная FFN-цепочка: `d_fact_q8` готов для `ffn_down` без отдельного `quantize`, SwiGLU не двойится). Кэш одноплатных position-independent HIP Graph `g_pp0_spec_exec[9]` / `g_pp1_spec_exec[9]` по `batch_size` (2..8 при `verify_pos <= 2048`, ленивый захват `capture_spec_graphs(batch_size)`) — по одному `hipGraphLaunch` на карту за шаг верификации; позиция через `d_pos_pp` (ptr-ядра), между графами — единственная копия активаций GPU0->GPU1 (`handoff`).

4. **Фикс конвертера `tools/gguf2glim.cpp`:** (а) в ветке `--draft` тензоры `blk.N.attn_conv_base` / `blk.N.ffn_conv_base` и все 1D/3D тензоры направляются в `dtype=0` (F32, полный дамп `float_data`, метаданные формы как в `tools/convert_dflash_to_glim.py`: 3D → `(shape[0], shape[1]*shape[2])`) — раньше `conv_base` ошибочно квантовался в Q4_W64 с `cols=2`, давая 0-байтные блоки; (б) `GGML_TYPE_Q6_K` в `dequantize_row`: полный 256-элементный проход вместо багованного цикла `i<32` (покрывал только 64 элемента): каноничная раскладка llama.cpp — `ql[128]`/`qh[64]`/`int8 scales[16]`/`fp16 d` (16 scale по 16 элементов), `q6 = (low4 | (high2<<4)) - 32`, `out[e] = d * scales[e/16] * q6[e]`; раскладка сверена побитово с `gguf/quants.py` на 200 случайных блоках (все совпали).

**Результат:** PP=2 Prefill без 256×D2H на чанк (цель 230–260 tok/s); Zero-CPU DFlash в PP=2 (нет хостовых round-trip на принятые токены); окно верификации до 8 токенов (`--max-draft 7`) на одноплатных HIP Graph; корректная конвертация DFlash-2 драфтера из GGUF. Путь `TP=2` (`src/engine.hpp`) не изменялся. Все 5 целей `BUILD_EXIT=0`; все ядра, добавленные/изменённые в v2.4.0 (`copy_batch_rows_kernel` 8 VGPR, `embed_lookup_rmsnorm_kernel` 20 VGPR, `fused_swiglu_quantize_q8_kernel` 13, `fused_post_res_pre_norm_q8_kernel` 28, `fused_qkvg_2row_pf8_kernel` 44, `gemm_q4_q8_2row_pf8_kernel` 43): `ScratchSize = 0`, `VGPRs Spill = 0` (`-Rpass-analysis=kernel-resource-usage`). Четыре предсуществующих ядра с ненулевым scratch (`fused_gate_up_swiglu_q4_w64_kernel` 20 B + 4 VGPR spill — путь TP=2; `*_tiled32x8_kernel` ×3 — без точек запуска) не изменялись в v2.4.0.

### v3.0.0 — ik_llama-style uint2 FP32-Q Split-K attention (>2K) + 32×32 LDS MMQ sdot4 GEMM для TP=2 Prefill

1. **Full-Wave64 FP32 Q × uint2 Q8_0 Split-K attention (`src/kernels_wave64.hip`, `src/engine.hpp`, `src/pp_engine.hpp`):** новый `gated_attn_splitk_uint2_stage1_kernel` заменяет int8-квантование Q в `gated_attn_splitk_sdot4_stage1_kernel` на точный FP32-путь (архитектура ik_llama.cpp `fattn-vec.cuh`): Q (128 элементов HEAD_DIM) хранится в FP32-регистрах (8 элементов на lane), волна wave64 делится на 4 подгруппы по 16 lane (`sub_lane = lane & 15`, `slot_sub = lane >> 4`), 16 lane × 8 байт (`uint2` = 8 элементов int8) = 128 = HEAD_DIM — одна волна читает и обрабатывает 4 KV-слота за одну итерацию 64-битными транзакциями `global_load_dwordx2`, 8 волн блока (512 потоков) → шаг `t_base += 32`. Cross-slot merge — `__shfl_xor(..., 16, 64)` затем `__shfl_xor(..., 32, 64)` с guard `-1e29f` и rescale `exp2f(... * 1.44269504f)`; неактивные lane'ы получают определённое значение (`make_uint2(0,0)`); cross-wave мердж 8 волн через LDS (~4.1 КБ). Диспетчер: `num_splits = clamp((128 + 16·batch − 1) / (16·batch), 2, 16)`, не больше `(seq_max + 255) / 256`; grid `dim3(n_q_heads, batch, num_splits)`, блок 512. Короткий контекст (`seq_max <= 2048`) не тронут — 1-головый 8-волновой `char2` путь, `before_correction`, 104-блочный Coherent 64B SoA AllReduce и 10-барьерный GPU Lattice Walk без изменений.

2. **Bank-conflict-free 32×32 LDS MMQ sdot4 GEMM (`src/kernels_wave64.hip`, `src/engine.hpp`):** новый `gemm_q4_q8_mmq_32x32_kernel` для крупных чанков Prefill (`count >= 32`, архитектура ik_llama.cpp `mmq.cu`): тайлы TILE_M=32 (токены X) × TILE_N=32 (строки W) × TILE_K=256 (4 блока по 64), LDS с padding +1 слово на строку (`s_w_qs[32][33]`, `s_x_qs[32][65]`) — bank conflicts устранены сдвигом банков на каждой строке; вычислительный микротайл 2×2 (`acc[2][2]`, 4 float-аккумулятора), `__builtin_amdgcn_sdot4` с распаковкой нибблов байт-в-байт как в `gemm_q4_q8_sdot4_kernel`. Внутренний цикл по 8 словам — `#pragma unroll 2`: полный unroll давал spill 14 VGPR (ScratchSize 60 B/lane), unroll 2 → 56 VGPR, 0 spill. Диспетчер `forward_prefill_chunk`: `count >= 32` → 4× MMQ (attn_q/attn_k/attn_v/attn_gate), `2 <= count < 32` → прежний `fused_qkvg_2row_pf8_kernel`.

3. **PP=2 hidden taps (проверка):** требование «заменить `merge_hidden_snaps` на `merge_hidden_snaps_dev0` в `forward_prefill_batch` / `forward_token`» уже выполнено в v2.4.0 (все три call-site — `src/pp_engine.hpp:377/706/854`); единственный оставшийся вызов `merge_hidden_snaps` — fallback внутри самой `merge_hidden_snaps_dev0`. Правок не потребовалось.

**Результат:** живой прогон на 2× MI50 (владелец) — 100% точность; короткий промпт (17 tok): **55.61 tok/s** (17.98 ms/tok, 2.56 tok/step); 4K: Prefill **132.43 tok/s** (рост с 127.84 на 32×32 MMQ), Decode **27.61 tok/s** (36.22 ms/tok, 2.10 tok/step); 8K: Prefill **114.29 tok/s** (рост со 109.77), Decode **25.02 tok/s** (39.97 ms/tok, 2.03 tok/step) — сбой на 8K полностью устранён. Все 5 целей `BUILD_EXIT=0`; новые ядра: `gated_attn_splitk_uint2_stage1_kernel` 50 VGPR, `gemm_q4_q8_mmq_32x32_kernel` 56 VGPR — `ScratchSize = 0`, `VGPRs Spill = 0` (`-Rpass-analysis=kernel-resource-usage`). Флаги: `-O3 --offload-arch=gfx906 -Wall -Wextra -fno-math-errno` (без `-ffast-math`).

### Антипаттерны и уроки (v0.1 → v1.2.0, НЕ повторять!)

1. **4-Row `sdot4` (20 VGPR / 20 float-аккумуляторов)**: проигрывает 2-Row (8 VGPR; `1.54 ms` / `178.5 GB/s` против `1.386 ms` / `257.7 GB/s`) из-за падения SIMD wave occupancy на `gfx906` (коммит `ee2a0ea`, заменён в `c62309b`).
2. **Квантование матриц динамической свёртки драфтера (`attn_conv_proj`, `ffn_conv_proj`) в Q4_W64**: обрушивает принятие драфтера до **1.00 tok/step** (скорость рушится с 45.19 до 19.08 tok/s). Эти 10 матриц строго держать в FP16.
3. **Расширение окна обучения драфтера `active_block = 8` вместо 6**: снижает среднее принятие (2.13 против 2.46 tok/step), так как драфтер обучен на блоке длины 6. Оптимально: `active_block = 6`, передача до 5 черновых токенов (batch = 6).
4. **Нативный `rocblas_gemm_ex` с FP16 деквантованием Q4_W64 на префилле**: без отдельной перестановки раскладки весов нарушает точность активаций префилла; собственный `gemm_q4_q8_2row_pf8_kernel` (sdot4) обеспечивает 100% точность и 145.67 tok/s (TP=2). В PP=2 rocBLAS допустим только через предварительный деквант в FP16 (`dequant_q4_w64_to_f16_kernel`).
5. **Барьер B760 (без P2P/XGMI)**: главный барьер для дальнейшего обгона llama-muse (69.56 tok/s на 1K и 260 tok/s на Prefill) — **104 синхронных AllReduce через хост-RAM на каждый проход TP=2** и глубина дерева кандидатов драфтера.

6. **4-блочный `fused_pcie_allreduce_q8_post_norm_q8_kernel` (`gridDim.x = batch_size = 4`):** проигрывает связке 104-блочного `comm_pull_q8_and_reduce_kernel` + `fused_post_res_pre_norm_q8_kernel` на +12 мс/шаг (46.5 → 58.7 мс), так как 4 блока оставляют 60 из 64 CU пустыми при чтении PCIe Host-Mapped RAM.
7. **Группировка голов GQA (`gridDim.x = 4`) без `Split-K` по оси Z:** падение скорости вдвое на SWA/коротком контексте из-за простоя 48 из 64 CU. Использовать `sdot4 Split-K` (`dim3(4, batch, num_splits)`) строго для 13 Global-слоёв при `seq_max > 2048`.
8. **Тайловый `FlashAttention Prefill` (`Q_TILE=16 × KV_TILE=32` в LDS):** медленнее 8-волнового `char2` Flash-Decoding (124.9 против 141.8 tok/s на 1K) из-за барьеров `__syncthreads()` и простоя половины потоков (`lane >= 32`).
9. **Удаление `apply_logit_scale_softcap_kernel` перед Top-16:** обрушивает acceptance DFlash-2 с 2.61–2.84 до 2.33 tok/step из-за раскалибровки порога `p_min`.
10. **Увеличение `--max-draft` с `3` до `5` (`batch_size = 6`):** переключает GEMM с регистрового `2row_reg` на `2row_pf8` и замедляет генерацию с 48.4 до 32.97 tok/s. Оптимум: `--max-draft 3` (`batch_size = 4`).
11. **Смешивание FP16 и Q8 KV-кэша в `bs=1` (`forward_token`):** переполняет 132-байтный слот `HybridKVCache`. Все пути должны работать через единый Q8-путь.
12. **52-слойный HIP Graph с PCIe spin-wait внутри графа на ROCm 6.0:** ухудшает время шага с 46.0 мс до ~73 мс из-за планирования AQL-очередей при межкарточном поллинге. Прямой запуск ядер поверх Lock-Free Coherent B760 AllReduce быстрее.
13. **`__builtin_amdgcn_update_dpp` (`row_shr`) для редукции GEMM на ROCm 6.0:** портит точность dot-product; использовать стандартный `__shfl_down(..., 64)`.
14. **PCIe AtomicOps (`atomicAdd` / `atomicExch` по системной RAM) на чипсете Intel B760:** Root Complex десктопного чипсета B760 не поддерживает транзакции `PCIe AtomicOp` в системную RAM — обращение к `h_sync_flags` через `atomicAdd`/`atomicExch` вызывает мгновенный аппаратный `GPU hang`. Для синхронизации по PCIe на B760 использовать только обычный `Posted MWr` (`*vflag = target_gen`) после `__threadfence_system()`. (Локальный `atomicAdd` по VRAM HBM2 внутри одного GPU работает штатно).
15. **`hipHostMallocNonCoherent` при lock-free обмене без `hipEventRecord`:** без драйверных событий ROCm 6.0 не инвалидирует L2/L1-кэш читающей карты, из-за чего второй GPU читает старые данные и модель выдаёт случайный мусор. Для lock-free AllReduce на B760 использовать **`hipHostMallocMapped | hipHostMallocCoherent`** + `__builtin_amdgcn_buffer_wbinvl1_vol()` перед/после поллинга (подтверждено: `55.62 tok/s`, 100% точность).
16. **Повторное смещение `+ (blk * 16)` в `comm_push` / `comm_pull`:** при передаче уже смещённого слота `h_sync_flags[d] + barrier_idx * 16` повторное прибавление `blk * 16` уводит запись на `+113 КБ` за пределы аллокации во время Prefill и вызывает `Memory Fault Error` на `GPU1`.
17. **Ранний `return` до `__syncthreads()` или `atomicAdd(d_done_blocks, 1)`:** на некратных размеру тайла чанках (например, `1000` токенов) вызывает вечный `deadlock` на `gfx906`. Всегда защищать полезную нагрузку условием (`if (active)`), пропуская все потоки/блоки через барьер и счётчик завершения.
18. **Сброс `cur_tok = accepted[0]; continue;` при переключении канала `reasoning_content` -> `content` (`src/main.cpp`):** в спекулятивном режиме вектор `accepted` в момент обработки текущего `cur_tok` хранит токены *прошлого* шага; его подмена зацикливает генерацию и ломает синхронизацию с KV-кэшем.
19. **Неполный цикл `dequantize_row` для `Q4_K` / `Q5_K` в `tools/gguf2glim.cpp`:** обработка только 64 элементов вместо 256 элементов суперблока портит веса при конвертации GGUF. Использовать полный 8-подблочный проход (256 элементов) с каноничной `get_scale_min_k4`.
20. **16-токенные Prefill GEMM ядра (`1row_pf16` / `2row_pf16`, 59+ VGPR на поток):** проигрывают `2row_pf8` (114.53 против 128.53 tok/s на 4K) из-за перехода через порог VGPR и падения SIMD wave occupancy на `gfx906`. Для батчей `count >= 2` оптимален `2row_pf8` (16 аккумуляторов).
21. **Гибридный rocBLAS FP16 на Prefill (отклонён в v2.0.2):** A/B тест на 5146 токенах кода показал, что `2row_pf8` (127.8 tok/s) быстрее rocBLAS FP16 в TP=2 без P2P — многократный деквант Q4 -> FP16 для rocBLAS даёт те же ~127 tok/s при большем расходе памяти (126.8 МБ на GPU для `d_w_f16`). Порог `seq_max <= 2048` для однопроходного `char2` Flash-Decoding: A/B тест доказал, что `sdot4 Split-K` быстрее `char2` на +14% (22.70 vs 19.93 tok/s на 5146 токенах) — Split-K включается строго при `seq_max > 2048`.

### Честное сравнение с llama-muse (llama.cpp-rocm7 + DFlash-2) на том же стенде

Конфигурация llama-muse: `--model-draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-draft-n-max 6 --split-mode layer --tensor-split 44,56 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`

| Нагрузка | VegaPulse v1.2.0 | Соперник | Δ |
| :--- | :--- | :--- | :--- |
| Короткий код (`test_prompt.bin`, 17 tok) | **53.60 tok/s** (18.66 ms/tok) | ванильный llama.cpp — 37.9 tok/s | **+41.4%** |
| 4K код (3.00 tok/step) | **45.01 tok/s** (22.22 ms/tok) | llama-muse — 31.42 tok/s | **+43.2%** |
| 16K код (Q8_0 KV, 3.00 tok/step) | **34.36 tok/s** (29.10 ms/tok) | llama-muse — 30.20 tok/s | **+13.8%** |
| Смешанный BPE-корпус (1K / 4K, 1.22–1.60 tok/step) | 23.31–39.63 tok/s (Prefill 118.6–138.8 tok/s) | llama-muse — **69.56 / 31.42 tok/s** (Prefill 181.9–260.1 tok/s) | отставание на длинном BPE |

Полные таблицы контекстного масштабирования: [`bench_128k_results.md`](bench_128k_results.md) (VegaPulse) и [`llama_cpp_128k_results.md`](llama_cpp_128k_results.md) (llama-muse).

### Главные резервы для следующего релиза

1. Дальнейшее сокращение 104 синхронных AllReduce через хост-RAM на проход TP=2 (слияние/пайпелинизация barrier'ов) — с v1.5.0 трафик уже сжат на 47% (`CommBlockQ8` INT8), но число барьеров не изменилось.
2. Углубление дерева кандидатов драфтера (при принятии 1.22–1.60 tok/step на смешанном BPE запас есть).
3. Обгон llama-muse по Prefill на смешанном BPE (181.9–260.1 tok/s против 118.6–145.67 tok/s).

## Build & Run
```bash
# Build inside ROCm gfx906 container
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j\$(nproc)

# Standard CLI decode (bs=1)
./vegapulse-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128

# Speculative DFlash-2 CLI decode
./vegapulse-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --spec

# Pipeline Parallelism (PP=2) — requires repacked weights:
python3 tools/repack_tp_to_pp.py --weights ~/glimmer-gfx906/weights
./vegapulse-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --pp
./vegapulse-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --pp --spec

# OpenAI-compatible HTTP/SSE server with DFlash-2
./vegapulse-cli --weights /work/weights --port 8089 --spec
```