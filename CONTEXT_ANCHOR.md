# CONTEXT_ANCHOR — glimmer-gfx906 (Checkpoint: Working Speculative DFlash-2 Engine)

## Статус проекта (24.12.2026)
- **Архитектура:** C++20 + HIP (`gfx906`, `2x AMD Radeon Instinct MI50 32GB`, Tensor Parallel `TP=2`, PCIe B760 Zero-Copy AllReduce + P2P auto-detect).
- **Модель:** `Muse-Glimmer-1.5-30B` (52 слоя: 45 SWA-2048 + 7 Global-32768, `hidden=6656`, `Q4_W64` interleaved wave64, 15.65 ГБ на 2 карты).
- **Спекулятивный драфтер:** `DFlash-2` (5 слоёв, `Q4_W64` + `FP16` dynamic grouped short-conv `k=2, groups=16` + `Selector Lattice Walk 16x16`, 1.71 ГБ на GPU0).
- **Базовая скорость (`bs=1`):** **24.48 tok/s** (`40.85 ms/tok`, `cosine=1.000000` на 0-м слое).
- **Спекулятивный режим (`--spec`, `max_draft=3`, единый прогон `[cur_tok, draft_0..2]` + `KV rollback`):** **25.05 tok/s** (`39.92 ms/tok`, `avg 2.42 tok/step`, 100% идентичный выход).

## Решённые инженерные задачи в этой сессии
1. Устранена деградация cosine (`0.79 -> 1.000000`) за счёт исправления схемы интерливинга весов `Q4_W64` и перекодирования референсов.
2. Реализован `0-LDS 4-way batch GEMM` (`gemm_q4_w64_kernel`) без VGPR-спиллинга (`45.92 мс` на 5 слоёв драфтера).
3. Исправлена GGUF-раскладка осей (`base[side][tap][c]`, `dyn[t][side][tap][group]`), выделен изолированный 5-слойный `DFlashKVCache`, добавлено батчевое смещение в `rmsnorm_f16_kernel` и упаковка `Q6_K -> Q4_W64` для `ffn_down` / `attn_v`.
4. Объединён проход `cur_tok + draft` в один единый батчевый вызов `forward_speculative` (`TP=2` батчевый `AllReduce` + точный `kv.rollback()` обеих карт и инъекция принятых токенов в драфтер).

## Следующие шаги (Оптимизация 25 -> 80-100+ tok/s)
1. **Fused GEMM (`QKVGate` + `GateUp`)** в `kernels_wave64.hip`: сокращение числа запусков Q4-ядер с 8 до 4 на слой (`416 -> 156` на проход) и исключение повторного чтения `d_h_batch`.
2. **Zero-copy DFlash pipeline:** убрать 6 промежуточных копирований `Host <-> Device` внутри `DFlashDrafter::draft_block` и расширить `8-way` GEMM для `max_draft = 7` (`avg 4.2-4.8 tok/step`).
3. **SSE Streaming (`text/event-stream`)** в `src/server.hpp` для `POST /v1/chat/completions`.
