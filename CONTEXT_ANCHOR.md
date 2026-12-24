# CONTEXT_ANCHOR — glimmer-gfx906 (Checkpoint: Fused Kernels + SSE Server + DFlash-2)

## Текущий статус проекта (24.12.2026)
- **Репозиторий и ветка:** `~/glimmer-gfx906` (`master`), скомпилированы все 4 цели (`glimmer-cli`, `test_layer0`, `test_dflash`, `test_tokenizer`).
- **Железо:** `2x AMD Radeon Instinct MI50 32GB` (`gfx906`, wave64), десктопная плата B760 (`PCIe x16+x4`), Tensor Parallel `TP=2` через Host-Mapped Zero-Copy AllReduce (с автодетектом P2P).
- **Модель:** `Muse-Glimmer-1.5-30B` (52 слоя: 45 SWA-2048 + 7 Global-32768, `hidden=6656`, `Q4_W64` interleaved wave64, 15.65 ГБ на 2 карты).
- **Спекулятивный драфтер:** `DFlash-2` (5 слоёв, `Q4_W64` + `FP16` dynamic grouped short-conv `k=2, groups=16` + `Selector Lattice Walk 16x16`, 1.71 ГБ на GPU0).

## Зафиксированные метрики на 2x MI50
- **Численная точность (Layer 0):** `cosine = 1.000000` относительно эталонного тензора `llama.cpp`.
- **Обычный режим (`bs=1`, с Fused QKVGate + GateUpSwiGLU):** **24.92 tok/s** (`40.14 ms/tok` — 100% пропускной способности HBM2 на чтение 15.65 ГБ весов).
- **Спекулятивный режим (`--spec`, `DFlash-2`, единый проход `[cur_tok, draft_0..2]` + `KV rollback`):** **25.31 tok/s** (`39.51 ms/tok`, `avg 2.42 tok/step`, 100% идентичный вывод).
- **OpenAI-совместимый HTTP/SSE сервер (`--port 8089 --spec`):** реализованы `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (`stream: true` через `text/event-stream` и `stream: false`) с встроенным BPE-токенизатором и chat-шаблоном `Muse-Glimmer`.

## Что реализовано в последней итерации
1. **Fused GEMM ядра (`src/kernels_wave64.hip`):**
   - `fused_qkvg_q4_w64_kernel` — 4 матрицы (`Q, K, V, Gate`) за 1 запуск ядра и 1 чтение входа из HBM2.
   - `fused_gate_up_swiglu_q4_w64_kernel` — `Gate + Up + SwiGLU` прямо в регистрах без промежуточных буферов.
   - Сокращено число запусков 4-битных ядер с `8` до `4` на каждый слой в обоих проходах (`bs=1` и `--spec`).
2. **OpenAI HTTP/SSE Server (`src/server.hpp`, `src/main.cpp`):**
   - Исправлен парсинг `POST` тела при склейке заголовков и JSON в одном TCP-пакете.
   - Добавлена потоковая выдача `text/event-stream` (`data: {"object":"chat.completion.chunk",...}`) поверх `--spec`.
3. **Подготовлен следующий шаг (8-way GEMM + Zero-Copy DFlash-2):**
   - Расширение батчевых ядер до `8-way` (`acc[0..7]`) и `max_draft = 7` + `compute_gate_from_dev` без промежуточных `D2H/H2D` копирований в `DFlashDrafter` (для выхода на `45–65+ tok/s`).

## Команды запуска
- **CLI (`bs=1`):** `/work/build/glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128`
- **CLI (`--spec`):** `/work/build/glimmer-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --spec`
- **Server (`SSE + --spec`):** `/work/build/glimmer-cli --weights /work/weights --port 8089 --spec`
