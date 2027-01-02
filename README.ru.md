[English](README.md) | **Русский**

![VEGAPULSE](docs/assets/banner.svg)

[![Release v1.45](https://img.shields.io/badge/Release-v1.45-1f6feb)](https://github.com/stopcrim007-dot/VegaPulse/releases/tag/v1.45) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE) [![Stack: C++20 / HIP](https://img.shields.io/badge/Stack-C%2B%2B20_%2F_HIP-00599C)](https://rocm.docs.amd.com) [![GPU: 2x gfx906](https://img.shields.io/badge/GPU-2x_gfx906-760902)](https://www.amd.com) [![Decode: 56.58 tok/s](https://img.shields.io/badge/Decode-56.58_tok%2Fs-brightgreen)](#-воспроизводимые-бенчмарки) [![Telegram: @aurora_devbot](https://img.shields.io/badge/Telegram-@aurora__devbot-2CA5E0)](https://t.me/aurora_devbot)
# VegaPulse

> Кастомный C++20 / HIP движок инференса, написанный с нуля для **AMD Vega 20 (`gfx906` — Radeon Pro VII / Instinct MI50)** с нативным **Tensor Parallelism (`TP=2`)**, **Pipeline Parallelism (`PP=2`)** и спекулятивным декодированием **DFlash-2** на обычных материнских платах PCIe x4/x8 (без XGMI/NVLink).
>
> **Целевая модель: Muse Glimmer** — 52-слойный плотный каузальный трансформер с гибридным вниманием **Global + Sliding Window Attention** (повторяющийся паттерн `[Local, Local, Local, Global]`, окно 2048 токенов) и словарём на **202 048 токенов**, ускоренный спекулятивным декодером **DFlash-2**.

Проект создан в парадигме **AI-assisted systems engineering**: жёсткие архитектурные инварианты, низкоуровневое профилирование пропускной способности HBM2, регистровые `wave64` ядра без `LDS` и воспроизводимые замеры на реальном железе.

---

### 🛠 v1.45 — Gemma 4 31B: шаблон gated_attn_batch_f16<NSUB> для полного 256/512 head_dim и вычистка changelog

* **Fix:** Шаблонизированы `gated_attn_batch_f16_kernel` и `gated_attn_batch_f16_ptr_kernel` для поддержки `head_dim = 256 / 512` (NSUB=2/4). Скалярные аккумуляторы `a0/a1` заменены на `float[NSUB]`, LDS `s_out[8][64]` → `s_out[8][NSUB*64]` для предотвращения неинициализированных активаций при `seq_max <= 2048`. Исправлены хост-диспетчеры и вызовы в `engine.hpp` и `pp_engine.hpp`.
* **Docs:** Вычистка changelog для хронологического порядка и исправление версионирования.
* **Build:** 5 целей `BUILD_EXIT=0`. Muse-Glimmer битового-идентичен v1.40.

---
### 🤖 Бенчмарк реального агентского цикла IDE (Cline / Roo Code, лоб в лоб vs `llama-muse`)

Прямое сравнение на одном стенде (2× AMD Instinct MI50 / Radeon Pro VII, B760 без P2P) на реальном двухшаговом агентском цикле (OpenAI SSE streaming, ~`2 519` токенов C++20/HIP кода) + масштабирование рабочего окна агента `4K–16K`:

| Метрика (реальный агентский цикл) | VegaPulse v0.85 | `llama-muse` (`llama.cpp-rocm7` + DFlash-2) | Дельта |
| :--- | :---: | :---: | :--- |
| **Warm Prefix Cache TTFT (Шаг 2 агента, `2 519 tok`)** | **`351.7 ms`** (`98.3%` hit, `154/158` страниц × 16 токенов) | `505.3 ms` | **+30.4% быстрее отклик** (−30.4% задержки); **33.1×** относительно холодного старта `11 629.5 ms` |
| **Cold Prefill TTFT (Шаг 1 агента, `2 477 tok`)** | `11 629.5 ms` | `9 164.4 ms` | — |
| **Decode @ 4K (рабочее окно агента)** | **`46.62 tok/s`** (`21.45 ms/tok`, `2.72 tok/step`) | `31.42 tok/s` | **+48.4% быстрее** |
| **Decode @ 8K (рабочее окно агента)** | **`40.57 tok/s`** (`24.65 ms/tok`, `2.51 tok/step`) | `31.50 tok/s` | **+28.8% быстрее** |
| **Decode @ 16K (рабочее окно агента)** | **`33.71 tok/s`** (`29.66 ms/tok`, `2.21 tok/step`) | `30.20 tok/s` | **+11.6% быстрее** |

* **Стек и бинарник:** единый автономный C++20/HIP бинарник **`748 КБ`** — без Python / PyTorch / llama.cpp — с нативным разделением `reasoning_content` / `content` по SSE для IDE-агентов (Cline, Roo Code, Continue, OpenCode).
* **Агентский workflow:** блочный `PagedKVCache` (`Scales-in-Page` `2112 B`) превращает каждый следующий шаг диалога в тёплый отклик **~0.35 с** (`98.3%` попадание блочного prefix cache, `154/158` страниц), а рабочее окно `4K–16K` работает на **`33.71–46.62 tok/s`** — быстрее `llama-muse` на любой длине контекста.

---

### 🛠 v1.40 — Gemma 4 31B: защита rope_freqs и --debug-nan диагностика NaN/Inf

* **Контекст:** после фикса конвертера v1.35 все 843 тензора Gemma 4 31B сконвертировались чисто, но живой прогон по-прежнему выдавал токен 0 (`<pad>`) — NaN/Inf на одном из этапов прямого (bs=1) прохода. Релиз добавляет защиту и CPU-локатор NaN/Inf.
* **Защита rope_freqs (`src/kernels_wave64.hip`):** в `qk_norm_rope_kv_batch_kernel` / `_ptr_kernel` (4 места: float и double ветки RoPE) деление `inv_freq /= rope_freqs[pair_idx]` обёрнуто в `isfinite(rf) && rf > 0.0f` — нулевой/Inf/NaN элемент глобального `rope_freqs.weight` (dims=(256,)) даёт частоту 0.0f (без поворота) вместо NaN. Muse-Glimmer передаёт `nullptr` → guard неактивен (битово идентично v1.35).
* **Флаг `--debug-nan` (`src/main.cpp`, `src/engine.hpp`):** при флаге `forward_token` копирует первые 16 элементов на CPU после `embed_lookup`, после слоя 0 (SWA 256), после слоя 5 (Global 512) и перед LM Head, печатая `[debug] stage=... min=... max=... nan_cnt=...` (64 Б D2H на точку, только при включении).
* **Аудит — правок кода не потребовалось:** `dequant_q4_w64_to_f16_kernel` читает 36-байтный `BlockQ4W64` (VRAM-раскладка, в которую `load_shard` распаковывает 34-байтный `BlockQ4W64Disk`) — форматы согласованы; `gated_attn_batch_f16_kernel` шаблонизирован по `head_dim` (128/256/512) и `page_head_stride` (2112/4160/8256) — жёсткого HEAD_DIM=128 / stride 2112 нет.
* **Сборка:** 5 целей `BUILD_EXIT=0` (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`); `qk_norm_rope_kv_batch`/`_ptr` (NSUB=1/2/4) — VGPR 45/54/59, ScratchSize=0, Spill=0, новых spill нет. Muse-Glimmer битово идентичен v1.35. **Требует GPU-верификации:** живой прогон Gemma 4 31B с `--debug-nan` (владелец).

---

### 🛠 v1.35 — gguf2glim: поддержка GGML_TYPE_Q4_K (12) и Q5_K (13) в 2D-ветке транспонирования

* **Первопричина прогона Gemma 4 с `<pad><pad>`:** лог конвертера показал `[gguf2glim] WARNING: unsupported GGML type 12, filling with zeros` — локальный enum `GGMLTypeIDs` в `tools/gguf2glim.cpp` содержал неверные id квантованных типов (Q5_0=8, Q5_1=9, Q8_0=11, Q4_K=14, Q5_K=15, Q6_K=16, BF16=29 вместо спецификационных 6/7/8/12/13/14/30 из `ggml.h`). Реальные Q4_K-матрицы (type 12: `attn_q/attn_k/attn_output/ffn_gate/ffn_up` Gemma 4 31B UD-Q4_K_XL) не совпадали с `case GGML_TYPE_Q4_K` и падали в `default` → веса заполнялись нулями → нулевые логиты → токен 0. Type 11 (настоящий Q3_K) ошибочно матчил `case Q8_0`.
* **Фикс:** значения enum приведены в соответствие со спецификацией GGML (сверено с `ggml.h` llama.cpp); существующие деквантователи Q4_K/Q5_K/Q6_K (v1.6.0/v2.4.0, раскладка сверена с llama.cpp) теперь реально вызываются через единую функцию `dequantize_row`, которую используют основной путь, draft-путь и транспонирование/разбиение 2D-весов. Код движка (`src/`) не изменён — Muse-Glimmer битово идентичен v1.30.
* **Сборка:** 5 целей `BUILD_EXIT=0` (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`). **Требует GPU-верификации:** пересчёт `.glim` для Gemma 4 31B исправленным конвертером + живой прогон (владелец).

---

### 🛠 v1.30 — Gemma 4 31B: layer_output_scale, V-Norm без веса и глобальные rope_freqs.weight

* **layer_output_scale (`blk.L.layer_output_scale.weight`):** Gemma 4 умножает post-FFN выход каждого слоя на послойный F32-скаляр перед сложением с residual (`residual + branch_out · layer_output_scale · inv_rms · post_w`). Без него активации переполняют FP16 → Inf/NaN за 60 слоёв (живой прогон выдавал токен 0 `<pad>`). Ядра `fused_post_res_pre_norm_f16/q8_kernel` получают параметр `branch_scale` (ветка post_ffw_norm/residual; ветка внимания передаёт `1.0f`); `LayerDevicePtrs::layer_output_scale` маршрутизируется в `load_shard` (по умолчанию `1.0f` — Muse-Glimmer/Qwen битово идентичны). 1D-тензор уже сохраняется как F32 конвертером `gguf2glim` (путь n_dims==1).
* **V-Norm без веса (`ARCH_V_NORM = 1 << 9`):** Gemma 4 применяет чистый `RMSNorm(V)` (без обучаемого веса) к V перед квантованием в `v_cache`. Ядра `qk_norm_rope_kv_batch_kernel`/`_ptr_kernel` получают флаг `apply_v_norm`; нормирование свёрнуто в сохранённый послойный scale `svv` (квантование на голову инвариантно к масштабу, поэтому деквантованный V равен нормированному V). Muse-Glimmer передаёт `apply_v_norm=false` → `v_rms = 1.0f` (битово идентично).
* **Глобальные rope_freqs.weight:** Gemma 4 содержит глобальный F32-тензор `rope_freqs.weight` (dims=(256,)) — делители частот RoPE для Global-слоёв (head_dim=512). Загружается в `ShardWeights::rope_freqs` и передаётся в RoPE-ядра; для Global-слоёв `inv_freq /= rope_freqs[pair_idx]` (SWA-слои и Muse передают `nullptr` → стандартный `rope_theta`).
* **Muse-Glimmer сохранён:** битово идентичен v1.25 (`branch_scale=1.0f`, `v_rms=1.0f`, `rope_freqs=nullptr`); новых ядер, новых spill нет. **Сборка:** все 5 целей **BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`).

---

### 🛠 v1.25 — Фикс живого прогона Gemma 4 31B: распаковка квантованного token_embd в FP16, tied output_head и транспонирование в конвертере

* **Диагностика живого прогона (2× MI50, владелец):** словарь (262 144 токена) и все 60 слоёв загрузились (843 тензора в `.glim` = 833 GGUF + 10 дублированных `attn_v`), но прогон упал на peer-копии `token_embd` в `init()` (`invalid argument`): `gguf2glim` всегда пишет `token_embd.weight` как Q4_W64 (в GGUF Gemma 4 — Q3_K), а движок безусловно кастовал указатель в `__half*`.
* **Распаковка в FP16 при загрузке (`src/engine.hpp`, `load_shard`):** новое поле `ShardWeights::token_embd_q4`; `token_embd.weight` маршрутизируется по dtype (Q4_W64 → `token_embd_q4`, F16 → `token_embd` — Muse `.glim` v1 не изменён); после цикла чтения существующее ядро `dequant_q4_w64_to_f16_kernel` (VGPR 8, ScratchSize 0, 0 spill) распаковывает эмбеддинг в FP16 `[vocab_per_shard, hidden]` прямо на GPU (Gemma 4: 11 010 048 блоков = 1.31 ГБ на шард).
* **Tied embeddings — fallback:** проверено по GGUF — `output.weight` в Gemma 4 31B ОТСУТСТВУЕТ (833 тензора); `output_head = token_embd_q4` (Q4-раскладка `[vocab_per_shard, hidden]` — ровно то, что ожидают GEMM LM-head, нулевой расход VRAM).
* **Фикс первопричины в конвертере (`tools/gguf2glim.cpp`):** GGUF хранит 2D-матрицы как `[in, out]`, а GEMM-ядра движка индексируют W как `[rows=out, cols=in]` row-major — конвертер не транспонировал ничего (референсный Python-конвертер `convert_gguf_to_glim.py`, проверенный на железе Muse-Glimmer, транспонирует). Добавлено транспонирование перед разбиением: col_suf (attn_q/gate/k/v, ffn_gate/up) `(hidden, X) → (X, hidden)` + split по строкам (выходам); row_suf (attn_output, ffn_down) `(X, hidden) → (hidden, X)` + split по столбцам; `token_embd.weight` `(hidden, vocab) → (vocab, hidden)` + split по vocab (ранее резался по оси hidden: 2688×262144 вместо 131072×5376). `output.weight` (untied, напр. Qwen3) — без изменений (default row-split).
* **Muse-Glimmer сохранён:** битово идентичен v1.20 (`.glim` v1 — F16-эмбеддинги, путь не изменён); новых ядр и новых spill нет. **Сборка:** все 5 целей **BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`). **Важно:** `.glim`, сконвертированные старым конвертером, невалидны (транспонированные веса, неверный split token_embd) — требуется повторная конвертация gguf2glim v1.25.

---

### 🧩 v1.20 — End-to-end Gemma 4 31B: послойный QKV-GEMM 256/512, Unified KV и Proportional RoPE

* **Послойные размеры проекций Q/K/V/attn_out (`src/engine.hpp`):** временные буферы активаций (`d_q`, `d_k`, `d_v`, `d_attn_out` + batch-варианты) выделяются по **максимуму по всем слоям** (`max_q_dim = max_i(n_heads/2 · eff_head_dim(i))`, `max_kv_dim = max_i(eff_n_kv_heads(i)/2 · eff_head_dim(i))`); каждый слой в `forward_token` / `forward_prefill_chunk` / `forward_speculative` вычисляет локальные `lq`/`lkv`/`rd` и передаёт их во все GEMM — Gemma 4 31B: SWA-слои (50×) `head_dim=256`, 8 KV-голов на шард → `lq=4096`, `lkv=2048`; Global-слои (10×) `head_dim=512`, 2 KV-головы на шард → `lq=8192`, `lkv=1024`.
* **Unified KV на Global-слоях (`tools/gguf2glim.cpp` + `src/engine.hpp`):** в GGUF Gemma 4 Global-слои (5, 11, …, 59) **не содержат `blk.<i>.attn_v.weight`** (общий тензор `attn_k.weight` обслуживает K и V) — конвертер дублирует `attn_k` как `attn_v` под новым флагом `ARCH_UNIFIED_GLOBAL_KV`; движок дополнительно алиасит `L.attn_v = L.attn_k` в `load_shard` при отсутствии тензора (safety-net, без лишнего расхода VRAM).
* **Proportional RoPE (`src/model_spec.hpp`, `src/kernels_wave64.hip`):** `ModelConfig` получает `rotary_dim`/`rotary_dim_swa` + `eff_rotary_dim(i)` (гранулярность 128, 0 = полное вращение); ядра `qk_norm_rope_kv_batch_kernel`/`_ptr_kernel` принимают `rotary_dim` и вращают только суб-блоки с `sub·128 < rotary_dim` — остальные координаты сохраняют значения после QK-Norm без поворота. Gemma 4 31B: SWA вращает все 256 координат; Global использует `partial_rotary_factor=0.25` → первые 128 из 512. Конвертер читает `<arch>.attention.partial_rotary_factor` из GGUF.
* **Muse-Glimmer сохранён (NSUB=1):** битово идентичен v1.15 — `rotary_dim = head_dim` делает условие `sub < rotary_dim` всегда истинным, путь вычислений не изменился; **ScratchSize = 0, VGPR 41–58 ≤ 64, Spill = 0** (`qk_norm_rope_kv_batch` 41/52/58 и `_ptr` 41/52/58 для NSUB=1/2/4).
* **Сборка:** все 5 целей (`vegapulse-cli`, `test_layer0`, `test_dflash`, `test_tokenizer`, `gguf2glim`) **BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); новых spill нет. **Ограничение:** end-to-end прогон Gemma 4 31B на 2× MI50 — за владельцем (GPU-верификация).

---

### 🧩 v1.15 — Суб-блочное внимание head_dim 128/256/512 (Gemma 4 31B) + Unified KV с переменным stride страницы

* **Суб-блочное внимание (`src/kernels_wave64.hip`):** `qk_norm_rope_kv_batch_kernel`, `gated_attn_splitk_uint2_stage1_kernel`, `qk_norm_rope_kv_batch_ptr_kernel` параметризованы `head_dim`/`page_head_stride` и шаблонизированы по `NSUB = head_dim/128` (1/2/4) — компилятор аллоцирует регистровые массивы (`r_save`, `q_reg`, `acc`) ровно под `NSUB`; хост-диспетчеры `glimmer_launch_*` выбирают инстанциацию по `head_dim`.
* **Muse-Glimmer сохранён (head_dim=128, NSUB=1):** битово идентичен v0.95/v1.10 при **ScratchSize=0** (VGPR 45–52 ≤ 64) — путь одного подблока это точная вычислительная последовательность v1.10.
* **Unified KV переменный stride (`src/kv_cache.hpp`):** `PagedKVCache::init` выделяет пулы послойно из `eff_head_dim`/`eff_n_kv_heads`; stride страницы = `16*head_dim + 16*sizeof(__half2)` (2112 / 4160 / 8256 для 128 / 256 / 512).
* **Послойная диспетчеризация (`src/engine.hpp`):** `launch_gated_attn_splitk` и все лончи внимания/RoPE берут `n_kv`/`head_dim` послойно из `cfg.eff_*`; stub `head_dim != 128` снят (разрешены 128/256/512, кратные 128).
* **Сборка:** 5 целей BUILD_EXIT=0, новых spill нет. **Ограничение:** полный end-to-end Gemma 4 (QKV-GEMM с переменным `kv_dim` по слоям) требует живого железа — отложен до GPU-верификации.

### 🛠 v1.10 — Полная cfg-диспетчеризация forward-pass + фикс spill

* **Полная cfg-диспетчеризация (`src/engine.hpp`):** `forward_token` / `forward_prefill_chunk` / `forward_speculative` / `init` / `load_shard` / `PagedKVCache::init` берут все размеры из `ModelConfig` (hidden/q_dim/kv_dim/gate_dim/ffn_dim/n_q/n_kv/eps/act_mode/logit_scale/softcap/vocab) вместо жёстких констант Muse — один движок запускает Muse-Glimmer-30B / Qwen3-32B / Qwen2.5-32B / Gemma3-27B.
* **FFN `act_mode` + ветки архитектур:** `act_mode` (0=SwiGLU побитово как v0.95, 1=GeGLU `gelu_tanh`) в `fused_gate_up_swiglu_q4_w64` / `fused_swiglu_quantize_q8`; `post_weight==nullptr` (Qwen3), `gate==nullptr` (Qwen/Gemma); новые ядра `embed_scale_f16` / `embed_lookup_raw` / `geglu_mul_f16`.
* **Фикс spill:** `fused_gate_up_swiglu_q4_w64_kernel` chunk 8→4 (`g[8]/u[8]`→`g[4]/u[4]`) — VGPR 64→63, ScratchSize 20→0, Spill 4→0 (pre-existing от v0.95). **Muse-Glimmer побитово идентичен v0.95.**
* **Сборка:** все 5 целей BUILD_EXIT=0; все новые/изменённые ядра VGPR ≤ 64, ScratchSize = 0, Spill = 0.

---

### 🛠 v1.05 — ModelConfig v2 SWA/Global head dims, парсер Gemma 4, GeGLU-ядро

* **`ModelConfig` v2:** `head_dim_swa`/`n_kv_heads_swa` (sizeof=128 сохранён) + `eff_head_dim()`/`eff_n_kv_heads()`; ветка Gemma 4 в `gguf2glim` (head_dim 256/512 — отложено на v1.15); `geglu_mul_f16_kernel`; `MAX_LAYERS` 52→64. Все 5 целей BUILD_EXIT=0, 0 spill.

---

### 🆕 v1.00 — Универсальный `ModelConfig` (`.glim` v2): инфраструктура для Qwen 2.5/3 и Gemma 3

* **Универсальный `ModelConfig`** (ровно **128 байт**, `.glim` v2, проверено `static_assert`): `ArchFlags` (8 флагов архитектуры — `ATTN_GATE` / `POST_NORM` / `QK_NORM` / `FFN_GEGLU` / `EMBD_RMSNORM` / `EMBD_SCALE_SQRT` / `NORM_PLUS1` / `QKV_BIAS`) + размеры / RoPE / norm / logit-параметры + `global_layer_mask` (u64) — единое описание для **Muse-Glimmer-30B**, **Qwen 2.5/3 (32B)** и **Gemma 3 (27B)** без перекомпиляции движка.
* **Конвертер `gguf2glim` → `.glim` v2**: извлекает архитектуру из GGUF KV-метаданных (`general.architecture`, `*.embedding_length`, `*.feed_forward_length`, `*.block_count`, `*.attention.head_count[_kv]`, `*.attention.key_length`, `*.rope.freq_base`, `*.attention.sliding_window`, `*.attention.layer_norm_rms_epsilon`, `*.final_logit_softcapping`, `*.logit_scale`) и автоматически строит `ModelConfig` — Qwen → все слои Global, без SWA (Qwen 3 добавляет `QK_NORM`); Gemma 3 → `GeGLU` + SWA-паттерн `5:1` (`(i%6)==5`) + norm хранится как `w−1`; неизвестная/Muse → проверенные дефолты. **Обратная совместимость** с `.glim` v1 (Muse-Glimmer) сохранена.
* **Движок**: `GlimmerEngine` теперь читает `.glim` v2 (`ModelConfig` загружается из блока заголовка); путь **v1 (Muse-Glimmer) не тронут** — 100% обратная совместимость, все 5 целей `BUILD_EXIT=0`.
* **Статус / объём:** конвертер + универсальный конфиг + фундамент v2-загрузки — готово и проверено сборкой. Начальный фундамент `.glim v2` из `v1.00` полностью завершён в `v1.10–v1.45` (поддержка Qwen 2.5/3 32B, Gemma 3 27B, Gemma 4 31B и Muse-Glimmer-30B).

---

### 🛠 v0.95 — Возврат к проверенному на железе Decode-бейзлайну v0.85 (`225d3ce`)

* **Действие:** чистый откат `src/` к проверенному на живом железе бейзлайну v0.85 (`225d3ce`, побитово идентичен `de97f92`) через `git checkout 225d3ce -- src/` — `forward_prefill_chunk` и все ядра возвращены к состоянию с максимальным коэффициентом принятия DFlash-2 (2.72 tok/step @ 4K, 2.51 tok/step @ 8K) и чемпионским Decode. Контроль: `git diff 225d3ce -- src/` пуст.
* **Удалено из `src/` (эксперименты v0.90, сохранены в истории git `9bf4cad`/`35e4634`):** `fused_qkvg_mmq_32x32_kernel` с чередующимися чтениями `qs[xg*2]`/`qs[xg*2+1]`, внутрислойная fused-цепочка Norm+Q8 для `count >= 32` и синхронизация последнего снапшота префилла в `main.cpp`.
* **Подтверждённые на железе цифры (v0.95 = бейзлайн v0.85, 2× MI50 / Radeon Pro VII, B760, прогон владельца):** Decode — **46.62 tok/s** @ 4K (`21.45 мс/ток`, `2.72 tok/step`, **+48.4%** быстрее `llama-muse` @ `31.42 tok/s` на том же стенде); **40.57 tok/s** @ 8K (`24.65 мс/ток`, `2.51 tok/step`, **+28.8%** быстрее `llama-muse` @ `31.50 tok/s`); **33.71 tok/s** @ 16K (`29.66 мс/ток`, `2.21 tok/step`, **+11.6%** быстрее `llama-muse`); **51.62–56.58 tok/s** на коротком промпте (17 токенов, **+48%** быстрее базового `llama.cpp` @ `37.9 tok/s`); Warm IDE Agent TTFT — **351.7 ms** (hit rate Block Prefix Cache 98.3%, в 33.1 раза быстрее холодного старта).
* **Тестовый набор сохранён:** `tests/test_prefill_bitidentity.cpp` и `CMakeLists.txt` оставлены без изменений — тест остаётся в репозитории; однако его цель не линкуется против откатанного базового уровня (`fused_qkvg_mmq_32x32_kernel` появился после `225d3ce`). Все 5 основных целей собираются зелёными.
* **Сборка:** все 5 основных целей (`vegapulse-cli`, `test_layer0`, `test_dflash`, `test_tokenizer`, `gguf2glim`) **BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); ресурсное состояние базовой линии не изменилось (активные ядра инференса — ScratchSize = 0, VGPRs Spill = 0).

---

### 🛠 v0.90 — Бит-точный 32×32 MMQ Prefill (QKVGate + FFN), внутрислойный fused Norm+Q8, синхронизация последнего снапшота префилла

* **Корневой фикс — чередующаяся укладка `BlockQ8W64` (`src/kernels_wave64.hip`):** `quantize_f16_to_q8_w64_kernel` хранит элементы X чередующе — чётные слова `qs[xg*2]` содержат элементы `0..31` (пары с `w_lo`), нечётные `qs[xg*2+1]` — элементы `32..63` (пары с `w_hi`) — ровно как эталонное ядро `2row_pf8` (`qs[sub_lane*2]`/`qs[sub_lane*2+1]`). Оба 32×32 MMQ-ядра (`gemm_q4_q8_mmq_32x32`, `fused_qkvg_mmq_32x32`) теперь используют эти точные скалярные чтения: `s_x_qs[xm][bk*16+xg] = xblk->qs[xg*2]; s_x_qs[xm][bk*16+xg+8] = xblk->qs[xg*2+1];`. Прежние «identity»-чтения `qs[xg]`/`qs[xg+8]` смешивали элементы `0..31` и `32..63` в один LDS-слот → некоррелированный выход (`max_rel_diff ≈ 2.0` в `test_prefill_bitidentity`).
* **Фикс бага базовой линии в `gemm_q4_q8_mmq_32x32_kernel`:** `acc[2][2]` обнулялся внутри цикла K-tile `bb`, а `Y` записывалась каждый тайл — при `cols > 256` (проекции FFN `ffn_gate`/`ffn_up`/`ffn_down`) выживала только сумма последнего тайла. `acc` + координаты потока вынесены до цикла, эпилог `Y` выполняется один раз после него (фикс v0.50, потерянный при сбросе v0.75).
* **Внутрислойный fused Norm+Q8 (`src/engine.hpp`, `forward_prefill_chunk`, `count >= 32`):** вход слоя — `fused_rmsnorm_quantize_q8_kernel` вместо `rmsnorm_f16` + `quantize_f16_to_q8_w64`; перед FFN — `fused_post_res_pre_norm_q8_kernel` (residual `d_x += attn_out` с `post_attn_norm`, RMSNorm `ffn_norm`, прямая запись в `d_x_q8_tp`) вместо `fused_post_res_pre_norm_f16` + quantize. Межслоевой residual (выход FFN) остаётся стандартным FP16 `fused_post_res_pre_norm_f16_kernel(..., nullptr, nullptr)` — без межслоевого nullptr-хака.
* **Синхронизация последнего снапшота префилла (`src/main.cpp`):** D2D-копия последнего снапшота `(cnt-1)` → слот 0 `d_hidden_snap[0]` при `is_last && cnt > 1` во всех трёх циклах префилла (PP=2, TP=2 серверный, TP=2 CLI) — без неё первый spec-шаг после многоchunk-ного префилла (chunk = 256) читает слот 0 (0-й токен чанка) вместо последнего токена промпта.
* **Новый тест `tests/test_prefill_bitidentity.cpp`:** побитовая верификация fused 32×32 MMQ + fused Norm+Q8 ядер против эталонной цепочки `2row_pf8` (`count = 32, 256`).
* **Подтверждённые на железе цифры (v0.90, 2× MI50, прогон владельца):** `test_prefill_bitidentity` — **ALL PASS** (`over_tol = 0` на `count = 32` и `256`, `max_abs_diff = 0.000244..0.000977`); Prefill — **216.30 tok/s** @ 4K (было 200.73, **+7.8%**), **185.70 tok/s** @ 8K (было 171.05, **+8.6%**).
* **Сборка:** все 5 целей BUILD_EXIT=0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); `fused_qkvg_mmq_32x32` — **62 VGPR**, `gemm_q4_q8_mmq_32x32` — **62 VGPR**, `fused_rmsnorm_quantize_q8` — **28 VGPR**, `fused_post_res_pre_norm_q8` — **28 VGPR**: все **ScratchSize = 0, VGPRs Spill = 0**.

---

### 🛠 v0.85 — Откат `src/` к проверенному на железе эталону v0.75 (`de97f92`)

* **Действие:** чистый откат `src/` к проверенному на живом железе релизу v0.75 (`de97f92`) через `git checkout de97f92 -- src/` — полное удаление экспериментальной fused-цепочки Prefill из v0.80. Все ядра, `engine.hpp`, `kv_cache.hpp`, `comm_b760.hpp`, `dflash.hpp` и `main.cpp` теперь побитово идентичны `de97f92` (контроль: `git diff de97f92 -- src/` пуст).
* **Удалено (эксперименты v0.80):** `fused_qkvg_mmq_32x32_kernel` (−153 строки в `kernels_wave64.hip`), nullptr-guard `fused_post_res_pre_norm_q8_kernel`, fused-цепочка `count >= 32` в `forward_prefill_chunk` и TP=2 снапшот-копии в `main.cpp`.
* **Подтверждённые на железе цифры (v0.85, 2× MI50 / Radeon Pro VII, B760, прогон владельца):** Decode — **51.62–56.58 tok/s** (`17.67–19.37 мс/ток`, **+48%** быстрее базового `llama.cpp` @ `37.9 tok/s`) на коротком промпте (17 токенов); **46.62 tok/s** на 4K (`21.45 мс/ток`, `2.72 tok/step`, **+48.4%** быстрее `llama-muse` @ `31.42 tok/s` на том же стенде); **40.57 tok/s** на 8K (`24.65 мс/ток`, `2.51 tok/step`, **+28.8%** быстрее `llama-muse` @ `31.50 tok/s`); **33.71 tok/s** на 16K (`29.66 мс/ток`, `2.21 tok/step`, **+11.6%** быстрее `llama-muse` @ `30.20 tok/s`); Prefill — **200.73 tok/s** на 4K, **171.05 tok/s** на 8K, **139.70 tok/s** на 16K; PagedKVCache (`Scales-in-Page` `2112 B`) + Block Prefix Cache — **442.30 MB** на GPU @ 128K, hit rate **97.2%**.
* **Версионирование:** стандартизованная линейка релизов 0.x с шагом 0.05 — v0.85 является актуальным релизом; маппинг наследия: v3.5.1→v0.85, v3.5.0→v0.80, v3.4.8→v0.75, v3.4.7→v0.70, v3.4.6→v0.65, v3.4.5→v0.60, v3.4.4→v0.55, v3.4.3→v0.50, v3.4.2→v0.45, v3.4.1→v0.40, v3.4.0→v0.35, v3.3.0→v0.30, v3.2.1→v0.25, v3.2.0→v0.20 (релизы v3.1.x и старше сохраняют исторические номера версий).
* **Сборка:** все 5 целей (`vegapulse-cli`, `test_layer0`, `test_dflash`, `test_tokenizer`, `gguf2glim`) **BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); активные ядра инференса (RoPE, attention, MMQ GEMM, quantize) — **ScratchSize = 0, VGPRs Spill = 0**; 5 специализированных ядер базовой линии (`fused_gate_up_swiglu_q4_w64` 20 B, `gemm_q4_q8_tiled32x8` 32 B, `fused_gate_up_swiglu_tiled32x8` 208 B, `fused_qkvg_tiled32x8` 28 B, `dflash_shard_topk16_stage1` 80 B) сохраняют малый ненулевой ScratchSize — это состояние проверенного на железе эталона v0.75, не регрессия отката.

---

### 🛠 v0.80 — Восстановление fused 32×32 MMQ пути префилла (QKVGate + Fused Norm+Q8) поверх чистой v0.75

* **Цель:** вернуть ускорение префилла для `count >= 32` из `923a493` (v0.30, ~246 tok/s на 8K) поверх чистой базы v0.75 (`de97f92`) — без численных расхождений, которые вынудили откат v0.60.
* **`fused_qkvg_mmq_32x32_kernel` (`src/kernels_wave64.hip`):** fused GEMM Q/K/V/Gate восстановлен из `17f133a` с двумя критичными фиксами: (a) v0.50 — `acc[2][2]` и эпилог `Y` вынесены за цикл `bb` (в v0.30 аккумулятор обнулялся каждый K-tile, оставаясь только последний тайл); (b) identity-чтение X из v0.20 — скалярные `s_x_qs[xm][bk*16+xg] = xblk->qs[xg]; s_x_qs[xm][bk*16+xg+8] = xblk->qs[xg+8];` вместо `uint2`-пар `qs[2*xg]`/`qs[2*xg+1]` из v0.30, рассогласовавших слова X со словами W (корень численного расхождения).
* **`forward_prefill_chunk` (`src/engine.hpp`, ветка `count >= 32`):** восстановлена fused-цепочка — `fused_rmsnorm_quantize_q8_kernel` (RMSNorm+Q8-квантование за один проход) → `fused_qkvg_mmq_32x32_kernel` (Q/K/V/Gate одним запуском) → `fused_post_res_pre_norm_q8_kernel` (residual+RMSNorm+Q8 для входа FFN и межслоевого состояния) → 32×32 MMQ FFN GEMM (gate/up/down). Цикл `chunk_hashes` остаётся `p * 16 < count` (инвариант алиасинга страниц v0.75, не тронут).
* **Nullptr-guard `fused_post_res_pre_norm_q8_kernel`:** межслоевой вызов (между слоями i и i+1) передаёт `(nullptr, nullptr)` для `next_pre_weight`/`out_q8`, выполняя чистый residual-add (проход квантования пропускается); норм+квант следующего слоя выполняет `fused_rmsnorm_quantize_q8_kernel` в начале его итерации.
* **Синхронизация снапшота TP=2 префилла (`src/main.cpp`, серверный + CLI циклы):** D2D-копия `(cnt-1)` → слот 0 `d_hidden_snap[0]` после `encode_inject_batch_dev` (восстановлено из `f1b3edd`) — отсутствовала со сброса v0.70; без неё первый spec-шаг после длинного префилла читает 0-й токен чанка вместо последнего токена промпта.
* **Сборка:** все 5 целей BUILD_EXIT=0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); `fused_qkvg_mmq_32x32` — **62 VGPR**, `fused_post_res_pre_norm_q8` — **28 VGPR**: оба **ScratchSize = 0, VGPRs Spill = 0**. Аппаратные бенчмарки (префилл 1K–128K, ~246 tok/s на 8K) — ожидают прогона владельцем на 2× MI50.

---

### 🛠 v0.75 — Откат цикла `chunk_hashes` к `3fc9c1c` для предотвращения физического алиасинга страниц при многоchunk-ном префилле

* **Причина регрессии (подтверждена живым прогоном на 2× MI50):** изменение v0.70 `for (int p = 0; p < count; p += 16)` хешировало ВСЕ страницы чанка. При совпадении `page_hash` на чанках префилла `get_or_allocate_page` маппил несколько логических страниц одного промпта на одну и ту же физическую страницу `phys` в `page_cache` (перетирая KV-данные в HBM2!), роняя tok/step с 2.13 до 1.06 на 4K/8K. Исходный `p * 16 < count` хешировал только страницу 0 (для чанков ≤256 токенов); страницы 1..15 получали уникальный sentinel-хеш `0x8000... ^ (i<<40) ^ logical`, и каждая — свою физическую страницу (без алиасинга).
* **Фикс (`src/engine.hpp`, `forward_prefill_chunk`):** цикл возвращён к `for (int p = 0; p * 16 < count; p += 16)` (побитово как в проверенном эталоне `3fc9c1c`); `src/engine.hpp` теперь побитово идентичен `3fc9c1c`.
* **Сохранено:** гибридный `float`/`double` RoPE (v0.70) в 5 ядрах RoPE — `qk_norm_rope_kv_batch_kernel`, `qk_norm_rope_kv_batch_ptr_kernel` (`src/kernels_wave64.hip`) и `dflash_rope_kernel`, `dflash_rope_ptr_kernel`, `dflash_rope_single_ptr_kernel` (`src/kernels_dflash.hip`): `rope_pos < 32768` → `float`/`powf`, `rope_pos >= 32768` → `double + remainder(..., 6.283185307179586)`. `git diff 3fc9c1c..HEAD -- src/` содержит только ядра RoPE (`kernels_wave64.hip`, `kernels_dflash.hip`); `engine.hpp` отсутствует.
* **Сборка:** `vegapulse-cli` BUILD_EXIT=0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); ядра RoPE не изменялись — все 5 по-прежнему **ScratchSize = 0, VGPRs Spill = 0** (`qk_norm_rope_kv_batch` 40 VGPR, `qk_norm_rope_kv_batch_ptr` 41 VGPR, `dflash_rope`/`_ptr`/`_single_ptr` 26 VGPR). Аппаратные бенчмарки (воспроизводство эталона `3fc9c1c`: 4K 2.13 tok/step / 30.64 tok/s, 8K 32.06 tok/s, 64K 1.78 tok/step) — ожидают прогона владельцем на 2× MI50.

---

### 🆕 v0.70 — Чистый откат к проверенной базе `3fc9c1c` (v0.25) + гибридный float/double RoPE и полный 16-страничный `chunk_hashes`

* **Обоснование (живой прогон на 2× MI50):** `3fc9c1c` (v0.25) выдаёт эталонные числа — **4K: 2.13 tok/step (30.64 tok/s)**, **8K: 32.06 tok/s**, **64K: 1.78 tok/step (17.47 tok/s)** — тогда как экспериментальные изменения v0.30–v0.65 вызывали регрессии. Владелец вернул `src/` к проверенной базе v0.25.
* **`git checkout 3fc9c1c -- src/`:** все ядра, `engine.hpp`, `dflash.hpp`, `kv_cache.hpp`, `comm_b760.hpp` и `main.cpp` возвращены к побитовому состоянию рабочего релиза `3fc9c1c`.
* **Ровно 2 точечных улучшения поверх `3fc9c1c`:** (a) **Гибридный `float`/`double` RoPE** в `qk_norm_rope_kv_batch_kernel`, `qk_norm_rope_kv_batch_ptr_kernel` (`src/kernels_wave64.hip`) и `dflash_rope_kernel`, `dflash_rope_ptr_kernel`, `dflash_rope_single_ptr_kernel` (`src/kernels_dflash.hip`): `rope_pos < 32768` → быстрый `float`-путь (`powf`), `rope_pos >= 32768` → точный `double + remainder(..., 6.283185307179586)` (v0.25 уже имел double-precision phase reduction; гибрид добавляет float-быстрый путь, возвращая 54+ tok/s на коротком контексте и сохраняя 1.78+ tok/step на 64K–128K). (b) **Фикс шага цикла `chunk_hashes`** в `GlimmerEngine::forward_prefill_chunk` (`src/engine.hpp`): `for (int p = 0; p * 16 < count; p += 16)` → `for (int p = 0; p < count; p += 16)` — хешируются все `count/16` страниц чанка (ранее для чанков ≤256 токенов хешировалась только первая страница → страницы 1..15 получали sentinel-хеши и не переиспользовались prefix-кэшем).
* **Верификация:** `git diff 3fc9c1c..HEAD -- src/` содержит только эти 2 улучшения (5 ядер RoPE + 1 строка `chunk_hashes`); посторонних изменений нет.
* **Сборка:** все 5 целей BUILD_EXIT=0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); все 5 ядер RoPE — `qk_norm_rope_kv_batch` **40 VGPR**, `qk_norm_rope_kv_batch_ptr` **41 VGPR**, `dflash_rope`/`_ptr`/`_single_ptr` **26 VGPR**: все **ScratchSize = 0, VGPRs Spill = 0** (гибридный double-путь не даёт spill). Аппаратные бенчмарки (воспроизводство эталона `3fc9c1c`: 4K 2.13 tok/step / 30.64 tok/s, 8K 32.06 tok/s, 64K 1.78 tok/step + пик 54+ tok/s на коротком контексте) — ожидают прогона владельцем на 2× MI50.

---

### 🛠 v0.65 — Синхронизация слота 0 `d_hidden_snap` с эталоном v0.20 и верификация чистого диффа от `b50a229`

* **`src/main.cpp` (обе TP=2 петли — серверная и CLI):** восстановлено из эталона v0.20 (`b50a229`) копирование последнего снапшота в слот 0 при `n_acc > 1` — `GLIM_HIP_CHECK(hipMemcpy(engine.d_hidden_snap[0], engine.d_hidden_snap[0] + (n_acc - 1) * 5 * glimmer::HIDDEN_SIZE, 5 * glimmer::HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice));` — и передача `engine.d_hidden_snap[0]` в `drafter.draft_block(...)` вместо скользящего `cur_snap_ptr` (v0.30 Этап 3.1b), который мог пересекаться со стримом `drafter.stream` (драфтер читал слот `(n_acc-1)`, записанный `forward_speculative` на другом стриме без гарантии видимости). Объявления `cur_snap_ptr` удалены из обеих TP=2 петель. **Петля PP=2 (`pp_engine`) оставлена без изменений** (вне scope — она не TP=2).
* **Верификация чистого диффа (`git diff b50a229..HEAD -- src/`):** `gemm_q4_q8_mmq_32x32_kernel` — идентичен эталону кроме фикса v0.50 (вынос `acc[2][2]` и эпилога `Y` за цикл `bb`; код чтения `X` `qs[xg]`/`qs[xg+8]` побитово совпадает с `b50a229`); `gated_attn_batch_f16_kernel` — **побитово идентичен** `b50a229`; `gated_attn_splitk_uint2_stage1_kernel` — **побитово идентичен** `b50a229`; `DFlashDrafter::draft_block` (`src/dflash.hpp`) — идентичен эталону (отличия только в комментариях; `eval_block = std::min(active_block, 6)` и unconditional `std::memcpy` кандидатов в Coherent Host-Mapped буферы присутствуют уже в `b50a229`). **Сохранены:** только гибридный `float`/`double` RoPE (`rope_pos < 32768` → `float`, иначе `double + remainder`), `eval_block = 6`, `p < count` в `chunk_hashes` и `attn_norm` на всех слоях для `batch 5..8`.
* **Сборка:** все 5 целей BUILD_EXIT=0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); восстановленные ядра — `gemm_q4_q8_2row_pf8` **43 VGPR**, `gemm_q4_q8_mmq_32x32` **62 VGPR**, `fused_qkvg_2row_pf8` **44 VGPR**: все **ScratchSize = 0, VGPRs Spill = 0**. Аппаратные бенчмарки (воспроизводство эталона v0.20: 2.13 tok/step / 30.64 tok/s на 4K, 32.06 tok/s на 8K, чистый вывод при `--max-draft 5`) — ожидают прогона владельцем на 2× MI50.

---

### 🛠 v0.60 — Чистая стабилизация: возврат к проверенным v0.20 32×32 MMQ Prefill и 2row_pf8 batch 5..8 (с сохранением гибридного RoPE и PagedKV-фиксов)

* **Причина (живой прогон v0.55 `f1b3edd` на 2× MI50):** оба численных расхождения — 1.06 tok/step на 4K и мусор на `--max-draft 5` — исходят из экспериментальных MMQ-изменений v0.30/v0.35 (`fused_qkvg_mmq_32x32`, `uint2`-чтение по 68-байтному `BlockQ8W64` в MMQ-ядрах и `32×8` MMQ). Эталон v0.20 (`b50a229`) давал чистейшие 2.13 tok/step (30.64 tok/s) на 4K и 32.06 tok/s на 8K.
* **`gemm_q4_q8_mmq_32x32_kernel` (`src/kernels_wave64.hip`):** восстановлено чтение `X` из эталона v0.20 — скалярные `s_x_qs[xm][bk*16+xg] = xblk->qs[xg]; s_x_qs[xm][bk*16+xg+8] = xblk->qs[xg+8];` — вместо `uint2`-пар `qs[2*xg]`/`qs[2*xg+1]` из v0.30. Kernel квантования `X` хранит элементы в естественном порядке (`qs[g]` = эл. `[g*4, g*4+4)`), а слово W `k` даёт `w_lo = W[k*4..k*4+4)` / `w_hi = W[k*4+32..k*4+36)` — identity-разкладка v0.20 корректно сочетает слова `X` с W; interleaved-разкладка v0.30 их рассогласовывала (численное расхождение). Фикс v0.50 (вынос `acc[2][2]`/записи `Y` за цикл `bb`) сохранён.
* **`forward_prefill_chunk` (`src/engine.hpp`, ветка `count >= 32`):** восстановлена проверенная цепочка v0.20 — `rmsnorm_f16_kernel` + `quantize_f16_to_q8_w64_kernel` + 4× `gemm_q4_q8_mmq_32x32_kernel` (Q/K/V/Gate), и `fused_post_res_pre_norm_f16_kernel` + `quantize_f16_to_q8_w64_kernel` для входа FFN (вместо `fused_rmsnorm_quantize_q8` + `fused_qkvg_mmq_32x32` и `fused_post_res_pre_norm_q8` из v0.30). FFN-GEMM остаётся 32×32 MMQ. **Сохранены:** исправленный хеш-цикл всех страниц чанка (`p < count`) и копирование последнего снапшота `(cnt-1)` в слот 0.
* **`forward_speculative` (`src/engine.hpp`, ветка `batch_size >= 5 && batch_size <= 8`):** `fused_qkvg_mmq_32x8_kernel` и `gemm_q4_q8_mmq_32x8_kernel` заменены на проверенные `fused_qkvg_2row_pf8_kernel` и `gemm_q4_q8_2row_pf8_kernel` (QKVGate, attn_out, FFN gate/up/down, LM Head).
* **Все рабочие улучшения v0.20–v0.55 сохранены:** гибридный `float`/`double` RoPE (`pos < 32768` → `float`, `pos >= 32768` → `double + remainder`), `PagedKVCache` + `Scales-in-Page` (2112 B), блочный Prefix Cache, Dynamic Verify Batch, `eval_block = 6` (Инвариант №3), `std::memcpy` кандидатов в `cand_ids_hostmap` и per-layer attn RMSNorm для batch 5..8 из v0.55.
* **Сборка:** все 5 целей BUILD_EXIT=0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`); восстановленные ядра — `gemm_q4_q8_2row_pf8` **43 VGPR**, `gemm_q4_q8_mmq_32x32` **62 VGPR**, `fused_qkvg_2row_pf8` **44 VGPR**: все **ScratchSize = 0, VGPRs Spill = 0** (`-Rpass-analysis=kernel-resource-usage`). Аппаратные бенчмарки (воспроизводство 2.13 tok/step на 4K, 32.06 tok/s на 8K, принятие DFlash на `--max-draft 5`) — ожидают прогона владельцем на 2× MI50.

---

### 🛠 v0.55 — Фиксы аудита: attn RMSNorm на каждом слое для batch 5..8, хеши всех страниц чанка, последний снапшот префилла → слот 0 (TP=2)

* **Причина 1 (`src/engine.hpp`, `forward_speculative`, batch 5..8):** в конце слоя `i-1` `fused_post_res_pre_norm_f16_kernel(..., nullptr, nullptr)` НЕ обновляет `d_h_batch`/`d_x_q8_tp`, а attn RMSNorm выполнялся только при `i == 0` — поэтому на слоях `i = 1..51` `quantize_f16_to_q8_w64_kernel` квантовал устаревший `d_h_batch` предыдущего слоя (прямая причина мусора при `--max-draft 5`). **Фикс:** `rmsnorm_f16_kernel` теперь выполняется на КАЖДОМ слое `i = 0..num_layers-1` для batch 5..8 (quantize уже шёл на каждом слое в ветке `32×8` MMQ). Путь batch 2..4 не изменён (`fused_post_res_pre_norm_q8_kernel` заполняет `d_x_q8_tp` в конце слоя).
* **Причина 2 (хеши страниц в `forward_prefill_chunk`):** условие цикла `p * 16 < count` хешировало только ПЕРВУЮ страницу чанка (страницы 1..15 получали sentinel-хеши и никогда не переиспользовались prefix-кэшем) → исправлено на `p < count` (все `count/16` страниц чанка).
* **Причина 3 (TP=2 префилл, серверный + CLI циклы в `src/main.cpp`):** после `encode_inject_batch_dev` последний снапшот `(cnt-1)` не копировался в слот 0 (`d_hidden_snap[0]`), как в PP=2 — первый spec-шаг после длинного префилла читал 0-й токен чанка вместо последнего токена промпта. Добавлено `if (is_last && cnt > 1)` + D2D `hipMemcpy` в ОБА цикла TP=2.
* **Сборка:** все 5 целей BUILD_EXIT=0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`). Аппаратные бенчмарки (Decode/Prefill 1K–128K, принятие DFlash на `--max-draft 5`) — ожидают прогона владельцем на 2× MI50.

---

### 🛠 v0.50 — Фикс LDS X-tile bounds в MMQ-ядрах + вынос acc/Y за цикл bb K-tile

* **Причина (живой прогон v0.45 `2290ca3` на 2× MI50):** при `--max-draft 3` (batch=4, `2row_reg`) генерация чистая (51.86 tok/s, 2.46 tok/step), а при `--max-draft 5` (batch=6, `32×8 MMQ`) вывод ломается с 1-го токена. В MMQ-ядрах аккумулятор (`acc` / `acc[2][2]`) обнулялся *внутри* цикла K-tile `bb`, и запись в `Y` выполнялась *внутри* цикла — поэтому при `num_blocks > 4` (`cols > 256`) каждый новый тайл перезаписывал предыдущий результат, оставляя только последний тайл. В `fused_qkvg_mmq_32x32_kernel` это портило KV-кэш на 4K Prefill (Q/K/V-проекции держали только последний K-tile).
* **Фикс (`src/kernels_wave64.hip`):** инициализация аккумулятора вынесена *до* цикла `bb`, запись в `Y` — *после* цикла (один раз по результату, накопленному по всем K-tile). Применено ко всем четырём MMQ-ядрам: `gemm_q4_q8_mmq_32x8`, `fused_qkvg_mmq_32x8`, `gemm_q4_q8_mmq_32x32`, `fused_qkvg_mmq_32x32`. Загрузка X→LDS в `32×8` ядрах уже была плоской развёрткой (`xm = tid >> 5` ∈ 0..7, по одной паре `uint2` на поток `tid = 0..255`) — проверено как безопасное для `s_x_qs[8][65]` (нет OOB-перезаписи `s_w_qs`).
* **Без изменений в `src/engine.hpp`:** селектор проекций `fused_qkvg` (`rq=2048, rkv=128, rg=2048`, grid `136×⌈n/32⌉`) и смещения K/V (128 строк) корректны.
* **Все 5 целей: BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, без `-ffast-math`). Ядра `32×8`: **33 VGPR, ScratchSize = 0, VGPRs Spill = 0** (LDS 6944 B/блок); ядра `32×32`: **62 VGPR, ScratchSize = 0, VGPRs Spill = 0** (LDS 13568 B/блок). Аппаратные бенчмарки (Decode/Prefill 1K–128K, принятие DFlash на `--max-draft 5`) — ожидают прогона владельцем на 2× MI50.

---

### 🛠 v0.45 — Восстановлено обученное окно драфтера `eval_block = 6` (Инвариант №3) + верификация Prefill QKVGate/norm-пути

* **Восстановлено обученное окно драфтера (`src/dflash.hpp`, `DFlashDrafter::draft_block`):** Инвариант №3 — чекпоинт DFlash-2 для Muse-Glimmer обучен строго на `active_block = 6` (не более 5 черновых токенов, `--max-draft <= 5`). Расширение `eval_block` до `8`, внесённое в v0.35, выводило драфтер за пределы обученного окна, деградировало качество черновиков и `tok/step` (1.11 tok/step на `--max-draft 5..6`, 1.06 на 4K). Возвращено `int eval_block = std::min(active_block, 6);` — ядра `32×8 LDS MMQ` (`gemm_q4_q8_mmq_32x8`/`fused_qkvg_mmq_32x8`) сохранены для `batch = 5..6`.
* **Верификация Prefill QKVGate/norm-пути (`src/engine.hpp`, ветка `forward_prefill_chunk` `count >= 32`; `src/kernels_wave64.hip`):** сверка с эталоном v0.20 (`b50a229`) — селектор строк `fused_qkvg_mmq_32x32_kernel` (attn_q 0..2047, attn_k 2048..2175, attn_v 2176..2303, attn_gate 2304..4351), смещения `lr`, запись `Y` в эпилоге (`Y[token*rows_mat + local_row]`) и поток весов нормализации (`attn_norm` → QKVGate, `post_attn_norm`+`ffn_norm` → вход FFN, `post_ffw_norm` → межслоевой residual) семантически корректны; слитные q8-ядра (`fused_rmsnorm_quantize_q8`, `fused_post_res_pre_norm_q8`) эквивалентны пути v0.20 `f16`+quantize (пропуск промежуточного FP16-округления — точнее). Изменений в Prefill-пути не потребовалось.
* **Все 5 целей: BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, стоковые флаги, без `-ffast-math`). `gated_attn_batch_f16_kernel`: **35 VGPR, ScratchSize = 0**; hot-path MMQ/attention-ядра: **ScratchSize = 0**, максимум VGPR = 64. Аппаратные бенчмарки (tok/step на 4K, принятие DFlash на `--max-draft 5`) — ожидают прогона владельцем на 2× MI50.

---

### 🛠 v0.40 — Восстановлен проверенный char2 SWA `gated_attn_batch_f16_kernel` (полное принятие DFlash)

* **Причина регрессии `tok/step`:** переписывание в v0.30 `gated_attn_batch_f16_kernel` на 4-слотовый `uint2`-паттерн искажало внимание на позициях черновика `b >= 1` в SWA-слоях (`b=0` оставался точным), роняя `tok/step` (2.56→2.37 на 17 ток, 2.13→1.29 на 4K, 1.49 на batch=7) — вдобавок к уже исправленному в v0.35 багу синхронизации кандидатов.
* **Фикс (`src/kernels_wave64.hip`):** `gated_attn_batch_f16_kernel` возвращён побайтово к проверенному эталону v0.20 из коммита `b50a229` — 8-волновой 1-слотовый `char2`-цикл, `Scales-in-Page` (`PAGE_HEAD_STRIDE = 2112`), регистровый кэш `cached_lp`/`cached_phys`. Все остальные улучшения v0.30/v0.35 сохранены (`fused_qkvg_mmq_32x32`/`32x8`, `gemm_q4_q8_mmq_32x8`, гибридный RoPE, `eval_block = 8`, безусловный `memcpy` кандидатов).
* **Все 5 целей: BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, штатные флаги, без `-ffast-math`). Восстановленное ядро: **35 VGPR, ScratchSize = 0, VGPRs Spill = 0** — как в эталоне v0.20. Аппаратные бенчмарки (полное принятие DFlash на batch 4..7, tok/step на 4K/64K) — ожидают прогона владельцем на 2× MI50.

---

### 🆕 v0.35 — Багфикс синхронизации кандидатов DFlash-2 + LDS MMQ 32×8 для batch 5..8

* **Критичный багфикс DFlash-2 — восстановлена синхронизация кандидатов (`src/dflash.hpp`):** возвращена безусловная `std::memcpy` свежих кандидатов (`h_cand_flat`/`h_unary_flat`) в Coherent Host-Mapped буферы `cand_ids_hostmap`/`cand_unary_hostmap` перед каждым `dflash_lattice_walk_kernel`. В v0.30 этот memcpy был удалён под предлогом, что device-Top-16 движка всегда заполняет эти буферы, — но живой прогон показал, что для части `topk_fn`-путей это не выполнялось: в `h_topk_ids[0]` оставались устаревшие кандидаты, и `tok/step` падал на 4K/64K (2.13→1.29 на 4K, 1.78→1.03 на 64K). Копия 256 байт (~0.1 мкс) гарантирует 100% актуальность кандидатов при любом `topk_fn`.
* **Специализированные LDS-тайловые MMQ 32×8 для окна batch 5..8 (`src/kernels_wave64.hip`, `src/engine.hpp`):** новые `gemm_q4_q8_mmq_32x8_kernel` и `fused_qkvg_mmq_32x8_kernel` — каждый поток считает один выходной элемент (`acc` = 1 VGPR), LDS с padding +1 против bank conflicts (~7 КБ/блок), кооперативная загрузка W (4 `uint32_t`/поток) и X (1 `uint2`/поток), накопление `sdot4`. Ветка `forward_speculative` `batch_size >= 5 && batch_size <= 8` переведена с `2row_pf8` на `32x8` MMQ (QKVGate, attn_out, FFN gate/up/down, LM Head). `eval_block` драфтера расширен с `min(…, 6)` до `min(…, 8)` — `--max-draft 5..6` (`batch = 6..7`) оценивает все кандидаты.
* **Все 5 целей: BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, флаги `-O3 --offload-arch=gfx906 -Wall -Wextra -fno-math-errno`, без `-ffast-math`). Регистровый бюджет (`-Rpass-analysis=kernel-resource-usage`): `gemm_q4_q8_mmq_32x8` — 32 VGPR, `fused_qkvg_mmq_32x8` — 32 VGPR — все **ScratchSize = 0, VGPRs Spill = 0**. Аппаратные бенчмарки (Decode/Prefill 1K–128K, принятие DFlash-2, tok/step на 4K/64K) — ожидают прогона владельцем на 2× MI50.

---

### 🆕 v0.30 — Гибридный RoPE, слитный QKVGate MMQ + Norm+Q8 Prefill, 4-слотовый uint2 SWA attention, zero-copy DFlash-2

* **Гибридный float/double RoPE в 5 ядрах (`src/kernels_wave64.hip`, `src/kernels_dflash.hip`):** для `pos < 32768` фаза поворота вычисляется в `float` (сохраняет пиковую скорость Decode на коротких/средних контекстах), для `pos >= 32768` — в `double` через `remainder(pos·inv_freq, 2π)` — устранена потеря точности float-фазы на контекстах 32K–128K (дрейф RoPE → деградация внимания на длинном контексте). Ядра: `qk_norm_rope_kv_batch_kernel`, `qk_norm_rope_kv_batch_ptr_kernel` (основной путь TP=2) и `dflash_rope_kernel`, `dflash_rope_ptr_kernel`, `dflash_rope_single_ptr_kernel` (драфтер DFlash-2).
* **Слитный QKVGate 32×32 MMQ + `uint2` Q8-загрузки + слитный Norm+Q8 Prefill (`src/kernels_wave64.hip`, `src/engine.hpp`):** новое `fused_qkvg_mmq_32x32_kernel` — проекции Q/K/V/Gate одним запуском на bank-conflict-free 32×32 LDS-тайлах `sdot4`; `gemm_q4_q8_mmq_32x32_kernel` переведён на `uint2` (64-битный `global_load_dwordx2`) загрузки `BlockQ8W64` — сокращение глобальных транзакций на тайл вдвое; `forward_prefill_chunk` использует слитные RMSNorm+Q8 и fused post-res pre-norm Q8 (убраны отдельные запуски norm/quantize на слой). Диспетчер: `count >= 32` → MMQ.
* **Zero-copy DFlash-2 (`src/dflash.hpp`, `src/main.cpp`):** драфтер работает напрямую поверх буферов `hipHostMallocMapped | hipHostMallocCoherent` без повторного memcpy снапшотов; скользящий указатель `cur_snap_ptr` в спекулятивных циклах (CLI + сервер) передаёт драфтеру текущий hidden-снапшот device-указателем, убирая синхронный D2D `hipMemcpy` на каждом принятом шаге.
* **4-слотовый `uint2` SWA attention (`gated_attn_batch_f16_kernel`):** ядро перестроено по образцу `gated_attn_splitk_uint2_stage1_kernel` — Q в FP32-регистрах (8 элементов на lane), волна wave64 делится на 16-lane подгруппы (`sub_lane = lane & 15`, `slot_sub = lane >> 4`), 16 lane × 8 байт (`uint2` = 8 int8) = 128 = HEAD_DIM, одна волна обрабатывает 4 KV-слота за итерацию (шаг `t_base += 32`), 8 волн → 32 слота; cross-slot merge через `__shfl_xor(..., 16/32, 64)` с guard `-1e29f`, cross-wave merge 8 волн через LDS (~4.1 КБ). Paged-путь (Scales-in-Page) и legacy-кольцо сохранены.
* **Все 5 целей: BUILD_EXIT=0** (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`, флаги `-O3 --offload-arch=gfx906 -Wall -Wextra -fno-math-errno`, без `-ffast-math`). Регистровый бюджет (`-Rpass-analysis=kernel-resource-usage`): `fused_qkvg_mmq_32x32` — 63 VGPR, `gemm_q4_q8_mmq_32x32` — 63 VGPR, `gated_attn_batch_f16` — 54 VGPR — все **ScratchSize = 0, VGPRs Spill = 0**; ни одно ядро не получило новых spill/scratch. Аппаратные бенчмарки (Decode/Prefill 1K–128K, принятие DFlash-2) — ожидают прогона владельцем на 2× MI50.

---

### 🆕 v1.4.0 — 56.58 tok/s, 36B выравнивание Q4_W64, слитные межслойные Norm+Q8, одноплатный DFlash HIP Graph

* **Новый рекорд пиковой генерации: `56.58 tok/s`** (`17.67 мс/ток`, `2.61 tok/step`, **+49.3% быстрее** базового `llama.cpp` @ `37.9 tok/s`).
* **36-байтное выравнивание `BlockQ4W64` в VRAM** при загрузке `.glim`: дисковый формат остаётся 34 байта (`BlockQ4W64Disk`), но веса распаковываются в 36-байтный `BlockQ4W64` с `uint16_t pad` для одиночных 32-битных `global_load_dword` вместо парных 16-битных `global_load_ushort` — лучший коалесинг HBM2 на `gfx906`.
* **Сквозное слияние нормализаций и квантования (`fused_post_res_pre_norm_q8_kernel`):** объединение `post_attn_norm + ffn_norm + Q8` внутри слоя и `post_ffw_norm(i) + attn_norm(i+1) + Q8` между слоями `0..50` — экономия **154 запусков ядер** и **154 проходов по HBM2** на каждый спекулятивный шаг.
* **Ускорение драфтера `DFlash-2` на `GPU0`:** офлайн-квантование матриц свёртки (`attn_conv_proj`, `ffn_conv_proj`) и `selector_hidden` в `Q8_W64` (`sdot4`), плюс одноплатный `HIP Graph` для 5 слоёв драфтера (кэш `g_draft_exec[17]`, `d_pos_info` на GPU0).

---

### 🆕 v1.3.0 — Ускоренный спекулятивный шаг и без-CPU конвейер DFlash-2

* **Ускорение спекулятивного шага на 14.6%** (52 слоя + драфтер DFlash-2): **`56.0 мс → 47.8 мс`**, пик **`51.46–53.11 tok/s`** на генерациях в 128 токенов.
* **Без-CPU конвейер DFlash-2, полностью в VRAM:** `anchor_on_dev` (якорь на устройстве, без хостового `memcpy`), `encode_inject_dev` (слитые encode+inject на GPU, без `hipStreamSynchronize`) и батчевый `encode_inject_batch_dev` для принятых черновиков — тот же без-CPU путь теперь управляет и HTTP-сервером (`--port`).
* **Ускорение prefill и FFN:** `rocBLAS` FP16 GEMM на prefill-чанках (`count >= 32`), слитное ядро `fused_swiglu_quantize_q8_kernel` и побитовые маски слотов (`t & (max_slots-1)`) во внимании Flash-Decoding.
* **Зафиксированные инварианты:** не включать `-funsafe-math-optimizations` (неточные `expf`/`rsqrtf` роняют принятие DFlash-2 с `3.00` до ~`2.10` tok/step); оставаться в тайле `batch_size = 4` (`2row_reg`) на `gfx906` (большие тайлы дают VGPR spill и деградацию); межкартный захват HIP Graph отключён на ROCm 6.0 (memory faults единого `hipGraphExec_t`) — вместо него прямой запуск ядер.

---

### 🆕 v0.20 — Мягкий динамический батч верификации (без `bs=1`-простоя) + Scales-in-Page локальность TLB

* **Мягкий динамический батч верификации (`Dynamic Verify Batch`, `src/main.cpp`):** из спекулятивных циклов `TP=2` (серверный и CLI) удалена жёсткая ветка `fallback_rem = 16` (полное отключение драфтера на 16 шагов `bs=1` + отдельный `encode_inject_dev`, резко ронявшая `tok/step` на длинном контексте). Вместо неё на каждом шаге вычисляется адаптивная глубина черновика `cur_max_draft` по EMA-эффективности `acc_ema`: `< 1.35f → 1` (`batch = 2`), `< 1.75f → min(max_draft, 2)` (`batch = 3`), иначе `max_draft` (`batch = 4`); `acc_ema = 0.85f·acc_ema + 0.15f·n_acc` обновляется непрерывно, без сброса в `bs=1`. На `gfx906` `batch = 2, 3, 4` используют одно и то же 1-тайловое ядро `2row_reg`, но при низкой предсказуемости вычисления тратятся только на 1-й черновой токен, при этом сохраняется возможность принять 2 токена за шаг.
* **`Scales-in-Page` — локальность scales на границе 4-КБ страниц (`src/kv_cache.hpp`, `src/kernels_wave64.hip`):** в `PagedKVCache` K и scales каждой физической страницы объединены в одну смежную запись — stride на (страницу, голову) = `16·128 B (K int8) + 16·sizeof(__half2) (scales) = 2048 + 64 = 2112 байт`. Ядра `qk_norm_rope_kv_batch_kernel`, `gated_attn_batch_f16_kernel` и `gated_attn_splitk_uint2_stage1_kernel` при `block_table != nullptr` читают K по адресу `k_cache + (phys_page·n_kv_heads + kv_h)·2112 + slot·128`, а scale (`__half2`) по `... + 2048 + slot·4`; legacy-путь `PP=2` (`block_table == nullptr`) сохраняет прежнюю формулу (`k_cache + th·128`). Раскладка `d_v_pool` не изменена. K и scales одной страницы лежат в смежной ~2-КБ записи (две соседние страницы ≈ 4 КБ TLB) вместо scales в самом конце всего пула (десятки МБ от `d_k_pool`) — устранены TLB-промахи при чтении KV на контекстах 8K–128K.
* **Подтверждённые замеры (v0.20, 2× AMD Instinct MI50 / Radeon Pro VII, B760 `PCIe x16 + x4`, прогон владельца):** Decode пик (ctx=17) — **53.97–56.58 tok/s** (`17.67–18.53 мс/ток`, spec step `45.7 мс`, **+48% быстрее** базового `llama.cpp` @ `37.9 tok/s`); Decode @ 4K — **30.64–33.21 tok/s** (`32.64 мс/ток`, `Scales-in-Page` + `Dynamic Verify Batch`); Decode @ 8K — **32.06 tok/s** (`31.19 мс/ток`, `uint2 FP32-Q Split-K` + `Scales-in-Page` — **быстрее `llama-muse` @ `31.50 tok/s`** на том же стенде); Prefill @ 4K — **208.95 tok/s** (`19.60 с`, `32×32 LDS MMQ sdot4`); Prefill @ 8K — **181.96 tok/s** (`45.02 с`). `PagedKVCache` + Block Prefix Cache: 16-токенные страницы с `Scales-in-Page` (`2112` байт на голову/страницу), hit rate **97.2%** (`22/23` страниц переиспользовано).
* **Все 5 целей: BUILD_EXIT=0**, ядра **VGPR ≤ 52, ScratchSize = 0, 0 spill** (`qk_norm_rope_kv_batch` — 33 VGPR, `gated_attn_batch_f16` — 35 VGPR, `gated_attn_splitk_uint2_stage1` — 51 VGPR; splitk-ядро использует 32-битные paged-смещения для удержания в регистровом бюджете).

---

### v3.1.3 — Регистровый кэш `phys_page` в циклах страницного внимания, корректный `rollback` для `mapped_pages`

* **Регистровый кэш `phys_page` в страницном внимании:** `gated_attn_batch_f16_kernel` (шаг `t += 8` при страницах по 16 токенов → `logical_page` меняется только каждые 2 итерации) и `gated_attn_splitk_uint2_stage1_kernel` (4 последовательных слота волны в 75% случаев делят страницу `t_base >> 4`) теперь кэшируют `block_table[logical_page]` в двух регистрах (`cached_lp`/`cached_phys`) — повторные чтения из глобальной памяти во внутреннем цикле KV заменяются регистровыми хитами.
* **Корректный `PagedKVCache::rollback` для многозапросного HTTP-сервера:** откат к `accepted_seq_len` теперь удаляет из `mapped_pages` все записи логических страниц `>= accepted_seq_len / 16` (граничная неполная страница перераспределяется следующим `ensure_pages_for_range` без перезаписи страниц, зарегистрированных в `page_cache`), и уменьшает `ref_count` временных sentinel-страниц (decode/spec) за границей отката, возвращая их в `free_pages` — устранена утечка страниц при многочасовой работе сервера (ранее `ref_count` только рос, делая LRU-евикт мёртвым).
* **Включает hotfix v3.1.2:** пять взаимосвязанных багов адресации PagedKVCache, давших повторы слов (`likely likely...`) при `block_table != nullptr` — per-layer пулы страниц (OOB в SWA), уникальные sentinel-хеши (hash-0 схлопывание), per-instance `mapped_pages`, `ensure` на обоих GPU, chunk-hash индексация от `base_pos`.
* **Все 5 целей: BUILD_EXIT=0**, ядра **VGPR ≤ 50, ScratchSize = 0, 0 spill** (`gated_attn_batch_f16` — 32 VGPR, `gated_attn_splitk_uint2_stage1` — 50 VGPR).
* **Подтверждённые цифры с железа (2× MI50, прогон владельца):** Decode на чистом выводе — **53.69 tok/s**, Prefill @ 4K — **205.58 tok/s**, блочный HTTP Prefix Cache — **96.7%** hit rate.

### v3.1.1 — PagedKVCache интегрирован в основной путь TP=2, ring-safe защита SWA, блочный Prefix Cache

* **PagedKVCache в GlimmerEngine (`src/engine.hpp`):** `GlimmerEngine` переведён с `HybridKVCache` на `PagedKVCache kv[2]` — страницный KV-кэш `KV_PAGE_SIZE=16` с единым буфером `[K-пул | scales]` (ядра читают scales по адресу `k_cache + max_slots*n_kv_heads*128`), общим пулом страниц на все слои (`max_pages_pool = max(max_pages_global, max_pages_swa)`) и device-таблицей `d_block_table`.
* **Ring-safe защита SWA-кольца (`SWA_WINDOW=2048` = 128 страниц):** в ядрах `qk_norm_rope_kv_batch_kernel`, `gated_attn_batch_f16_kernel` и `gated_attn_splitk_uint2_stage1_kernel` при ненулевом `block_table` логическая страница берётся с учётом `page_mask`: Global — `t >> 4`, SWA — `(t >> 4) & page_mask` (100% защита от выхода за пределы 128-страничной таблицы на контекстах 4K–128K).
* **`ensure_pages_for_range` + `upload_all_block_tables`** перед каждым `forward_token` / `forward_prefill_chunk` / `forward_speculative` — FNV-1a цепочка хешей 16-токенных страниц, маппинг logical → physical с переиспользованием через `page_cache`.
* **Блочный Prefix Cache в HTTP-сервере (`src/main.cpp`):** постраничный матчинг по `hash_kv_page` с точной сверкой токенов и защитой SWA при частичном попадании в префикс.
* **Все 5 целей: BUILD_EXIT=0**, ядра **VGPR ≤ 47, ScratchSize = 0, 0 spill**.
* **Реальные замеры на 2× MI50 (v3.1.0, коммит 453e6f9):** Prefill @ 4K — **208.95 tok/s** (19.60 с), Prefill @ 8K — **181.96 tok/s** (45.02 с), Decode @ 8K — **27.55 tok/s** (36.30 ms/tok), пик короткого Decode — **55.61 tok/s**.

### v3.1.0 — Полный 32×32 `MMQ` для всех проекций Prefill, целочисленный аккумулятор `isum`, страницный `Q8_0` KV-кэш + блочный Prefix Cache

* **Полный 32×32 `MMQ` для всех тяжёлых проекций Prefill (`count >= 32`):** `attn_out` (6656×2048), `ffn_gate`/`ffn_up` (9984×6656) и `ffn_down` (6656×9984) переведены с `gemm_q4_q8_2row_pf8_kernel` на `gemm_q4_q8_mmq_32x32_kernel` — в v3.0.0 на LDS-тайловый MMQ были только Q/K/V/Gate (~20% FLOPS слоя), теперь ~80% FLOPS слоя работают на bank-conflict-free тайлах 32×32. Для `2 <= count < 32` сохранён проверенный путь `2row_pf8`.
* **Целочисленный аккумулятор `isum` в `gemm_q4_q8_mmq_32x32_kernel` (63 VGPR, ScratchSize=0, 0 spill):** умножение масштабов `(dw * dx) * isum` вынесено из внутреннего цикла по словам и выполняется ровно один раз на блок `bk` (ранее 8 раз на блок, хотя масштабы веса/активации постоянны для всех 64 элементов блока); `sdot4` теперь накапливает прямо в четыре живых int32-регистра. `#pragma unroll 1` на цикле по словам (unroll 2 держал две итерации загрузок одновременно и давал spill 6 VGPR).
* **Страничный `Q8_0` KV-кэш (`PagedKVCache`, `src/kv_cache.hpp`):** физический пул страниц по `KV_PAGE_SIZE = 16` токенов (`d_k_pool`/`d_v_pool`/`d_scales` + device-таблица `d_block_table`), менеджер свободных страниц с `ref_count` и LRU `page_cache`, блочный Prefix Cache на базе 64-битной FNV-1a цепочки хешей 16-токенных страниц (`hash_kv_page(prev_hash, &tokens[p * 16])`). Ядра `qk_norm_rope_kv_batch_kernel`, `gated_attn_batch_f16_kernel` и `gated_attn_splitk_uint2_stage1_kernel` принимают опциональный `block_table` (nullptr = legacy ring buffer — нулевой оверхед: 33/32/47 VGPR, 0 spill).
* **Блочный Prefix Cache в HTTP-сервере:** линейное сравнение `cached_ids` заменено постраничным матчингом по FNV-1a цепочке страниц с точной сверкой токенов (защита от коллизий), лог `[cache] prompt=… hit=… (%), pages_reused=%d/%d` — IDE-агенты (Cline / Roo Code) мгновенно переиспользуют неизменённые 16-токенные страницы префикса, даже если файл в середине контекста изменился.
* **Неизменённые пути:** короткий Decode (`seq_max <= 2048`) и `uint2` Split-K attention (`> 2048`) побайтово идентичны; все пять целей пересобираются чисто (`BUILD_EXIT=0`) в `ghcr.io/g0ldd1/ruby-gfx906:2.2.2` с `-Rpass-analysis=kernel-resource-usage`.

---

### 🆕 v3.0.0 — `uint2` FP32-Q Split-K attention в стиле ik_llama.cpp (>2K) + bank-conflict-free 32×32 LDS `MMQ` `sdot4` GEMM

* **Full-Wave64 FP32 Q × `uint2` Q8_0 K/V Split-K attention (`gated_attn_splitk_uint2_stage1_kernel`, 50 VGPR, 0 spill):** при `seq_max > 2048` матрица Q больше не квантуется в `int8` — она хранится в FP32-регистрах (8 элементов на lane, нет потери точности на выбросах Q — первопричина сбоя на 8K). Каждая волна `wave64` делится на 4 подгруппы по 16 lane (16 lane × 8-байтный `uint2` = 128 = `HEAD_DIM`), поэтому одна волна читает и обрабатывает **4 KV-слота за итерацию** 64-битными транзакциями `global_load_dwordx2`; 8 волн блока делают шаг `t_base += 32`. Cross-slot merge через `__shfl_xor(…, 16/32, 64)` с guard `-1e29f` и rescale на `exp2f`; `num_splits = clamp((128 + 16·batch − 1) / (16·batch), 2, 16)`. Путь короткого контекста (`seq_max <= 2048`: `char2` Flash-Decoding, `before_correction`, 104-блочный Coherent 64B SoA AllReduce, GPU Lattice Walk) не тронут.
* **Bank-conflict-free 32×32 LDS-тайловый `MMQ` `sdot4` GEMM (`gemm_q4_q8_mmq_32x32_kernel`, 56 VGPR, 0 spill):** крупные чанки Prefill (`count >= 32`) переключаются с `fused_qkvg_2row_pf8_kernel` на 32×32 LDS-тайловый GEMM (архитектура ik_llama.cpp `mmq.cu`): padding +1 слово на строку (`s_w_qs[32][33]`, `s_x_qs[32][65]`) устраняет bank conflicts, регистровый микротайл 2×2 (`acc[2][2]`) и `#pragma unroll 2` во внутреннем цикле по словам (полный unroll давал spill 14 VGPR). Переиспользование весов из LDS растёт в 32 раза.
* **Проверено на 2× MI50 (прогон владельца, 100% точность):** короткий промпт (17 tok) **55.61 tok/s** (17.98 ms/tok, 2.56 tok/step); 4K — Prefill **132.43 tok/s** (рост со 127.84), Decode **27.61 tok/s** (36.22 ms/tok, 2.10 tok/step); 8K — Prefill **114.29 tok/s** (рост со 109.77), Decode **25.02 tok/s** (39.97 ms/tok, 2.03 tok/step) — сбой на 8K полностью устранён.
* **`PP=2` hidden taps:** требование `merge_hidden_snaps_dev0` уже было выполнено в v2.4.0 — проверено, правки не потребовались.

---

### 🆕 v2.4.0 — GPU-native `PP=2` Prefill, Zero-CPU DFlash-2 в `PP=2`, окно верификации batch=8 (`--max-draft 7`), фикс `gguf2glim`

* **GPU-native `PP=2` Prefill (`src/pp_engine.hpp`):** lookup + RMSNorm эмбеддингов выполняются целиком на GPU0 одним `embed_lookup_rmsnorm_kernel` (`dim3(count)`×`dim3(256)` поверх device-буфера токенов `d_toks_pp`) — убраны 256 синхронных D2H `get_raw_token_embd` (по 13 КБ) + CPU `norm_embd` + H2D на каждый чанк префилла; hidden-снапшоты снимаются одним kernel-нод `copy_batch_rows_kernel` вместо до 1280 отдельных `hipMemcpyAsync` (D2D memcpy невалиден внутри `hipStreamBeginCapture` на ROCm 6.0). Цель — **230–260 tok/s** `PP=2` Prefill.
* **Zero-CPU `DFlash-2` в `PP=2` (`src/main.cpp`, `src/pp_engine.hpp`):** `merge_hidden_snaps_dev0` копирует hidden-слоты {26,38,50} с GPU1 прямо в `d_hidden_snap[0]` на GPU0 одним strided `hipMemcpy2D` через включённый peer access (fallback host-staging на B760 без P2P); ветка `--pp --spec` включает `target_feats_on_dev`/`anchor_on_dev` — `encode_inject_batch_dev` чанками по 16 прямо из VRAM на префилле, `encode_inject_dev` для bs=1 fallback, anchor — device-указатель в `token_embd` (без D2H на каждом шаге).
* **Окно верификации batch=8 (`--max-draft 7`):** сквозной `INT8` `fused_int8` расширен до batch 2..8; `2row_pf8`-диспетчеризация для batch 5..8 (QKV `fused_qkvg_2row_pf8_kernel`, attn_out/FFN `gemm_q4_q8_2row_pf8_kernel`, `fused_swiglu_quantize_q8_kernel`); кэш одноплатных position-independent HIP Graph `g_pp0_spec_exec[9]`/`g_pp1_spec_exec[9]` по batch_size (`pos <= 2048`) — по одному `hipGraphLaunch` на GPU за шаг верификации.
* **Фикс `gguf2glim` (`tools/gguf2glim.cpp`):** `conv_base`/`norm` драфтера и все 1D/3D тензоры теперь пишутся как F32 (раньше `conv_base` ошибочно квантовался в Q4_W64 с `cols=2`, давая 0-байтные блоки); полная 256-элементная деквантовка `Q6_K` (каноничная раскладка llama.cpp, побитовая сверка с `gguf/quants.py` на 200 случайных блоках).
* **Путь `TP=2` (`src/engine.hpp`) не изменялся:** пиковый decode **55.72–56.58 tok/s**, `before_correction`, 104-блочный Coherent 64B SoA PCIe AllReduce.

---

### 🆕 v2.3.0 — Сквозной `INT8` Norm+Q8 в `PP=2`, встроенный Argmax в LM Head, Split-K >2K, сплит слоёв 23/29

* **Возврат `before_correction` (`dflash_softcap_post = false`, `src/engine.hpp`, `src/pp_engine.hpp`, `src/kernels_dflash.hip`, `src/dflash.hpp`):** полный `LOGIT_SCALE` + tanh-softcap снова применяются к логитам **до** Top-16 — конфигурация, давшая **2.61–2.84 tok/step и 56+ tok/s** на Muse-Glimmer-1.5-30B. Ядро решётки и `DFlashDrafter::draft_block` получают явный параметр `bool softcap_post = false`; удалён мёртвый блок `if (r < 16)` в `dflash_lattice_walk_kernel` (thread-локальные массивы невидимы для других лейнов).
* **Сквозной `INT8` на всех 52 слоях `PP=2` (`src/pp_engine.hpp`):** при `batch_size` 2..4 цепочка `fused_post_res_pre_norm_q8_kernel` (post-norm + residual + следующий attn-norm + Q8 одним ядром) заменяет раздельные запуски `rmsnorm` + `quantize` на каждой границе слоёв — **убирает +104 запуска ядер на шаг спекуляции**. `d_x_q8` квантуется один раз на блок слоёв и переносится через fused-ядра между слоями.
* **Встроенный Argmax в LM Head (`gemm_q4_q8_2row_argmax_kernel` + `verifier_top1_stage2_kernel`, `batch_size <= 4`):** verify-голова считает частичный argmax по блокам словаря в 202 048 токенов (`grid_lm = 25256`) и редуцирует его в `batch_size` готовых `int` ID — без записи `202048 × batch` логитов, без прохода softcap и стадии Top-16 (Top-1 инвариантен к монотонным преобразованиям логитов).
* **Диспетчеризация `sdot4 Split-K` attention на длинном контексте в `PP=2` (`launch_pp_gated_attn`):** Global-слои переключаются на Full-Wave64 `sdot4 Split-K` Flash-Decoding при `seq_max > 2048` (та же геометрия `NUM_HEADS = 32` / `NUM_KV_HEADS = 2`, что и в пути TP), поэтому контексты 4K–128K в конвейерном режиме получают то же ускорение attention.
* **Динамический сплит слоёв (`split_layer` из заголовка `pp_shard0.glim`):** `PPEngine` читает точку сплита из заголовка шарда вместо хардкода 26/26 — перепаковка с `--split-at 23` даёт GPU0 23 слоя + драфтер, GPU1 29 слоёв + LM-голову (аналог `--tensor-split 44,56` в llama-muse).
* **Детерминированная инициализация `d_pos_pp`:** `hipMemset` в `init()` плюс копия позиции, перенесённая **до** `capture_spec4_graphs()` — ptr-ядра всегда читают корректную позицию при первом воспроизведении графа.
* **Корректность `gguf2glim` (`tools/gguf2glim.cpp`):** новый helper `ggml_tensor_bytes(ggml_type, num_elements)` вычисляет точный размер на диске для тензоров F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K вместо предположения `num_elements * 4`.

---

### 🆕 v2.2.0 — `dflash_softcap_post` (after_correction) + спекулятивный `DFlash-2` в режиме `PP=2` с одноплатными HIP Graph

* **`dflash_softcap_post = after_correction` (`src/engine.hpp`, `src/pp_engine.hpp`, `src/kernels_dflash.hip`, `src/dflash.hpp`):** перенесено из llama-muse — `LOGIT_SCALE` применяется к логитам **до** Top-16 (новое scale-only ядро `apply_logit_scale_kernel`), а `LOGIT_SOFTCAP * tanh(x / LOGIT_SOFTCAP)` — **после** прибавления `dot(prev, next)` внутри решётки (`dflash_lattice_walk_kernel` на GPU0 и CPU fallback в `DFlashDrafter::draft_block`) для обоих путей — `TP=2` и `PP=2`.
* **Спекулятивное декодирование `PP=2` + `DFlash-2` (`src/pp_engine.hpp`, `src/main.cpp`):** конвейерный режим (GPU0 = слои `0..25`, GPU1 = слои `26..51` + полная LM-голова, ровно **одна** пересылка активаций на проход вместо 104 PCIe AllReduce барьеров) теперь поддерживает `--spec`: hidden taps `{2, 14}` (GPU0) и `{26, 38, 50}` (GPU1) снимаются на каждый verify-батч, Top-16 unary-логиты вычисляются на GPU1 (полная голова `[202048, 6656]` без шардирования словаря), драфтер `DFlash-2` работает на GPU0 с GPU Lattice Walk.
* **Одноплатные HIP Graph для верификации `PP=2` (`g_pp0_spec4_exec` / `g_pp1_spec4_exec`):** поскольку ни в блоке слоёв GPU0, ни в блоке GPU1 нет межкарточного PCIe-поллинга, оба блока захватываются как position-independent графы (`qk_norm_rope_kv_batch_ptr_kernel` / `gated_attn_batch_f16_ptr_kernel` читают позицию из device-буфера) для `batch_size == 4` при `pos <= 2048` — по одному запуску графа на GPU на шаг верификации и единственной копии активаций GPU0 → GPU1 между ними.
* **Пороги TP=2 перепроверены:** `sdot4 Split-K` при `seq_max <= 2048` (+14% над однопроходным `char2` на 5K реального кода) и Prefill `2row_pf8` для всех батчей `count >= 2`.

---

### 🆕 v2.1.5 — `dflash_softcap_post` (after_correction) в GPU Lattice Walk

* Softcap перенесён **после** корректирующего члена решётки (`dot(prev, next)`) в `dflash_lattice_walk_kernel` и CPU fallback; до Top-16 применяется только `LOGIT_SCALE` (`apply_logit_scale_kernel`) — в точности как в конфигурации llama-muse `Muse-Glimmer-1.5-30B + DFlash-2`.

---

### 🆕 v2.0.0 — Lock-Free Coherent 64B SoA PCIe AllReduce, Zero-CPU DFlash-2, Full-Wave64 sdot4 Split-K

* **Lock-Free Coherent 64B SoA PCIe AllReduce (`src/comm_b760.hpp`):** полная замена 104 драйверных барьеров `hipEventRecord` / `hipStreamWaitEvent` на выровненные 64-байтные SoA-буферы (`int8_t* h_q8_data` + `__half* h_q8_scales` в `hipHostMallocMapped | hipHostMallocCoherent`) с синхронизацией через `Posted MWr` + `__builtin_amdgcn_buffer_wbinvl1_vol()` — специально под десктопные чипсеты B760 без P2P и PCIe AtomicOps.
* **Zero-CPU `DFlash-2` + 10-барьерный GPU Lattice Walk (`src/dflash.hpp`, `src/kernels_dflash.hip`):** перенос `Selector Lattice Walk` из системной DDR4 в HBM2 `GPU0` (`dflash_lattice_walk_kernel`, оптимизирован с 85 до 10 барьеров `__syncthreads()`), прямая передача слитых Top-16 кандидатов через Coherent Host-Mapped буферы (`h_topk_ids` / `h_topk_vals`) и одноплатный `HIP Graph` для 5 слоёв драфтера на `GPU0` — пиковая скорость **55.72–56.58 tok/s** (`17.67–17.95 мс/ток`, длительность шага **45.7 мс**).
* **Full-Wave64 `sdot4 Split-K` Attention для длинных Global-слоёв (`src/kernels_wave64.hip`):** 2-этапный `Split-K Flash-Decoding` с квантованием `Q` в `int8x4` (`__builtin_amdgcn_sdot4`), обработкой 2 слотов KV на волну (`lane 0..31` → `t`, `lane 32..63` → `t+1`, 100% загрузка ALU волны) и адаптивным порогом `p_min` (`0.10` при `pos > 2048`) — до **33.21 tok/s** на 4K контексте (быстрее `llama-muse` @ `31.42 tok/s`) при сохранении **127.8–145.7 tok/s** на Prefill (`2row_pf8`).
* **Улучшения IDE-агентов и конвертера:** исправлен переход канала `reasoning_content` → `content` в спекулятивном режиме (`src/main.cpp`), добавлен флаг `--max-draft <N>` и полная 256-элементная распаковка `Q4_K` / `Q5_K` (`get_scale_min_k4`) в `tools/gguf2glim.cpp`.

---

### 🆕 v1.5.0 — INT8 PCIe AllReduce, 64-битные Q8-загрузки, встроенный Argmax LM Head, HIP Graph драфтера, готовность к IDE-агентам

* **Рекордная скорость генерации: `54.93–56.58 tok/s`** (`17.67–18.21 мс/ток`), длительность спекулятивного шага **`46.1 мс`** — на **`17.7%` быстрее** v1.2.0 и на **`+49.3%` быстрее** базового `llama.cpp`. Prefill на коротком промпте: **`120.39 tok/s`**.
* **8-битное блочное сжатие PCIe AllReduce (`CommBlockQ8`, `68B`)** на всех `64` CU: `FP16 → INT8` с поблочным (64 элемента) масштабированием сокращает трафик десктопной шины PCIe x16+x4 на **`47%`** без потери точности.
* **Смежная раскладка `BlockQ8W64` + 36-байтное выравнивание `BlockQ4W64` в VRAM:** переход на 64-битные `global_load_dwordx2` (`uint2`) и 32-битные `global_load_dword` во всех `sdot4`-ядрах — лучший коалесинг HBM2 на `gfx906`.
* **Встроенный `Argmax` в эпилоге LM Head (`gemm_q4_q8_2row_argmax_kernel`):** поиск Top-1 встроен прямо в GEMM-ядро — исключены запись/чтение `808 КБ` логитов в HBM2 и отдельный запуск `verifier_top1_stage1_kernel`.
* **Два одноплатных `HIP Graph` (`g_draft_exec` + `g_enc_inject_exec`) + офлайн-`Q8` (`sdot4`) для драфтера `DFlash-2` на `GPU0`:** весь конвейер `encode_inject_dev` (18 последовательных запусков ядер) реплеится одним `hipGraphLaunch`.
* **Готовность к IDE-агентам (Cline / Roo Code / OpenCode):** полноценный парсер многошагового диалога `messages[]` с родными спецтокенами Muse-Glimmer, **Prefix Caching** (мгновенное переиспользование KV-кэша системного промпта до `87–99%` с защитой окна `SWA_WINDOW = 2048`) и разделение размышлений модели в поле `reasoning_content` (OpenAI-совместимо).

---

### 🚀 Ключевые инженерные решения и архитектура

* **Регистровый 2-Row High-Occupancy `sdot4` GEMM без `LDS` (`257.7 ГБ/с`):** полный отказ от разделяемой памяти (`LDS`) и барьеров `__syncthreads()` за счёт удержания 2 строк весов × 4 активаций в VGPR-регистрах волны `wave64` (`__builtin_amdgcn_sdot4`).
* **Раздельная диспетчеризация ядер для Decode и Prefill (`dec4` и `pf8`):**
  * **Decode (`batch <= 4`):** компактное 8-регистровое ядро `2-Row sdot4` максимизирует occupancy волн на SIMD (`22.13 мс/ток`).
  * **Пакетный Prefill (`chunk = 256`):** 2D-грид `sdot4` с локальным поиском эмбеддингов прямо в VRAM (`embed_lookup_rmsnorm_kernel`) выходит на **`145.67 tok/s`** (в **4.2 раза** быстрее по-токенного префилла).
* **Векторизованный Top-1 Argmax верификатора на `__half2`:** пропускает проход `scale·tanh` softcap (монотонен — argmax не меняется) и сортировку Top-16 на верификаторе LM Head, убирает остаточную PCIe-копию 400 KB `h_hidden_snap` — пик **`54.93–56.58 tok/s`** (`17.67–18.21 мс/ток`).
* **Асимметричное окно спекуляции DFlash-2 (`6 -> 4`):** 5-слойный двунаправленный драфтер `DFlash-2` работает на окне `active_block = 6` (`avg 2.46 tok/step`), тогда как 52-слойный верификатор и `LM Head` проверяют только `3` черновых токена (`batch = 4`). Zero-PCIe конвейер удерживает `target_feats`, `anchor_embd` и `block_norm` в HBM2 `GPU0`.
* **Кастомный PCIe `AllReduce` для десктопных чипсетов (`comm_b760.hpp`):** обходит отсутствие аппаратного P2P (`can_peer == 0`) на чипсетах B760 через pinned host-буферы и размерность блока `wave64` (`64` потока под все `64` CU карты).
* **Гибридный аппаратно-квантованный KV-кэш (`Global + SWA`, `Q8_0`):** чередующиеся слои Global Attention (`128K` контекст) и Sliding Window Attention (`2048` слотов) с мгновенным откатом (`rollback`); int8 + `half2`-scale на голову (`char2` I/O) срезают VRAM KV-кэша до **`442.3 MB` на GPU @ 128K** (против `871 MB` FP16) и вдвое уменьшают трафик чтения HBM2 на длинном контексте.

---

### 📊 Воспроизводимые бенчмарки (2× AMD Radeon Pro VII, `gfx906`, 32 ГБ HBM2)

| Режим / Нагрузка | Базовая версия (`v0.1`) | Muse-Glimmer Baseline (`v0.85` / `v1.45`) | Ускорение / Примечание |
| :--- | :---: | :---: | :--- |
| **Генерация (`TP=2` + DFlash-2 `--spec`, пик ctx=17)** | `19.25 tok/s` | **`51.62–56.58 tok/s`** (`17.67–19.37 мс/ток`) | **+48%** быстрее базового `llama.cpp` @ `37.9 tok/s` |
| **Генерация @ 4K (`4 096 tok`)** | — | **`46.62 tok/s`** (`21.45 мс/ток`, `2.72 tok/step`) | **+48.4%** быстрее `llama-muse` (`31.42 tok/s`) на том же стенде |
| **Генерация @ 8K (`8 192 tok`)** | — | **`40.57 tok/s`** (`24.65 мс/ток`, `2.51 tok/step`) | **+28.8%** быстрее `llama-muse` (`31.50 tok/s`) |
| **Генерация @ 16K (`16 384 tok`)** | — | **`33.71 tok/s`** (`29.66 мс/ток`, `2.21 tok/step`) | **+11.6%** быстрее `llama-muse` (`30.20 tok/s`) |
| **Чтение промпта (`Prefill`, `TP=2`, 4K tok)** | `~35.00 tok/s` | **`200.73 tok/s`** | **+473%** за счёт `PF_CHUNK=256` + VRAM lookup |
| **Чтение промпта (`Prefill`, `TP=2`, 8K tok)** | — | **`171.05 tok/s`** | — |
| **Чтение промпта (`Prefill`, `TP=2`, 16K tok)** | — | **`139.70 tok/s`** | — |
| **PagedKVCache (`Scales-in-Page` `2112 B`) + Block Prefix Cache** | — | **`442.30 MB`** на GPU @ 128K | Hit rate **97.2%** |

---

### 🤖 Проверенный замер агентского цикла IDE (Cline / Roo Code — OpenAI SSE, `--port 8088 --spec --max-draft 3`)

Живой замер OpenAI-совместимого HTTP/SSE-сервера на **реальном коде C++20/HIP репозитория** (корпус `2 519` токенов), 2× MI50, `TP=2` + DFlash-2:

| Шаг агента | Промпт | TTFT | Блочный Prefix Cache | Ускорение отклика |
| :--- | :--- | :---: | :--- | :---: |
| **Шаг 1 — Cold Prefill** | `2 477 tok` | **`11 629.5 ms`** (`11.63 с`) | `pages_reused = 0/155` (`0.0%`) | — |
| **Шаг 2 — Warm Block Prefix Cache Hit** | `2 519 tok` | **`351.7 ms`** (`0.35 с`) | hit `2 477 / 2 519` (**`98.3%`**), `pages_reused = 154/158` | **`33.1×`** (**−97.0%** задержки) |

* **Ускорение TTFT в `33.1×` на втором шаге агента** — блочный `PagedKVCache` (`Scales-in-Page` `2112 B`) переиспользует `154/158` страниц (`98.3%` попадание по токенам), при этом SSE-стриминг сохраняет разделение `reasoning_content` / `content` для IDE-агентов.
* **Рабочее окно агента:** в многошаговых агентских сценариях (Cline, Roo Code, Continue, OpenCode) основное окно `4K–16K` токенов работает на **`33.71–46.62 tok/s`** (**на +11.6% .. +48.4% быстрее `llama-muse`**), а блочный prefix cache даёт отклик **~0.35 секунды** на каждом следующем шаге диалога.

---

### 🛠 Сборка и запуск (Podman / ROCm)

```bash
# Сборка внутри ROCm-контейнера под gfx906
podman run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  -v ~/VegaPulse:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.2 \
  bash -c "mkdir -p /work/build && cd /work/build && cmake .. && make -j\$(nproc) vegapulse-cli"

# Запуск TP=2 + DFlash-2 Speculative Decode (56.58 tok/s пик)
podman run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  -v ~/VegaPulse:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.2 \
  /work/build/vegapulse-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --spec --max-draft 3

# Запуск OpenAI-совместимого HTTP-сервера в фоне
podman run -d --name vegapulse-srv --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined -p 8080:8080 \
  -v ~/VegaPulse:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.2 \
  /work/build/vegapulse-cli --weights /work/weights --port 8080 --spec --max-draft 3
```

---

## Экосистема Aurora · Dev & R&D

Проект входит в единый стек инструментов для локального инференса LLM, телеметрии оборудования и отказоустойчивой инфраструктуры от [@stopcrim007-dot](https://github.com/stopcrim007-dot):

- **[VegaPulse](https://github.com/stopcrim007-dot/VegaPulse)** — кастомный C++20/HIP движок инференса для двух AMD `gfx906` (`TP=2`, `PP=2`, DFlash-2 на `56.58 tok/s`).
- **[strata-qwen4-gfx906-ubuntu26-guide](https://github.com/stopcrim007-dot/strata-qwen4-gfx906-ubuntu26-guide)** — официальный гайд в документации Strata Manager (PR #279) и бенчмарки `Qwen4-35B-A3B` на двух MI50 (контекст `131K–1M`).
- **[strata-gfx906-ubuntu26-guide](https://github.com/stopcrim007-dot/strata-gfx906-ubuntu26-guide)** — базовое руководство по запуску `Qwen3.8-Flash-Next` (`IQ3_XXS`, DFlash2) на `gfx906` и Ubuntu 26.04.
- **[pulsedash](https://github.com/stopcrim007-dot/pulsedash)** — операционный дашборд телеметрии (`TTFT`, загрузка HBM2, логи агентов) для локальных LLM-узлов.
- **[aurora-gateway-oss](https://github.com/stopcrim007-dot/aurora-gateway-oss)** — отказоустойчивый асинхронный Telegram-шлюз на Python с витриной GPU-телеметрии и админ-панелью.
- **[auto-vps-vpn](https://github.com/stopcrim007-dot/auto-vps-vpn)** — CLI-утилита развёртывания dual-stack шлюза (`VLESS+REALITY` + `Hysteria 2`) с резервированием через Cloudflare Tunnel.

**Живая телеметрия станции и запросы на R&D:** [@aurora_devbot](https://t.me/aurora_devbot) · `info@radarlot.ru`

## Лицензия

MIT — см. [LICENSE](LICENSE).

## Нативный конвертер: gguf2glim

Для пользователей, которые предпочитают нативные C++ инструменты вместо Python-зависимостей, VegaPulse включает `gguf2glim` — многопоточный конвертер GGUF → .glim, написанный на чистом C++20 без внешних зависимостей.

### Сборка

```bash
# Компиляция напрямую через g++ (без зависимостей HIP/ROCm)
g++ -O3 -std=c++20 -pthread tools/gguf2glim.cpp -o build/gguf2glim
```

### Использование

```bash
./build/gguf2glim --help
# Usage: gguf2glim --input <model.gguf> [--draft <draft.gguf>] --out-dir <dir> 
#          [--mode tp|pp] [--pp-split <layer>] [--threads <N>]
```

**Аргументы:**
- `--input <model.gguf>` — Входной GGUF файл (обязательно)
- `--draft <draft.gguf>` — Опциональный GGUF драфтера DFlash-2 (создаст `dflash_gpu0.glim`)
- `--out-dir <dir>` — Выходная директория для .glim, vocab.bin, merges.bin (обязательно)
- `--mode <tp|pp>` — Режим конвертации (по умолчанию: `tp` для tensor parallelism)
- `--pp-split <layer>` — Слой разреза pipeline parallelism (для `--mode pp`)
- `--threads <N>` — Количество потоков (по умолчанию: `std::thread::hardware_concurrency()`)

### Возможности

- **Парсер GGUF v2/v3** — Читает заголовок, KV-метаданные и информацию о тензорах
- **Деквантование GGML** — Поддержка F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K
- **Квантование BlockQ4W64** — Точное соответствие `src/model_spec.hpp` (34 байта на 64 веса)
- **Экспорт токенизатора** — Записывает `vocab.bin` и `merges.bin` в точном формате, ожидаемом `GlimmerTokenizer::load`
- **Поддержка TP=2 / PP=2** — Разрезка тензоров для tensor или pipeline parallelism
- **Многопоточность** — Параллельное деквантование и квантование через `std::thread`
- **Генерация заголовка `.glim` v2** — пишет 128-байтовый заголовок `ModelConfig` (архитектура, послойные размеры QKV/FFN, SWA/Global-паттерн, метаданные квантования)
- **Поддержка Gemma 4** — `Unified KV` (дублирование attn_k→attn_v для Global-слоёв), деквантование `Q4_K`/`Q5_K`/`Q6_K`, послойные размеры QKV (256/512), `layer_output_scale`

### Ограничения

**Примечание:** `gguf2glim` — это **полноценный автономный конвертер на C++20** с полной поддержкой:
- Парсинг GGUF v2/v3
- Деквантование GGML (F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K)
- Нарезка TP=2 (main_shard0.glim + main_shard1.glim)
- Нарезка PP=2 (pp_shard0.glim + pp_shard1.glim)
- Конвертация драфтера DFlash-2 (dflash_gpu0.glim)
- Экспорт токенизатора (vocab.bin + merges.bin)

**Реализовано:**
- ✅ Полный парсер GGUF v2/v3 (заголовок, KV-метаданные, информация о тензорах)
- ✅ Деквантование GGML для всех основных типов квантования
- ✅ Квантование BlockQ4W64 (точное соответствие `src/model_spec.hpp`)
- ✅ Экспорт токенизатора (vocab.bin, merges.bin в точном формате)
- ✅ Чтение данных тензоров из GGUF файлов
- ✅ Нарезка TP=2 с правилами col/row split (main_shard0.glim + main_shard1.glim)
- ✅ Нарезка PP=2 с разрезанием по слоям (pp_shard0.glim + pp_shard1.glim)
- ✅ Конвертация драфтера DFlash-2 (dflash_gpu0.glim)
- ✅ Запись .glim файлов с GlimHeader и 64-байтным выравниванием
- ✅ Многопоточная архитектура с `std::thread`
