# Техническая спецификация: Muse-Glimmer-1.5-30B + DFlash-2 drafter
# Источник: локальные GGUF-метаданные /home/ivan/ai/Strata-data/models/Muse-Glimmer-1.5-30B/
# Дата: 2026-12-23. HF-репозитории geo-blocked (см. ниже), GGUF = авторитетный артефакт прода.

## 1. Источники
- HF official: `meta-models/Muse-Glimmer-1.5-30B` (safetensors, 12 шардов, 36.5K downloads,
  likes 1560, apache-2.0, теги: transformers, safetensors, muse_glimmer, image-text-to-text,
  arxiv:2504.13181, arxiv:2609.19969).
- Скачивание config.json/index.json с HF и hf-mirror.comGeblockt: "This model is not available in your region".
- Авторитетный источник спецификации: локальные GGUF (парсятся без весов):
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15G, 731 тензор, Q4_K)
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.8G, 81 тензор; general.name =
    "Muse-Glimmer-1.5-30B-assistant" — соответствует HF `meta-models/Muse-Glimmer-1.5-30B-assistant`)
  - `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (3.6G, BF16) — vision-энкодер ОТДЕЛЬНО
- Запуск прода: llama.cpp `--model-draft dflash-...gguf --spec-draft-n-max 6` (speculative decoding).

## 2. Muse-Glimmer-1.5-30B (основная модель)
| Параметр | Значение |
|---|---|
| architecture | `muse-glimmer` |
| hidden_size (embedding_length) | **6656** |
| intermediate_size (feed_forward_length) | **19968** |
| num_hidden_layers (block_count) | **52** |
| num_attention_heads | **32** |
| num_key_value_heads | **2** (GQA 32:2) |
| head_dim (key_length=value_length) | **128** (32×128=4096 Q/K/V-out; 2×128=256 K/V) |
| vocab_size | **202048** (output.weight 6656×202048, untied) |
| rope_theta (freq_base) | **500000.0** |
| sliding_window | **2048** |
| rms_norm_eps | **1e-5** (9.999999747378752e-06) |
| context_length | **1048576** (1M) |
| final_logit_softcapping | 20.0 |
| logit_scale | 0.1961161345243454 (= 26^-0.5) |
| sampling (GGUF default) | temp=1.0, top_k=64, top_p=0.95 |
| tokenizer | gpt2/BPE, pre=`inkling2`, vocab 202048, merges 439802; bos=200000, eos=200001, eot=200008, pad=200018 |

### SWA/Global паттерн (52 слоя)
`sliding_window_pattern` = **SSSG × 13** (период 4):
- SWA (True, window=2048): 39 слоёв — индексы 0,1,2, 4,5,6, 8,9,10, ..., 48,49,50
- Global (False): 13 слоёв — индексы **3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51** (каждый 4-й, i%4==3)

### Паттерны тензоров (17 уникальных, 731 всего = 52×14 + 3)
```
token_embd.weight                    6656×202048   Q4_K    x1
output.weight                        6656×202048   Q4_K    x1   (untied head)
output_norm.weight                   6656          F32     x1
blk.{N}.attn_norm.weight             6656          F32     x52
blk.{N}.ffn_norm.weight              6656          F32     x52
blk.{N}.post_attention_norm.weight   6656          F32     x52  (Gemma-style post-norm)
blk.{N}.post_ffw_norm.weight         6656          F32     x52  (Gemma-style post-norm)
blk.{N}.attn_q.weight                6656×4096     Q4_K    x52
blk.{N}.attn_k.weight                6656×256      Q4_K    x52
blk.{N}.attn_v.weight                6656×256      Q4_K    x52
blk.{N}.attn_output.weight           4096×6656     Q4_K    x52
blk.{N}.attn_gate.weight             6656×4096     Q4_K    x52  (gated attention, уникально)
blk.{N}.attn_q_norm.weight           128           F32     x52  (QK-norm)
blk.{N}.attn_k_norm.weight           128           F32     x52  (QK-norm)
blk.{N}.ffn_gate.weight              6656×19968    Q4_K    x52
blk.{N}.ffn_up.weight                6656×19968    Q4_K    x52
blk.{N}.ffn_down.weight              19968×6656    Q4_K    x52
```
Особенности для C++/HIP движка:
- 4 RMSNorm на слой (attn_norm, ffn_norm, post_attention_norm, post_ffw_norm) — pre+post нормы.
- `attn_gate` (6656×4096) — пер-слойная gate-матрица на attention output (размерность = heads×head_dim).
- QK-norm (attn_q_norm/attn_k_norm, dim 128) — нормализация по head_dim.
- FFN: gate/up/down (SwiGLU), intermediate 19968 = 3×hidden/1.003... (19968/6656 = 3.0002).
- Мультимодальность: vision-часть НЕ в основном GGUF — отдельный mmproj (BF16).
  Для text-only движка mmproj просто не грузить. В HF safetensors-репо ключи vision
  (предположительно `visual.*`/`model.visual.*`) — index.json geo-blocked, не верифицирован.

## 3. DFlash-2 drafter (архитектура `dflash`, 2.8B)
| Параметр | Значение |
|---|---|
| general.name | Muse-Glimmer-1.5-30B-assistant |
| block_count (слоёв драфтера) | **5** |
| block_size (размер блока черновика) | **16** токенов |
| embedding_length | **6656** (= main hidden) |
| feed_forward_length | **19968** (= main FFN) |
| head_count / head_count_kv | **32 / 8** (GQA 32:8) |
| head_dim | **128** |
| attention.causal | **0** (НЕкаузальное — двустороннее внимание по блоку черновика) |
| sliding_window / pattern | 2048 / все 5 слоёв SWA (SSSSS) |
| rope.freq_base | 500000.0 (как у main) |
| context_length | 1048576 |
| rms_norm_eps | 1e-5 |
| conv_kernel_size / conv_group_size | 2 / 16 (short-conv слои) |
| selector_rank / selector_top_k | 256 / 16 |
| mask_token_id | 201818 (маска для draft-позиций) |
| tokenizer | идентичен main (202048 vocab, inkling2) |

### Связь с основной моделью
- **target_layers = [2, 14, 26, 38, 50]** — hidden_states снимаются с 5 слоёв main-модели
  (старт со 2-го, шаг ~12: 2→14→26→38→50; последний — предпоследний слой 50 из 0..51).
- `fc.weight` = **33280×6656** = (5×6656)×6656 — конкатенация 5 target hidden → проекция в 6656.
- `selector_hidden.weight` 6656×256, `selector_predecessor.weight` 256×202048,
  `selector_successor.weight` 256×202048 — head выбора токенов (rank-256, top-k 16),
  использует predecessor/successor эмбеддинги (EAGLE-3-стиль).
- `enc.output_norm.weight` — нормализация энкодерного входа.

### Паттерны тензоров драфтера (21 уникальный, 81 всего = 5×15 + 6)
```
fc.weight                            33280×6656     Q4_K      x1
enc.output_norm.weight               6656           F32       x1
output_norm.weight                   6656           F32       x1
selector_hidden.weight               6656×256       Q4_0_4_8  x1
selector_predecessor.weight          256×202048     Q4_0_4_8  x1
selector_successor.weight            256×202048     Q4_0_4_8  x1
blk.{N}.attn_norm.weight             6656           F32       x5
blk.{N}.ffn_norm.weight              6656           F32       x5
blk.{N}.attn_q.weight                6656×4096      Q4_K      x5
blk.{N}.attn_k.weight                6656×1024      Q4_K      x5   (8 KV heads × 128)
blk.{N}.attn_v.weight                6656×1024      Q4_K      x5
blk.{N}.attn_output.weight           4096×6656      Q4_K      x5
blk.{N}.attn_q_norm.weight           128            F32       x5
blk.{N}.attn_k_norm.weight           128            F32       x5
blk.{N}.attn_conv_base               6656×2×2       F32       x5   (short conv)
blk.{N}.attn_conv_proj.weight        6656×1664      Q4_0_4_8  x5   (1664 = 6656/4)
blk.{N}.ffn_gate.weight              6656×19968     Q4_K      x5
blk.{N}.ffn_up.weight                6656×19968     Q4_K      x5
blk.{N}.ffn_down.weight              19968×6656     Q4_K      x5
blk.{N}.ffn_conv_base                6656×2×2       F32       x5
blk.{N}.ffn_conv_proj.weight         6656×1664      Q4_0_4_8  x5
```
Кванты: Q4_K (основные), Q4_0_4_8 (conv/selector), F32 (нормы/conv_base).

## 4. Файлы артефактов
- `~/glimmer-gfx906-bench/spec/main_model.gguf.json` — полная таблица 731 тензоров + metadata
- `~/glimmer-gfx906-bench/spec/dflash.gguf.json` — полная таблица 81 тензора + metadata
- `~/glimmer-gfx906-bench/spec/gguf_parser.py`, `analyze_spec.py`, `extract_arrays.py` — парсеры