# glimmer-gfx906

Нативный C++20 / HIP инференс-движок для плотной модели **Muse-Glimmer-1.5-30B**
+ блочного диффузионного драфтера **DFlash-2** на двух AMD Instinct MI50 (`gfx906`),
по философии `ruby-gfx906`. Text-only / coding, OpenAI-совместимый сервер
(`/v1/chat/completions`) для Hermes Agent.

Целевая скорость: ~105–135 ток/с (код), ~85–105 ток/с (текст), контекст до 512K в HBM2 (FP16).

## Архитектура TP=2 без P2P (gfx906)

Стенд: MSI PRO B760-P DDR4 II, i7-13700HX ES, 64 ГБ DDR4-2400.

| GPU | Слот | Топология | Пропускная способность |
|-----|------|-----------|------------------------|
| GPU0 | PCI_E1 (`03:00.0`) | PCIe 4.0 x16 напрямую от CPU | ~25 ГБ/с |
| GPU1 | PCI_E3 (`09:00.0`) | PCIe 4.0 x4 через чипсет B760 / DMI | ~6.3 ГБ/с |

`P2P = 0` — прямой `hipDeviceCanAccessPeer` невозможен (разные корневые комплексы).

**Транспорт AllReduce (104 барьера на 52 слоя) — только Event-Driven Host-Mapped Zero-Copy:**
`hipHostMallocMapped` + `hipEventRecord` + `hipStreamWaitEvent` с аппаратным сбросом L2
на границе ядер. Замерено на B760: **Batch=1 → 2.162 мс** (20.79 мкс/барьер),
Batch=8 → 4.724 мс, Batch=12 → 6.241 мс. GPU spin-wait (`while` + `atomicAdd` по
`hipHostMallocCoherent`) **запрещён** — на gfx906 дедлок из-за отсутствия межкарточной
когерентности L2-кэша.

Авто-детект `hipDeviceCanAccessPeer`: `1` → прямой P2P (серверные x8+x8 / x16+x16),
`0` → Event Host-Mapped (десктопные B760).

**Модели (спецификация — `docs/spec/SPEC_REPORT.md`, точные шейпы — `docs/spec/*.gguf.json`):**
- Основная: `muse-glimmer`, 52 слоя, hidden 6656, FFN 19968 (SwiGLU), GQA 32:2,
  head_dim 128, RoPE θ=500000, паттерн внимания `SSSG × 13` (39× SWA-2048 + 13× Global),
  4 RMSNorm на слой + `attn_gate` (gated attention), logit_softcap 20.0.
- Драфтер DFlash-2: 5 слоёв, целиком на GPU0, `block_size=16`, некаузальное внимание,
  `target_layers = [2, 14, 26, 38, 50]`, short-conv, selector (rank 256, top_k 16).

## Структура проекта

```
src/            # HIP/C++ движок (Этап 2+): model_spec.hpp, comm_b760.hpp, ядра слоёв
tools/          # convert_gguf_to_glim.py (конвертер) + spec/ (GGUF-парсеры)
tests/          # bench_event_b760.cpp (проверенный AllReduce-транспорт)
docs/spec/      # SPEC_REPORT.md + таблицы тензоров (main_model / dflash .gguf.json)
CONTEXT_ANCHOR.md  # MASTER ANCHOR: цель, стенд, замеры, спецификации, дорожная карта
```

## Окружение

- Контейнеры Podman: `ghcr.io/g0ldd1/ruby-gfx906:2.2.0` (ROCm 7.14, `hipcc --offload-arch=gfx906`)
- **Безопасность:** фоново работает `ruby-llm` (Qwen4-35B-A3B) — его не останавливать;
  тестовые запуски — всегда с `timeout 30s`.

Статус: Этап 1 завершён, **текущий — Этап 2** (заголовки `src/` + конвертер `tools/`).
Подробности — `CONTEXT_ANCHOR.md` §5.
