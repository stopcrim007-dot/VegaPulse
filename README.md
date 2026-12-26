# VegaPulse

*formerly glimmer-gfx906 · Custom C++20/HIP Inference Engine for AMD Vega 20 / gfx906*

**English** · **Русский**

> Custom C++20 / HIP inference engine written from scratch for **AMD Vega 20 (`gfx906` — Radeon Pro VII / Instinct MI50)** with native **Tensor Parallelism (`TP=2`)**, **Pipeline Parallelism (`PP=2`)**, and **DFlash-2 Speculative Decoding** over consumer PCIe x4/x8 (without XGMI/NVLink).

Built in the paradigm of **AI-assisted systems engineering**: strict architectural invariants, bare-metal HBM2 bandwidth profiling, custom `wave64` register-only kernels, and reproducible benchmarks on real hardware.

---

### 🚀 Key Engineering Highlights & Architecture

* **Zero-LDS 2-Row High-Occupancy `sdot4` GEMM (`257.7 GB/s`):** eliminates shared-memory (`LDS`) bank conflicts and `__syncthreads()` barriers by keeping 2 weight rows × 4 activations in wave64 VGPRs (`__builtin_amdgcn_sdot4`).
* **Split Decode / Prefill Kernel Dispatch (`dec4` vs `pf8`):**
  * **Decode (`batch <= 4`):** 8-VGPR `2-Row sdot4` maximizes SIMD wave occupancy (`22.13 ms/tok`).
  * **Batched Prefill (`chunk = 64`):** 2D-grid `sdot4` with local VRAM embedding lookup (`embed_lookup_rmsnorm_kernel`) reaches **`138.96 tok/s`** (`4.0×` faster than token-by-token prefill).
* **Asymmetric DFlash-2 Speculative Decoding (`6 -> 4` Window):** runs the 5-layer bidirectional `DFlash-2` drafter over an `active_block = 6` context window (`avg 2.46 tok/step`) while verifying `3` draft tokens (`batch = 4`) in the 52-layer model. Zero-PCIe VRAM pipeline keeps `target_feats`, `anchor_embd`, and `block_norm` in `GPU0` HBM2.
* **Custom Consumer-Board PCIe `AllReduce` (`comm_b760.hpp`):** overcomes disabled P2P (`can_peer == 0`) on B760/consumer chipsets via pinned host buffers and `wave64` grid sizing (`64` threads/block across all `64` CUs).
* **Hybrid KV-Cache (`Global + SWA`):** interleaved Global Attention (`32K` context) and Sliding Window Attention (`2048` slots) with instant speculative rollback.

---

### 📊 Reproducible Benchmarks (Dual AMD Radeon Pro VII, `gfx906`, 32 GB HBM2)

| Mode / Workload | Baseline (`v0.1`) | Current Release | Speedup / Notes |
| :--- | :---: | :---: | :--- |
| **Decode (`TP=2` + DFlash-2 `--spec`, 128 tok)** | `19.25 tok/s` | **`45.19 tok/s`** (`22.13 ms/tok`) | **+134.8%** (**+19.2%** faster than `llama.cpp` @ `37.9 tok/s`) |
| **Prompt Prefill (`TP=2`, 1024 tok)** | `~35.00 tok/s` | **`138.96 tok/s`** (`7.36 s`) | **+297.0%** (**4.0×** faster via 64-tok 2D `sdot4` + VRAM lookup) |
| **Decode (`PP=2` + DFlash-2 `--pp --spec`, 128 tok)** | `8.04 tok/s` | **`28.27 tok/s`** (`35.37 ms/tok`) | **+251.6%** (**3.5×** faster pipeline-parallel execution) |

---

### 🛠 Build & Run (Podman / ROCm)

```bash
# Build inside ROCm container targeting gfx906
podman run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  -v ~/glimmer-gfx906:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.0 \
  bash -c "mkdir -p /work/build && cd /work/build && cmake .. && make -j\$(nproc) vegapulse-cli"

# Run TP=2 + DFlash-2 Speculative Decode (45.19 tok/s)
podman run --rm --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  -v ~/glimmer-gfx906:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.0 \
  /work/build/vegapulse-cli --weights /work/weights --prompt /work/weights/test_prompt.bin --tokens 128 --spec
```

---

### Русский

> Кастомный C++20 / HIP движок инференса, написанный с нуля для **AMD Vega 20 (`gfx906` — Radeon Pro VII / Instinct MI50)** с нативным **Tensor Parallelism (`TP=2`)**, **Pipeline Parallelism (`PP=2`)** и спекулятивным декодированием **DFlash-2** на обычных материнских платах PCIe x4/x8 (без XGMI/NVLink).

Проект создан в парадигме **AI-assisted systems engineering**: жёсткие архитектурные инварианты, низкоуровневое профилирование пропускной способности HBM2, регистровые `wave64` ядра без `LDS` и воспроизводимые замеры на реальном железе.

---

### 🚀 Ключевые инженерные решения и архитектура

* **Регистровый 2-Row High-Occupancy `sdot4` GEMM без `LDS` (`257.7 ГБ/с`):** полный отказ от разделяемой памяти (`LDS`) и барьеров `__syncthreads()` за счёт удержания 2 строк весов × 4 активаций в VGPR-регистрах волны `wave64` (`__builtin_amdgcn_sdot4`).
* **Раздельная диспетчеризация ядер для Decode и Prefill (`dec4` и `pf8`):**
  * **Decode (`batch <= 4`):** компактное 8-регистровое ядро `2-Row sdot4` максимизирует occupancy волн на SIMD (`22.13 мс/ток`).
  * **Пакетный Prefill (`chunk = 64`):** 2D-грид `sdot4` с локальным поиском эмбеддингов прямо в VRAM (`embed_lookup_rmsnorm_kernel`) выходит на **`138.96 tok/s`** (в **4.0 раза** быстрее по-токенного префилла).
* **Асимметричное окно спекуляции DFlash-2 (`6 -> 4`):** 5-слойный двунаправленный драфтер `DFlash-2` работает на окне `active_block = 6` (`avg 2.46 tok/step`), тогда как 52-слойный верификатор и `LM Head` проверяют только `3` черновых токена (`batch = 4`). Zero-PCIe конвейер удерживает `target_feats`, `anchor_embd` и `block_norm` в HBM2 `GPU0`.
* **Кастомный PCIe `AllReduce` для десктопных чипсетов (`comm_b760.hpp`):** обходит отсутствие аппаратного P2P (`can_peer == 0`) на чипсетах B760 через pinned host-буферы и размерность блока `wave64` (`64` потока под все `64` CU карты).
* **Гибридный KV-кэш (`Global + SWA`):** чередующиеся слои Global Attention (`32K` контекст) и Sliding Window Attention (`2048` слотов) с мгновенным откатом (`rollback`).

---

### 📊 Воспроизводимые бенчмарки (2× AMD Radeon Pro VII, `gfx906`, 32 ГБ HBM2)

| Режим / Нагрузка | Базовая версия (`v0.1`) | Текущий релиз | Ускорение / Примечание |
| :--- | :---: | :---: | :--- |
| **Генерация (`TP=2` + DFlash-2 `--spec`, 128 tok)** | `19.25 tok/s` | **`45.19 tok/s`** (`22.13 мс/ток`) | **+134.8%** (**+19.2%** быстрее `llama.cpp` @ `37.9 tok/s`) |
| **Чтение промпта (`Prefill`, `TP=2`, 1024 tok)** | `~35.00 tok/s` | **`138.96 tok/s`** (`7.36 сек`) | **+297.0%** (**4.0×** быстрее за счёт 64-tok 2D `sdot4` + VRAM lookup) |
| **Генерация (`PP=2` + DFlash-2 `--pp --spec`, 128 tok)** | `8.04 tok/s` | **`28.27 tok/s`** (`35.37 мс/ток`) | **+251.6%** (**3.5×** быстрее в режиме Pipeline Parallel) |

---

### 🛠 Сборка и запуск (Podman / ROCm)

```bash
# Запуск OpenAI-совместимого HTTP-сервера в фоне
podman run -d --name vegapulse-srv --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined -p 8080:8080 \
  -v ~/glimmer-gfx906:/work:Z ghcr.io/g0ldd1/ruby-gfx906:2.2.0 \
  /work/build/vegapulse-cli --weights /work/weights --serve 8080 --spec
```

---

### 📬 Contacts / Контакты
* **Author:** [stopcrim007-dot](https://github.com)
* **Live Station Telemetry & R&D Inquiries:** `@aurora_devbot`
