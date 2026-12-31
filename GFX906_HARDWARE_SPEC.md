# AMD Instinct MI50 (gfx906) Hardware Specification

> **Текущий статус движка: VegaPulse v0.85** (31.12.2026). Актуальный проверенный релиз — **v0.85** (стандартизованная линейка 0.x с шагом 0.05; маппинг наследия: v3.5.1→v0.85, v3.5.0→v0.80, v3.4.8→v0.75, v3.4.7→v0.70, v3.4.6→v0.65, v3.4.5→v0.60, v3.4.4→v0.55, v3.4.3→v0.50, v3.4.2→v0.45, v3.4.1→v0.40, v3.4.0→v0.35, v3.3.0→v0.30, v3.2.1→v0.25, v3.2.0→v0.20; релизы v3.1.x и старше сохраняют исторические номера). Ключевые изменения исторической линейки v1.8.0 → v3.0.0:
> - **v1.8.0:** SoA 64B PCIe TLP layout (`uint4`) для Lock-Free Coherent B760 AllReduce — 16 потоков волны пишут 16B за одну PCIe TLP транзакцию.
> - **v1.8.5:** Zero-CPU Top-16 (Host-Mapped Coherent buffers) + одноплатный HIP Graph на GPU0 для DFlash-2 drafter.
> - **v1.9.0:** 16-token register-tiled Prefill GEMM (`gemm_q4_q8_1row_pf16_kernel`) — каждая волна wave64 обрабатывает 1 строку W × 16 токенов (M=16), weight reuse 16×, прямое чтение BlockQ4W64 без FP16 декванта.
> - **v1.9.5:** Full-Wave64 2-slot-per-wave Split-K attention (потоки 0–31: слот t, 32–63: слот t+1, merge через `__shfl_xor(…, 32, 64)`) + адаптивный `p_min` DFlash (0.10 при pos > 2048, иначе 0.05).
> - **v2.0.0:** 2-row 16-token Prefill GEMM (`gemm_q4_q8_2row_pf16_kernel`, 59 VGPR, 0 spill) — удвоение пропускной способности Prefill; 1-барьерный GPU Lattice Walk (`dflash_lattice_walk_kernel`, с 85 до 10 барьеров, 8× сокращение синхронизаций); защита от `-1e30f - (-1e30f)` в Split-K merge.
> - **v2.0.1:** Возврат на `2row_pf8` (128.53 tok/s @ 4K) — `2row_pf16` (59 VGPR) проиграл из-за падения wave occupancy; фиксированный `p_min = 0.05f` для полной глубины спекуляции.
> - **v2.0.2:** A/B тест на 5146 токенах кода: `sdot4 Split-K` быстрее однопроходного `char2` на +14% (22.70 vs 19.93 tok/s) — порог `seq_max <= 2048`; `2row_pf8` (127.8 tok/s) лучше rocBLAS FP16 в TP=2 без P2P — многократный деквант Q4 -> FP16 даёт те же ~127 tok/s при большем расходе памяти. Пик **55.72–56.04 tok/s** на коротком контексте.
> - **v2.1.5:** `dflash_softcap_post = after_correction` (как в llama-muse): `LOGIT_SCALE` применяется к логитам до Top-16 (`apply_logit_scale_kernel`, scale-only), а `LOGIT_SOFTCAP*tanh(x/LOGIT_SOFTCAP)` — ПОСЛЕ прибавления `dot(prev, next)` внутри решётки (`dflash_lattice_walk_kernel` + CPU fallback в `DFlashDrafter::draft_block`); пороги TP=2 зафиксированы (`sdot4 Split-K` при `seq_max <= 2048`, `2row_pf8` при `count >= 2`). *Частично откачено в v2.3.0 (см. ниже).*
> - **v2.2.0:** спекулятивное декодирование `DFlash-2` в режиме `PP=2` (`--pp --spec`): hidden taps `{2,14}` (GPU0) + `{26,38,50}` (GPU1), Top-16 unary-логиты на GPU1 (полная LM-голова `[202048, 6656]` без шардирования), драфтер на GPU0; одноплатные position-independent HIP Graph `g_pp0_spec4_exec` / `g_pp1_spec4_exec` (ptr-ядра `qk_norm_rope_kv_batch_ptr_kernel` / `gated_attn_batch_f16_ptr_kernel`, batch=4, pos <= 2048) — единственная копия активаций GPU0 -> GPU1 между графами; `dflash_softcap_post` распространён на путь PP.
> - **v2.3.0:** возврат `before_correction` (`dflash_softcap_post = false` по умолчанию) — полный `LOGIT_SCALE` + tanh-softcap до Top-16 (2.61–2.84 tok/step, 56+ tok/s на Muse-Glimmer-1.5-30B); сквозной `INT8` в `PP=2` — `fused_post_res_pre_norm_q8_kernel` (post_norm + residual + следующий attn_norm + Q8 одним ядром) на всех 52 слоях, убирает +104 запуска rmsnorm/quantize на шаг при batch 2..4; встроенный `Argmax` в LM Head (`gemm_q4_q8_2row_argmax_kernel`, grid_lm = 25256 + `verifier_top1_stage2_kernel`, batch <= 4) — нет записи 202048×batch логитов и Top-16 (Top-1 инвариантен к монотонным преобразованиям); `launch_pp_gated_attn` — диспетчеризация `sdot4 Split-K` attention на длинном контексте `PP=2` (seq_max > 2048); динамический сплит слоёв `split_layer` из заголовка `pp_shard0.glim` (`--split-at 23` → 23/29); детерминированный memset `d_pos_pp` + копия позиции до захвата HIP Graph; `ggml_tensor_bytes` в `gguf2glim.cpp` (точный размер GGUF-тензоров вместо `num_elements * 4`); удалён мёртвый блок `if (r < 16)` в `dflash_lattice_walk_kernel`.
> - **v2.4.0:** GPU-native PP=2 Prefill (`embed_lookup_rmsnorm_kernel` на GPU0 вместо 256×D2H + CPU-norm на чанк), Zero-CPU DFlash в PP=2 (`merge_hidden_snaps_dev0` — strided `hipMemcpy2D` слоты {26,38,50} с GPU1 прямо в `d_hidden_snap[0]`), окно batch=8 (`--max-draft 7`, одноплатные HIP Graph `g_pp0/g_pp1_spec_exec[9]`), фикс `gguf2glim` (F32 для 1D/3D тензоров драфтера, полный 256-элементный Q6_K).
> - **v3.0.0:** перенос оптимизаций ik_llama.cpp в путь TP=2 — `gated_attn_splitk_uint2_stage1_kernel` (Full-Wave64 FP32 Q × uint2 Q8_0 K/V Split-K при seq_max > 2048; 4 подгруппы по 16 lane, 4 KV-слота на волну за итерацию 64-битными транзакциями; 50 VGPR, 0 spill) и `gemm_q4_q8_mmq_32x32_kernel` (bank-conflict-free 32×32 LDS MMQ sdot4 для Prefill count >= 32; padding +1 слово на строку, микротайл 2×2, `#pragma unroll 2`; 56 VGPR, 0 spill). Замеры (владелец, 2× MI50, 100% точность): 4K Prefill 132.43 tok/s (с 127.84), 8K Prefill 114.29 tok/s (с 109.77), Decode 27.61 / 25.02 tok/s, сбой на 8K устранён.

## Архитектура

- **CU (Compute Units):** 64
- **Wavefront:** 64 потока (wave64)
- **LDS (Local Data Share):** 64 KB на CU
- **VRAM:** 16 GB HBM2
- **PCIe:** Gen3 x16 (host-mapped RAM для zero-copy)
- **P2P:** недоступен на десктопных платформах (B760 x16+x4)

## Ключевые особенности gfx906

### SIMD и регистры
- **VGPR:** 256 на CU (по 4 на поток в wave64)
- **SGPR:** 102 на CU
- **sdot4:** 4×int8 → int32 dot-product за 1 цикл (основа Q4/Q8 GEMM)
- **DPP (Data Parallel Primitives):** cross-lane shuffle без LDS (шаги 1, 2, 4, 8)

### Память
- **HBM2 bandwidth:** ~500 GB/s (теоретический)
- **PCIe host-mapped:** ~12 GB/s на направление (Gen3 x16)
- **LDS bandwidth:** ~1 TB/s на CU

### Оптимизации под gfx906
- **wave64 reductions:** `__shfl_xor` / `__shfl_down` с width=64 (не wave32!)
- **Q8_W64 packing:** 64 int8 в 16 int32_t (`qs[16]`), 4 элемента на int32
- **BlockQ4W64:** 36 байт на 64 элемента (4-bit nibble packing)
- **CommBlockQ8:** 68 байт на 64 элемента (2B scale + 64B int8 + 2B pad)

## Ограничения и антипаттерны

1. **4-блочный grid:** оставляет 60 из 64 CU пустыми → использовать 104-блочный grid для PCIe AllReduce
2. **GQA head-grouping без Split-K:** простой 48 из 64 CU на коротком контексте
3. **Тайловый FlashAttention Prefill:** барьеры `__syncthreads()` и простой половины потоков
4. **HIP Graph cross-device replay:** нерабочий на ROCm 6.0 (Memory Fault)
5. **D2D hipMemcpyAsync внутри graph capture:** возвращает `invalid argument` → использовать kernel-копии

## Редукции на gfx906 (ROCm 6.0)

### Стандартная редукция wave64
На ROCm 6.0 / gfx906 для редукции по wave64 использовать **стандартный `__shfl_down(..., 64)`**:
```cpp
__device__ __forceinline__ float wave64_sum(float val) {
    for (int o = 32; o > 0; o >>= 1) val += __shfl_down(val, o, 64);
    return val;
}
```

### Запрещено: DPP row_shr для GEMM
**`__builtin_amdgcn_update_dpp` с `row_shr` (0x111, 0x112, 0x114, 0x118) для редукции GEMM на ROCm 6.0 искажает dot-product** — модель выдаёт повторяющиеся токены из-за потери точности. Использовать только стандартный `__shfl_down(..., 64)`.

Подтверждено: коммит `b3ee951` (возврат к `__shfl_down` после деградации точности в `13b5d64`).

## Шина PCIe B760 и HIP Graphs

### Lock-Free Coherent AllReduce (проверенная схема)
Для lock-free AllReduce на чипсете Intel B760 использовать:

1. **Выделение памяти:**
   ```cpp
   hipHostMalloc(&buf, size, hipHostMallocMapped | hipHostMallocCoherent);
   ```
   **НЕ использовать `hipHostMallocNonCoherent`** — без драйверных событий ROCm 6.0 не инвалидирует L2/L1-кэш читающей карты, второй GPU читает старые данные (мусорные токены).

2. **Синхронизация через Posted MWr:**
   ```cpp
   // Писатель (после __threadfence_system()):
   *reinterpret_cast<volatile uint32_t*>(flag) = target_gen;
   __threadfence_system();
   
   // Чисыватель (volatile чтение coherent-памяти):
   const volatile uint32_t* vflag = reinterpret_cast<const volatile uint32_t*>(flag);
   while (*vflag != target_gen) { __builtin_amdgcn_s_sleep(1); }
   ```
   **НЕ использовать `atomicAdd` / `atomicExch` по системной RAM** — Root Complex B760 не поддерживает `PCIe AtomicOp` транзакции в системную RAM, вызывает мгновенный аппаратный `GPU hang`.

3. **Инвалидация L1-кэша:**
   ```cpp
   __builtin_amdgcn_buffer_wbinvl1_vol();  // перед/после поллинга
   ```

Подтверждено: `55.62 tok/s`, 100% точность (коммит `c12a51b`).

### HIP Graphs на ROCm 6.0
- **52-слойные HIP Graphs с PCIe spin-wait внутри графа замедляют шаг** с 46.0 мс до ~73 мс из-за планирования AQL-очередей при межкарточном поллинге.
- **Одноплатные HIP Graphs** использовать только для одиночного `GPU0` драфтера `DFlash-2` (без межкарточной синхронизации).
- **Cross-device graph replay** нерабочий на ROCm 6.0 (Memory Fault при `hipGraphLaunch`).

Подтверждено: коммит `b3ee951` (отключение 52-слойных графов, возврат к прямому запуску ядер).

## Подтверждённые скорости (v1.6.0, 2× MI50 TP=2)

- **Короткий промпт (17 tok):** 56.5 tok/s (2.84 tok/step)
- **Длинный контекст (4K):** 33.21 tok/s (2.61 tok/step, sdot4 Split-K)
- **Prefill (1K):** 141.8 tok/s (8-волновой char2 Flash-Decoding)
- **Спекулятивный шаг:** 46.1 мс (104-блочный AllReduce + fused norm)

## Конфигурация стенда

- **Материнская плата:** MSI PRO B760-P DDR4 II
- **CPU:** Intel i7-13700HX (16 threads)
- **RAM:** 64 GB DDR4-2400
- **GPU:** 2× AMD Instinct MI50 16GB (flashed BIOS, 190W cap)
- **ROCm:** 6.0 (контейнер `ghcr.io/g0ldd1/ruby-gfx906:2.2.2`)
- **P2P:** недоступен (can_peer == 0)

---

**Примечание:** этот документ фиксирует проверенные факты об оборудовании и программной платформе gfx906 для оптимизации VegaPulse. Все замеры выполнены на стенде 2× MI50 TP=2 с DFlash-2 драфтером.