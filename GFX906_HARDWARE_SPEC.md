# AMD Instinct MI50 (gfx906) Hardware Specification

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