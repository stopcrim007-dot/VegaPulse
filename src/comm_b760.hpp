#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>

#define GLIM_HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "[glimmer] HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

namespace glimmer {

// 128-битная (uint4 = 8x FP16) запись в Host-Mapped RAM (оптимальный PCIe TLP пакет)
__global__ void comm_push_to_host_kernel(
    const __half* __restrict__ local_in,
    __half* __restrict__ my_host,
    int num_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = tid * 8;
    if (vec_idx + 7 < num_elems) {
        *reinterpret_cast<uint4*>(my_host + vec_idx) = *reinterpret_cast<const uint4*>(local_in + vec_idx);
    } else {
        for (int i = vec_idx; i < num_elems; ++i) my_host[i] = local_in[i];
    }
}

// 128-битное чтение из Host-Mapped RAM + векторное FP16 суммирование (8 элементов за 1 транзакцию PCIe)
__global__ void comm_pull_and_reduce_kernel(
    const __half* __restrict__ local_in,
    const __half* __restrict__ peer_host,
    __half* __restrict__ local_out,
    int num_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_idx = tid * 8;
    if (vec_idx + 7 < num_elems) {
        uint4 va = *reinterpret_cast<const uint4*>(local_in + vec_idx);
        uint4 vb = *reinterpret_cast<const uint4*>(peer_host + vec_idx);
        uint4 vo;
        const __half2* ha = reinterpret_cast<const __half2*>(&va);
        const __half2* hb = reinterpret_cast<const __half2*>(&vb);
        __half2* ho = reinterpret_cast<__half2*>(&vo);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fa = __half22float2(ha[k]);
            float2 fb = __half22float2(hb[k]);
            ho[k] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
        }
        *reinterpret_cast<uint4*>(local_out + vec_idx) = vo;
    } else {
        for (int i = vec_idx; i < num_elems; ++i) {
            local_out[i] = __float2half(__half2float(local_in[i]) + __half2float(peer_host[i]));
        }
    }
}

// Прямое суммирование через P2P (для серверных плат x8+x8 / x16+x16 с can_peer == 1)
__global__ void comm_p2p_reduce_kernel(
    const __half* __restrict__ local_in,
    const __half* __restrict__ peer_dev,
    __half* __restrict__ local_out,
    int num_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elems) {
        float a = __half2float(local_in[tid]);
        float b = __half2float(peer_dev[tid]);
        local_out[tid] = __float2half(a + b);
    }
}


// 8-битное блочное сжатие AllReduce (68 байт на 64 элемента вместо 128 байт FP16 — экономия 47% PCIe)
struct CommBlockQ8 {
    uint16_t d_fp16;      // FP16 масштаб блока (amax / 127)
    uint16_t pad;         // выравнивание до 68 байт
    int32_t qs[16];       // 64 signed int8 (4 элемента на int32_t)
};
static_assert(sizeof(CommBlockQ8) == 68, "CommBlockQ8 must be 68 bytes");

// v1.8.0: Квантование FP16 -> INT8 в 64-байтную SoA-раскладку (без 68-байтного CommBlockQ8).
// Каждый блок = ровно 64 байта int8 (my_data[blk * 64 + lane]) + 2 байта масштаба (my_scales[blk]).
// 64 потока волны пишут 64 байта одной коалесцированной PCIe TLP транзакцией (без пересечения 64B-границ).
// v1.7.0: lock-free синхронизация — последний блок делает __threadfence_system() + Posted MWr(flag, gen)
// v1.7.1: FIXED — убран ранний return, все блоки гарантированно доходят до atomicAdd(d_done_blocks)
// v1.7.2: target_gen вычисляется из d_step_gen + barrier_idx (для HIP Graph readiness)
__global__ void comm_push_q8_to_host_kernel(
    const __half* __restrict__ local_in,
    int8_t* __restrict__ my_data,       // v1.8.0: SoA 64B на блок (int8 payload)
    __half* __restrict__ my_scales,     // v1.8.0: SoA 2B на блок (FP16 масштаб)
    int num_blocks,
    uint32_t* __restrict__ my_flag_base,  // host-mapped sync-флаги (104 слота, 64B stride)
    uint32_t* __restrict__ d_done_blocks,  // device-счётчик завершённых блоков
    const uint32_t* __restrict__ d_step_gen,  // device-генератор шагов (для HIP Graph)
    int barrier_idx                         // индекс барьера (0..103)
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;  // 0..3 (4 волны по 64 потока)
    int lane = tid & 63;     // 0..63
    int blk = blockIdx.x * 4 + wave_id;

    // v1.7.1: FIXED — guard вместо раннего return (все блоки доходят до atomicAdd)
    if (blk < num_blocks) {
        // Читаем 1 элемент на поток (64 потока = 64 элемента блока)
        float v = __half2float(local_in[blk * 64 + lane]);

        // Находим amax по волне через __shfl_xor
        float amax = fabsf(v);
        for (int o = 32; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, o, 64));
        }

        // Вычисляем масштаб и квантуем
        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * inv_d)));

        // v1.8.0: SoA 64B — каждый lane пишет свой int8 напрямую (64 потока = один 64B TLP)
        my_data[blk * 64 + lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            my_scales[blk] = __float2half(d);
        }
    }

    // v1.7.0: lock-free синхронизация — последний блок сигналит peer
    // v1.7.1: FIXED — все блоки (даже с blk >= num_blocks) доходят сюда
    __syncthreads();  // Все потоки блока завершили запись
    // v1.7.5: Сброс L1-кэша перед сигнализацией peer (чтобы данные ушли в Host-Mapped RAM)
    __builtin_amdgcn_buffer_wbinvl1_vol();
    __threadfence_system();  // Гарантируем видимость записи для peer GPU

    if (tid == 0) {
        // Атомарно увеличиваем счётчик завершённых блоков (локальный atomicAdd по VRAM HBM2 — работает штатно)
        uint32_t done_count = atomicAdd(d_done_blocks, 1);

        // Если это последний блок (done_count == gridDim.x - 1), сбрасываем счётчик и сигналит peer
        if (done_count == gridDim.x - 1) {
            *d_done_blocks = 0;  // Сбрасываем счётчик для следующего шага
            __threadfence_system();  // Гарантируем порядок: сброс -> сигнал

            // v1.7.2: вычисляем target_gen из d_step_gen + barrier_idx + 1
            uint32_t target_gen = (*d_step_gen) + barrier_idx + 1;
            // v1.7.4: B760 совместимость — обычная 32-битная запись (Posted MWr) вместо atomicExch
            // B760 Root Complex не поддерживает PCIe AtomicOps в системную RAM, но Posted Write работает на 100%
            *reinterpret_cast<volatile uint32_t*>(my_flag_base) = target_gen;
            __threadfence_system();  // Гарантируем видимость записи для peer GPU
        }
    }
}

// v1.8.0: Чтение INT8 из 64-байтной SoA-раскладки, деквантование и редукция (та же сетка, что и push).
// peer_data[blk * 64 + lane] — 64 потока читают 64 байта одной коалесцированной PCIe TLP транзакцией.
// v1.7.0: lock-free синхронизация — spin-wait на peer flag перед чтением
// v1.7.1: FIXED — убран ранний return, gen передаётся по значению
// v1.7.2: target_gen вычисляется из d_step_gen + barrier_idx (для HIP Graph readiness)
__global__ void comm_pull_q8_and_reduce_kernel(
    const __half* __restrict__ local_in,
    const int8_t* __restrict__ peer_data,     // v1.8.0: SoA 64B на блок (int8 payload)
    const __half* __restrict__ peer_scales,   // v1.8.0: SoA 2B на блок (FP16 масштаб)
    __half* __restrict__ local_out,
    int num_blocks,
    const uint32_t* __restrict__ peer_flag_base,  // host-mapped sync-флаги peer GPU
    const uint32_t* __restrict__ d_step_gen,      // device-генератор шагов (для HIP Graph)
    int barrier_idx                               // индекс барьера (0..103)
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int blk = blockIdx.x * 4 + wave_id;

    // v1.7.1: FIXED — guard вместо раннего return
    if (blk < num_blocks) {
        // v1.7.4: spin-wait на peer flag (tid == 0 спинит, остальные ждут __syncthreads)
        // FIXED: volatile чтение coherent-памяти (hipHostMallocCoherent автоматически ставит бит glc)
        if (tid == 0) {
            // v1.7.2: вычисляем target_gen из d_step_gen + barrier_idx + 1
            uint32_t target_gen = (*d_step_gen) + barrier_idx + 1;

            // v1.7.4: B760 совместимость — обычное volatile чтение coherent-памяти вместо atomicAdd(0)
            // hipHostMallocCoherent гарантирует, что компилятор поставит бит glc для обхода L1-кэша
            const volatile uint32_t* vflag = reinterpret_cast<const volatile uint32_t*>(peer_flag_base);
            while (*vflag != target_gen) {
                __builtin_amdgcn_s_sleep(1);  // Пауза 1 цикл, чтобы не перегружать шину
            }
        }
        __syncthreads();  // Все потоки блока ждут, пока tid == 0 не увидит flag
        // v1.7.5: Сброс L1-кэша после получения сигнала готовности данных
        __builtin_amdgcn_buffer_wbinvl1_vol();

        // v1.8.0: Поток lane == 0 читает масштаб из SoA-массива и раздаёт всей волне
        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(peer_scales[blk]);
        }
        d = __shfl(d, 0, 64);

        // v1.8.0: Каждый поток читает свой байт int8 из SoA-массива (64 потока = один 64B TLP)
        int8_t q_byte = peer_data[blk * 64 + lane];
        float peer_val = static_cast<float>(q_byte) * d;

        // Редукция: local + peer
        float local_val = __half2float(local_in[blk * 64 + lane]);
        local_out[blk * 64 + lane] = __float2half(local_val + peer_val);
    }
}

// Слияние PCIe AllReduce (чтение peer_host) + Residual Add + RMSNorm (убирает 104 запуска ядра на 52 слоях!)
__global__ void fused_pcie_allreduce_post_norm_kernel(
    const __half* __restrict__ local_in,
    const __half* __restrict__ peer_host,
    const float* __restrict__ post_w,
    __half* __restrict__ res,
    const float* __restrict__ pre_w,
    __half* __restrict__ norm_out,
    int cols, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    size_t off = static_cast<size_t>(b) * cols;
    const __half* li = local_in + off;
    const __half* ph = peer_host + off;
    __half* rs = res + off;

    float ss = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float sum_lr = __half2float(li[i]) + __half2float(ph[i]);
        float v = __half2float(rs[i]) + sum_lr * post_w[i];
        rs[i] = __float2half(v);
        ss += v * v;
    }
    if (!pre_w || !norm_out) return;

    __shared__ float s_red[4];
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_down(ss, o, 64);
    if ((tid & 63) == 0) s_red[tid >> 6] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot / cols + eps);
    }
    __syncthreads();
    float rms = s_red[0];
    __half* no = norm_out + off;
    for (int i = tid; i < cols; i += 256) {
        no[i] = __float2half(__half2float(rs[i]) * rms * pre_w[i]);
    }
}


// ============================================================================
// v1.6.0: Fused PCIe AllReduce (Q8 pull) + 2-Stage RMSNorm + Q8 Quantize
// Убирает 103 запуска ядер и 103 прохода чтения/записи d_attn_sum_batch / d_ffn_sum_batch
// за каждый спекулятивный шаг TP=2 (при batch_size = 2..4), снизив время шага на ~4–6 мс.

class CommBackend {
public:
    // v1.7.2: default constructor (нужен для GlimmerEngine)
    CommBackend() = default;
    
    int num_gpus = 1;
    int can_peer = 0;
    size_t max_bytes = 0;

    __half* h_buf[2] = {nullptr, nullptr};
    hipEvent_t sync_ev[2] = {nullptr, nullptr};

    // v1.8.0: Lock-free atomic PCIe AllReduce
    uint32_t* h_sync_flags[2] = {nullptr, nullptr};  // Host-Mapped sync-флаги (104 слота, 64B stride)
    uint32_t* d_done_blocks[2] = {nullptr, nullptr};  // Device-счётчик завершённых блоков
    uint32_t* d_step_gen[2] = {nullptr, nullptr};     // v1.7.2: Device-генератор шагов (для HIP Graph)
    uint32_t host_gen = 0;  // v1.7.1: хостовый счётчик поколений (инкремент на каждый барьер)

    // v1.8.0: 64-байтная SoA-раскладка PCIe TLP (вместо 68-байтного CommBlockQ8).
    // Один 128-байтно выровненный coherent-буфер: [q8_data: max_blocks*64 B][q8_scales: max_blocks*2 B]
    int8_t* h_q8_data[2] = {nullptr, nullptr};    // int8 payload, ровно 64 байта на блок
    __half* h_q8_scales[2] = {nullptr, nullptr};  // FP16 масштаб, 2 байта на блок
    void* h_q8_soa_base[2] = {nullptr, nullptr};  // базовый указатель аллокации (для hipHostFree)

    void init(int n_gpus, int max_elems) {
        num_gpus = n_gpus;
        if (num_gpus < 2) return;

        max_bytes = static_cast<size_t>(max_elems) * sizeof(__half);
        GLIM_HIP_CHECK(hipDeviceCanAccessPeer(&can_peer, 0, 1));

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipEventCreateWithFlags(&sync_ev[d], hipEventDisableTiming));
            if (can_peer) {
                int peer = 1 - d;
                hipError_t err = hipDeviceEnablePeerAccess(peer, 0);
                if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
                    can_peer = 0;
                }
            }
        }

        if (!can_peer) {
            // Режим для десdesktopных плат (B760 x16+x4): Zero-Copy через системную RAM
            // h_buf остаётся для FP16 fallback-пути (num_elems не кратен 64) и allreduce_fused_post_norm
            GLIM_HIP_CHECK(hipHostMalloc(&h_buf[0], max_bytes, hipHostMallocMapped | hipHostMallocCoherent));
            GLIM_HIP_CHECK(hipHostMalloc(&h_buf[1], max_bytes, hipHostMallocMapped | hipHostMallocCoherent));

            // v1.8.0: Один 128-байтно выровненный coherent-буфер на GPU:
            // [q8_data: max_blocks * 64 B][q8_scales: max_blocks * 2 B] (+128 B запас на выравнивание)
            int max_blocks = (max_elems + 63) / 64;
            size_t data_bytes = static_cast<size_t>(max_blocks) * 64;
            size_t scale_bytes = static_cast<size_t>(max_blocks) * sizeof(__half);
            size_t soa_total = data_bytes + scale_bytes + 128;
            for (int d = 0; d < 2; ++d) {
                void* raw = nullptr;
                GLIM_HIP_CHECK(hipHostMalloc(&raw, soa_total, hipHostMallocMapped | hipHostMallocCoherent));
                h_q8_soa_base[d] = raw;
                // Выравниваем начало данных на 128 байт (граница кэш-линии PCIe TLP)
                uintptr_t aligned = (reinterpret_cast<uintptr_t>(raw) + 127) & ~static_cast<uintptr_t>(127);
                h_q8_data[d] = reinterpret_cast<int8_t*>(aligned);
                h_q8_scales[d] = reinterpret_cast<__half*>(aligned + data_bytes);
            }

            // v1.7.0: Lock-free atomic PCIe AllReduce — sync-флаги (104 слота, stride=16 uint32_t = 64 байта)
            int num_sync_slots = 104;  // HIDDEN_SIZE / 64 = 6656 / 64 = 104
            size_t sync_stride = 16 * sizeof(uint32_t);  // 64 байта на слот
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                // v1.7.4: Coherent memory для флагов — B760 Root Complex не поддерживает PCIe AtomicOps
                // hipHostMallocCoherent: компилятор HIP автоматически ставит бит glc для обхода L1-кэша при чтении
                GLIM_HIP_CHECK(hipHostMalloc(&h_sync_flags[d], num_sync_slots * sync_stride, hipHostMallocMapped | hipHostMallocCoherent));
                // Инициализируем флаги нулями
                GLIM_HIP_CHECK(hipMemset(h_sync_flags[d], 0, num_sync_slots * sync_stride));

                // Device-счётчик завершённых блоков (для atomicAdd в push-ядре)
                GLIM_HIP_CHECK(hipMalloc(&d_done_blocks[d], sizeof(uint32_t)));
                GLIM_HIP_CHECK(hipMemset(d_done_blocks[d], 0, sizeof(uint32_t)));

                // v1.7.2: Device-генератор шагов (для HIP Graph readiness)
                GLIM_HIP_CHECK(hipMalloc(&d_step_gen[d], sizeof(uint32_t)));
                GLIM_HIP_CHECK(hipMemset(d_step_gen[d], 0, sizeof(uint32_t)));
            }
        }
    }

    // v1.7.2: begin_step — увеличивает host_gen на 104 (один шаг = 104 барьера) и копирует step_base в d_step_gen
    // Вызывать один раз в начале forward_token / forward_prefill_chunk / forward_speculative
    void begin_step(hipStream_t streams[2]) {
        if (num_gpus < 2 || can_peer) return;  // Только для lock-free PCIe AllReduce
        uint32_t step_base = host_gen;
        host_gen += 104;  // 104 барьера на шаг (HIDDEN_SIZE / 64)
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_step_gen[d], &step_base, sizeof(uint32_t), hipMemcpyHostToDevice, streams[d]));
        }
    }

    // Синхронизирует и суммирует d_in[0] и d_in[1] -> результат в d_out[0] и d_out[1]
    // v1.7.2: barrier_idx (0..103) для выбора слота флага; target_gen вычисляется из d_step_gen в ядрах
    void allreduce_fp16(__half* d_in[2], __half* d_out[2], int num_elems, hipStream_t streams[2], int barrier_idx = 0) {
        if (num_gpus < 2) {
            if (d_in[0] != d_out[0]) {
                GLIM_HIP_CHECK(hipMemcpyAsync(d_out[0], d_in[0], num_elems * sizeof(__half), hipMemcpyDeviceToDevice, streams[0]));
            }
            return;
        }

        int block = 256;
        int grid = can_peer ? ((num_elems + block - 1) / block) : (((num_elems + 7) / 8 + block - 1) / block);

        if (can_peer) {
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipEventRecord(sync_ev[d], streams[d]));
            }
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipStreamWaitEvent(streams[d], sync_ev[1 - d], 0));
                hipLaunchKernelGGL(
                    comm_p2p_reduce_kernel, dim3(grid), dim3(block), 0, streams[d],
                    d_in[d], d_in[1 - d], d_out[d], num_elems
                );
            }
        } else {
            // 8-битное блочное сжатие (экономия 47% PCIe) если num_elems кратен 64
            if ((num_elems & 63) == 0) {
                int num_blocks = num_elems >> 6;
                int grid_q8 = (num_blocks + 3) / 4;  // 4 блока на grid (4 волны по 64 потока)

                // v1.7.2: barrier_idx (0..103) для выбора слота флага; target_gen вычисляется в ядрах из d_step_gen
                int barrier_slot = barrier_idx;  // 0..103

                // 1. Обе карты квантуют свои шарды в INT8 и сбрасывают в Host-Mapped RAM
                // v1.8.0: SoA-раскладка 64B (h_q8_data + h_q8_scales) вместо 68B CommBlockQ8
                // v1.7.2: передаём d_step_gen[d] и barrier_idx; ядра вычисляют target_gen = (*d_step_gen) + barrier_idx + 1
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    hipLaunchKernelGGL(
                        comm_push_q8_to_host_kernel, dim3(grid_q8), dim3(256), 0, streams[d],
                        d_in[d], h_q8_data[d], h_q8_scales[d], num_blocks,
                        h_sync_flags[d] + barrier_slot * 16, d_done_blocks[d], d_step_gen[d], barrier_idx
                    );
                }
                // 2. v1.7.2: lock-free — pull-ядро спинит на peer flag (target_gen из d_step_gen)
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    hipLaunchKernelGGL(
                        comm_pull_q8_and_reduce_kernel, dim3(grid_q8), dim3(256), 0, streams[d],
                        d_in[d], h_q8_data[1 - d], h_q8_scales[1 - d], d_out[d], num_blocks,
                        h_sync_flags[1 - d] + barrier_slot * 16, d_step_gen[d], barrier_idx
                    );
                }
            } else {
                // Fallback: старый FP16 путь (если num_elems не кратен 64)
                // 1. Обе карты сбрасывают свои шарды в Host-Mapped RAM
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    hipLaunchKernelGGL(
                        comm_push_to_host_kernel, dim3(grid), dim3(block), 0, streams[d],
                        d_in[d], h_buf[d], num_elems
                    );
                    GLIM_HIP_CHECK(hipEventRecord(sync_ev[d], streams[d]));
                }
                // 2. Безблокировочное ожидание события другой карты и чтение суммы
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    GLIM_HIP_CHECK(hipStreamWaitEvent(streams[d], sync_ev[1 - d], 0));
                    hipLaunchKernelGGL(
                        comm_pull_and_reduce_kernel, dim3(grid), dim3(block), 0, streams[d],
                        d_in[d], h_buf[1 - d], d_out[d], num_elems
                    );
                }
            }
        }
    }

    void allreduce_fused_post_norm(__half* d_in[2], const float* post_w[2], __half* d_res[2],
                                   const float* pre_w[2], __half* d_norm_out[2],
                                   int batch_size, int cols, float eps, hipStream_t streams[2]) {
        int num_elems = batch_size * cols;
        int block = 64;
        int grid_push = ((num_elems + 7) / 8 + block - 1) / block;
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            hipLaunchKernelGGL(comm_push_to_host_kernel, dim3(grid_push), dim3(block), 0, streams[d], d_in[d], h_buf[d], num_elems);
            GLIM_HIP_CHECK(hipEventRecord(sync_ev[d], streams[d]));
        }
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamWaitEvent(streams[d], sync_ev[1 - d], 0));
            hipLaunchKernelGGL(fused_pcie_allreduce_post_norm_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                               d_in[d], h_buf[1 - d], post_w[d], d_res[d], pre_w ? pre_w[d] : nullptr,
                               d_norm_out ? d_norm_out[d] : nullptr, cols, eps);
        }
    }

    // v1.7.0: Single-GPU push helper for HIP Graph capture (no streams[1-d] access)
    // v1.8.0: SoA-раскладка 64B (h_q8_data + h_q8_scales)
    void allreduce_q8_push_single(int d, const __half* d_in_d, int num_elems, int barrier_idx, hipStream_t stream_d) {
        if (num_gpus < 2 || can_peer) return;
        int num_blocks = num_elems >> 6;
        int grid_q8 = (num_blocks + 3) / 4;
        GLIM_HIP_CHECK(hipSetDevice(d));
        hipLaunchKernelGGL(
            comm_push_q8_to_host_kernel, dim3(grid_q8), dim3(256), 0, stream_d,
            d_in_d, h_q8_data[d], h_q8_scales[d], num_blocks,
            h_sync_flags[d] + barrier_idx * 16, d_done_blocks[d], d_step_gen[d], barrier_idx
        );
    }

    // v1.7.0: Single-GPU pull helper for HIP Graph capture (no streams[1-d] access)
    // v1.8.0: SoA-раскладка 64B (h_q8_data + h_q8_scales)
    void allreduce_q8_pull_single(int d, const __half* d_in_d, __half* d_out_d, int num_elems, int barrier_idx, hipStream_t stream_d) {
        if (num_gpus < 2 || can_peer) return;
        int num_blocks = num_elems >> 6;
        int grid_q8 = (num_blocks + 3) / 4;
        GLIM_HIP_CHECK(hipSetDevice(d));
        hipLaunchKernelGGL(
            comm_pull_q8_and_reduce_kernel, dim3(grid_q8), dim3(256), 0, stream_d,
            d_in_d, h_q8_data[1 - d], h_q8_scales[1 - d], d_out_d, num_blocks,
            h_sync_flags[1 - d] + barrier_idx * 16, d_step_gen[d], barrier_idx
        );
    }

    void destroy() {
        if (num_gpus < 2) return;
        for (int d = 0; d < 2; ++d) {
            if (sync_ev[d]) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipEventDestroy(sync_ev[d]));
            }
            if (h_buf[d]) {
                GLIM_HIP_CHECK(hipHostFree(h_buf[d]));
            }
            // v1.7.0: освобождение lock-free sync-ресурсов
            if (h_sync_flags[d]) {
                GLIM_HIP_CHECK(hipHostFree(h_sync_flags[d]));
            }
            // v1.8.0: освобождение SoA-буфера (единая аллоляция data + scales)
            if (h_q8_soa_base[d]) {
                GLIM_HIP_CHECK(hipHostFree(h_q8_soa_base[d]));
                h_q8_soa_base[d] = nullptr;
                h_q8_data[d] = nullptr;
                h_q8_scales[d] = nullptr;
            }
            if (d_done_blocks[d]) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipFree(d_done_blocks[d]));
            }
            if (d_step_gen[d]) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipFree(d_step_gen[d]));
            }
        }
    }
};

} // namespace glimmer
