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

// Квантование FP16 -> INT8 и запись в Host-Mapped RAM (4 волны по 64 потока на блок, 0 байт LDS)
// v1.7.0: lock-free синхронизация — последний блок делает __threadfence_system() + atomicExch(flag, gen)
// v1.7.1: FIXED — убран ранний return, все блоки гарантированно доходят до atomicAdd(d_done_blocks)
__global__ void comm_push_q8_to_host_kernel(
    const __half* __restrict__ local_in,
    CommBlockQ8* __restrict__ my_host,
    int num_blocks,
    uint32_t* __restrict__ my_flag_base,  // v1.7.0: host-mapped sync-флаги (104 слота, 64B stride)
    uint32_t* __restrict__ d_done_blocks,  // v1.7.0: device-счётчик завершённых блоков
    uint32_t gen                           // v1.7.1: генератор шагов (передаётся по значению)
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

        // Пакуем 4 соседних int8 в int32_t через __shfl (как в quantize_f16_to_q8_w64_kernel)
        int q_packed = 0;
        for (int k = 0; k < 4; ++k) {
            int q_neighbor = __shfl(q, lane - (lane % 4) + k, 64);
            q_packed |= (q_neighbor & 0xFF) << (k * 8);
        }

        // Поток lane == 0 (или lane % 4 == 0) записывает блок
        if (lane % 4 == 0) {
            int block_idx = lane >> 2;  // 0..15
            my_host[blk].qs[block_idx] = q_packed;
            if (block_idx == 0) {
                // Записываем масштаб (только один поток на блок)
                my_host[blk].d_fp16 = __half_as_ushort(__float2half(d));
                my_host[blk].pad = 0;
            }
        }
    }
    
    // v1.7.0: lock-free синхронизация — последний блок сигналит peer
    // v1.7.1: FIXED — все блоки (даже с blk >= num_blocks) доходят сюда
    __syncthreads();  // Все потоки блока завершили запись
    __threadfence_system();  // Гарантируем видимость записи для peer GPU
    
    if (tid == 0) {
        // Атомарно увеличиваем счётчик завершённых блоков
        uint32_t done_count = atomicAdd(d_done_blocks, 1);
        
        // Если это последний блок (done_count == gridDim.x - 1), сбрасываем счётчик и сигналит peer
        if (done_count == gridDim.x - 1) {
            *d_done_blocks = 0;  // Сбрасываем счётчик для следующего шага
            __threadfence_system();  // Гарантируем порядок: сброс -> сигнал
            
            // v1.7.1: FIXED — используем gen по значению вместо чтения из d_step_gen
            // Сигналим peer: записываем gen в sync-флаг (slot blk, stride 64B)
            uint32_t* my_flag = my_flag_base + (blk * 16);  // stride = 16 uint32_t = 64 байта
            atomicExch(my_flag, gen);
        }
    }
}

// Чтение INT8 из Host-Mapped RAM, деквантование и редукция (та же сетка, что и push)
// v1.7.0: lock-free синхронизация — spin-wait на peer flag перед чтением
// v1.7.1: FIXED — убран ранний return, gen передаётся по значению
__global__ void comm_pull_q8_and_reduce_kernel(
    const __half* __restrict__ local_in,
    const CommBlockQ8* __restrict__ peer_host,
    __half* __restrict__ local_out,
    int num_blocks,
    const uint32_t* __restrict__ peer_flag_base,  // v1.7.0: host-mapped sync-флаги peer GPU
    uint32_t gen                                   // v1.7.1: генератор шагов (передаётся по значению)
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int blk = blockIdx.x * 4 + wave_id;
    
    // v1.7.1: FIXED — guard вместо раннего return
    if (blk < num_blocks) {
        // v1.7.0: spin-wait на peer flag (tid == 0 спинит, остальные ждут __syncthreads)
        if (tid == 0) {
            const uint32_t* peer_flag = peer_flag_base + (blk * 16);  // stride = 16 uint32_t = 64 байта
            
            // v1.7.1: FIXED — используем gen по значению вместо чтения из d_step_gen
            // Spin-wait: ждём пока peer не запишет gen в свой sync-флаг
            while (atomicAdd(const_cast<uint32_t*>(peer_flag), 0) != gen) {
                __builtin_amdgcn_s_sleep(1);  // Пауза 1 цикл, чтобы не перегружать шину
            }
        }
        __syncthreads();  // Все потоки блока ждут, пока tid == 0 не увидит flag

        // Поток lane == 0 читает масштаб и раздаёт всей волне
        float d = 0.0f;
        if (lane == 0) {
            d = __half2float(__ushort_as_half(peer_host[blk].d_fp16));
        }
        d = __shfl(d, 0, 64);

        // Каждый поток читает свой байт int8 (64 потока читают 64 байта — коалесцированная транзакция PCIe)
        int8_t q_byte = reinterpret_cast<const int8_t*>(peer_host[blk].qs)[lane];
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
// Grid: dim3(batch_size), Block: dim3(256) — 4 волны по 64 потока
// math: s = local + peer (Q8 dequant), RMSNorm1(s) -> inv_rms1, r = res + s*inv_rms1*post_w,
//        RMSNorm2(r) -> inv_rms2, quantize(r*inv_rms2*pre_w) -> BlockQ8W64
// ============================================================================
__global__ void fused_pcie_allreduce_q8_post_norm_q8_kernel(
    const __half* __restrict__ local_in,
    const CommBlockQ8* __restrict__ peer_host,
    const float* __restrict__ post_w,
    __half* __restrict__ res,
    const float* __restrict__ pre_w,
    BlockQ8W64* __restrict__ out_q8,
    int cols, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    size_t off = static_cast<size_t>(b) * cols;
    const __half* li = local_in + off;
    __half* rs = res + off;
    BlockQ8W64* ob = out_q8 + static_cast<size_t>(b) * (cols >> 6);

    __shared__ float s_red[4];

    // Проход 1: деквант peer из CommBlockQ8, s = local + peer, RMSNorm1 по s
    float sq1 = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        int blk = i >> 6;
        int lane_blk = i & 63;
        // Читаем масштаб блока из peer_host
        float d = 0.0f;
        if (lane_blk == 0) {
            d = __half2float(__ushort_as_half(peer_host[blk].d_fp16));
        }
        d = __shfl(d, 0, 64);
        // Читаем int8 байт из peer_host и деквантуем
        int8_t q_byte = reinterpret_cast<const int8_t*>(peer_host[blk].qs)[lane_blk];
        float peer_val = static_cast<float>(q_byte) * d;
        float local_val = __half2float(li[i]);
        float s = local_val + peer_val;
        sq1 += s * s;
    }
    for (int o = 32; o > 0; o >>= 1) sq1 += __shfl_down(sq1, o, 64);
    if (lane == 0) s_red[wave_id] = sq1;
    __syncthreads();
    if (tid == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / cols + eps);
    __syncthreads();
    float inv_rms1 = s_red[0];

    // Проход 2: r = res + s*inv_rms1*post_w, RMSNorm2 по r
    float sq2 = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        int blk = i >> 6;
        int lane_blk = i & 63;
        float d = 0.0f;
        if (lane_blk == 0) {
            d = __half2float(__ushort_as_half(peer_host[blk].d_fp16));
        }
        d = __shfl(d, 0, 64);
        int8_t q_byte = reinterpret_cast<const int8_t*>(peer_host[blk].qs)[lane_blk];
        float peer_val = static_cast<float>(q_byte) * d;
        float local_val = __half2float(li[i]);
        float s = local_val + peer_val;
        float r = __half2float(rs[i]) + s * inv_rms1 * post_w[i];
        rs[i] = __float2half(r);
        sq2 += r * r;
    }
    for (int o = 32; o > 0; o >>= 1) sq2 += __shfl_down(sq2, o, 64);
    if (lane == 0) s_red[wave_id] = sq2;
    __syncthreads();
    if (tid == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / cols + eps);
    __syncthreads();
    float inv_rms2 = s_red[0];

    // Проход 3: квантование r*inv_rms2*pre_w в BlockQ8W64 (4 волны, blk += 4)
    int num_blocks = cols >> 6;
    for (int blk = wave_id; blk < num_blocks; blk += 4) {
        int c = blk * 64 + lane;
        float r_val = __half2float(rs[c]);
        float val = r_val * inv_rms2 * pre_w[c];

        // amax через __shfl_xor (как в quantize_f16_to_q8_w64_kernel)
        float amax = fabsf(val);
        for (int o = 32; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));

        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(val * inv_d);
        q = max(-127, min(127, q));
        uint32_t uq = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));

        // Пакуем 4 соседних int8 в int32_t (как в quantize_f16_to_q8_w64_kernel)
        uint32_t q0 = __shfl(uq, (lane & ~3) + 0, 64);
        uint32_t q1 = __shfl(uq, (lane & ~3) + 1, 64);
        uint32_t q2 = __shfl(uq, (lane & ~3) + 2, 64);
        uint32_t q3 = __shfl(uq, (lane & ~3) + 3, 64);

        BlockQ8W64* dst = ob + blk;
        if (lane == 0) {
            dst->d_fp16 = __half_as_ushort(__float2half(d));
            dst->pad = 0;
        }
        if ((lane & 3) == 0) {
            int g = lane >> 2;  // 0..15
            dst->qs[((g & 7) << 1) | (g >> 3)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
    }
}

class CommBackend {
public:
    int num_gpus = 1;
    int can_peer = 0;
    size_t max_bytes = 0;

    __half* h_buf[2] = {nullptr, nullptr};
    hipEvent_t sync_ev[2] = {nullptr, nullptr};
    
    // v1.7.0: Lock-free atomic PCIe AllReduce
    uint32_t* h_sync_flags[2] = {nullptr, nullptr};  // Host-Mapped sync-флаги (104 слота, 64B stride)
    uint32_t* d_done_blocks[2] = {nullptr, nullptr};  // Device-счётчик завершённых блоков
    uint32_t host_gen = 0;  // v1.7.1: хостовый счётчик поколений (инкремент на каждый барьер)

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
            GLIM_HIP_CHECK(hipHostMalloc(&h_buf[0], max_bytes, hipHostMallocMapped | hipHostMallocNonCoherent));
            GLIM_HIP_CHECK(hipHostMalloc(&h_buf[1], max_bytes, hipHostMallocMapped | hipHostMallocNonCoherent));
            
            // v1.7.0: Lock-free atomic PCIe AllReduce — sync-флаги (104 слота, stride=16 uint32_t = 64 байта)
            int num_sync_slots = 104;  // HIDDEN_SIZE / 64 = 6656 / 64 = 104
            size_t sync_stride = 16 * sizeof(uint32_t);  // 64 байта на слот
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipHostMalloc(&h_sync_flags[d], num_sync_slots * sync_stride, hipHostMallocMapped | hipHostMallocNonCoherent));
                // Инициализируем флаги нулями
                GLIM_HIP_CHECK(hipMemset(h_sync_flags[d], 0, num_sync_slots * sync_stride));
                
                // Device-счётчик завершённых блоков (для atomicAdd в push-ядре)
                GLIM_HIP_CHECK(hipMalloc(&d_done_blocks[d], sizeof(uint32_t)));
                GLIM_HIP_CHECK(hipMemset(d_done_blocks[d], 0, sizeof(uint32_t)));
                
                // v1.7.1: d_step_gen больше не нужен — gen передаётся по значению
            }
        }
    }

    // Синхронизирует и суммирует d_in[0] и d_in[1] -> результат в d_out[0] и d_out[1]
    void allreduce_fp16(__half* d_in[2], __half* d_out[2], int num_elems, hipStream_t streams[2]) {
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

                // v1.7.1: инкрементируем хостовый счётчик поколений (один на каждый барьер)
                uint32_t gen = ++host_gen;
                int barrier_slot = (gen - 1) % 104;  // 104 слота флага (HIDDEN_SIZE / 64)

                // 1. Обе карты квантуют свои шарды в INT8 и сбрасывают в Host-Mapped RAM
                // v1.7.1: FIXED — gen передаётся по значению, barrier_slot для выбора слота флага
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    hipLaunchKernelGGL(
                        comm_push_q8_to_host_kernel, dim3(grid_q8), dim3(256), 0, streams[d],
                        d_in[d], reinterpret_cast<CommBlockQ8*>(h_buf[d]), num_blocks,
                        h_sync_flags[d] + barrier_slot * 16, d_done_blocks[d], gen
                    );
                }
                // 2. v1.7.1: lock-free — pull-ядро спинит на peer flag (gen по значению)
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    hipLaunchKernelGGL(
                        comm_pull_q8_and_reduce_kernel, dim3(grid_q8), dim3(256), 0, streams[d],
                        d_in[d], reinterpret_cast<const CommBlockQ8*>(h_buf[1 - d]), d_out[d], num_blocks,
                        h_sync_flags[1 - d] + barrier_slot * 16, gen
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

    // v1.6.0: Fused PCIe AllReduce (Q8) + 2-Stage RMSNorm + Q8 Quantize
    // Убирает separate allreduce_fp16 вызовы и лишние HBM2 проходы для batch_size 2..4
    // Fast-path только: can_peer == 0 && cols % 64 == 0. Fallback (can_peer == 1 или cols % 64 != 0)
    // должен быть реализован в вызывающем коде (forward_speculative) через allreduce_fp16 + fused_post_res_pre_norm_q8_kernel.
    void allreduce_q8_fused_post_norm_q8(
        __half* d_in[2], const float* post_w[2], __half* d_res[2],
        const float* pre_w[2], BlockQ8W64* d_out_q8[2],
        int batch_size, int cols, float eps, hipStream_t streams[2]
    ) {
        // Fast-path: can_peer == 0 && cols % 64 == 0
        int num_blocks = cols >> 6;
        int grid_q8 = (batch_size * num_blocks + 3) / 4;  // 4 блока на grid (4 волны по 64 потока)

        // 1. Обе карты квантуют свои шарды в INT8 и сбрасывают в Host-Mapped RAM
        // v1.7.1: FIXED — gen по значению, barrier_slot для выбора слота флага
        uint32_t gen = ++host_gen;
        int barrier_slot = (gen - 1) % 104;
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            hipLaunchKernelGGL(
                comm_push_q8_to_host_kernel, dim3(grid_q8), dim3(256), 0, streams[d],
                d_in[d], reinterpret_cast<CommBlockQ8*>(h_buf[d]), batch_size * num_blocks,
                h_sync_flags[d] + barrier_slot * 16, d_done_blocks[d], gen
            );
        }

        // 2. Безблокировочное ожидание события другой карты и fused kernel (pull Q8 + 2xNorm + Q8 quantize)
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamWaitEvent(streams[d], sync_ev[1 - d], 0));
            hipLaunchKernelGGL(
                fused_pcie_allreduce_q8_post_norm_q8_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                d_in[d], reinterpret_cast<const CommBlockQ8*>(h_buf[1 - d]),
                post_w[d], d_res[d], pre_w ? pre_w[d] : nullptr, d_out_q8[d], cols, eps
            );
        }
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
            if (d_done_blocks[d]) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipFree(d_done_blocks[d]));
            }
            // v1.7.1: d_step_gen больше не нужен
        }
    }
};

} // namespace glimmer
