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

class CommBackend {
public:
    int num_gpus = 1;
    int can_peer = 0;
    size_t max_bytes = 0;

    __half* h_buf[2] = {nullptr, nullptr};
    hipEvent_t sync_ev[2] = {nullptr, nullptr};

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
            // Режим для десктопных плат (B760 x16+x4): Zero-Copy через системную RAM
            GLIM_HIP_CHECK(hipHostMalloc(&h_buf[0], max_bytes, hipHostMallocMapped));
            GLIM_HIP_CHECK(hipHostMalloc(&h_buf[1], max_bytes, hipHostMallocMapped));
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
        }
    }
};

} // namespace glimmer
