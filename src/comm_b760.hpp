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

// Копирование локального FP16 вектора в Host-Mapped буфер (сброс L2 по завершении ядра)
__global__ void comm_push_to_host_kernel(
    const __half* __restrict__ local_in,
    __half* __restrict__ my_host,
    int num_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elems) {
        my_host[tid] = local_in[tid];
    }
}

// Чтение вектора второй карты из Host-Mapped RAM по PCIe и суммирование (AllReduce)
__global__ void comm_pull_and_reduce_kernel(
    const __half* __restrict__ local_in,
    const __half* __restrict__ peer_host,
    __half* __restrict__ local_out,
    int num_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elems) {
        float a = __half2float(local_in[tid]);
        float b = __half2float(peer_host[tid]);
        local_out[tid] = __float2half(a + b);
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
        int grid = (num_elems + block - 1) / block;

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
