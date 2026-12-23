#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// Шаг 1: Ядро копирует локальный вектор в Zero-Copy буфер системной RAM.
// При завершении ядра ROCm аппаратно сбрасывает L2-кэш карты в память.
__global__ void push_to_host_kernel(
    const __half* __restrict__ local_in,
    __half* __restrict__ my_host,
    int num_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elems) {
        my_host[tid] = local_in[tid];
    }
}

// Шаг 2: Fused AllReduce-ядро читает вектор второй карты прямо из RAM по PCIe и суммирует со своим.
__global__ void pull_and_reduce_kernel(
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

void run_benchmark(int batch_size, int hidden_size, int num_steps, int iters) {
    int num_elems = batch_size * hidden_size;
    size_t bytes = num_elems * sizeof(__half);

    int can_peer = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&can_peer, 0, 1));

    __half *h_buf0, *h_buf1;
    HIP_CHECK(hipHostMalloc(&h_buf0, bytes, hipHostMallocMapped));
    HIP_CHECK(hipHostMalloc(&h_buf1, bytes, hipHostMallocMapped));

    __half *d_in[2], *d_out[2];
    hipStream_t streams[2];
    hipEvent_t push_done[2];

    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamCreate(&streams[d]));
        HIP_CHECK(hipEventCreateWithFlags(&push_done[d], hipEventDisableTiming));
        HIP_CHECK(hipMalloc(&d_in[d], bytes));
        HIP_CHECK(hipMalloc(&d_out[d], bytes));
        HIP_CHECK(hipMemset(d_in[d], 0x3C, bytes));
    }

    int block = 256;
    int grid = (num_elems + block - 1) / block;

    std::vector<double> times_ms;
    for (int it = 0; it < iters + 3; ++it) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (int step = 0; step < num_steps; ++step) {
            // 1. Обе карты параллельно сбрасывают свой шард в Host-Mapped память
            HIP_CHECK(hipSetDevice(0));
            hipLaunchKernelGGL(push_to_host_kernel, dim3(grid), dim3(block), 0, streams[0], d_in[0], h_buf0, num_elems);
            HIP_CHECK(hipEventRecord(push_done[0], streams[0]));

            HIP_CHECK(hipSetDevice(1));
            hipLaunchKernelGGL(push_to_host_kernel, dim3(grid), dim3(block), 0, streams[1], d_in[1], h_buf1, num_elems);
            HIP_CHECK(hipEventRecord(push_done[1], streams[1]));

            // 2. Кросс-потоковая синхронизация через hipStreamWaitEvent (без блокировки CPU!)
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipStreamWaitEvent(streams[0], push_done[1], 0));
            hipLaunchKernelGGL(pull_and_reduce_kernel, dim3(grid), dim3(block), 0, streams[0], d_in[0], h_buf1, d_out[0], num_elems);

            HIP_CHECK(hipSetDevice(1));
            HIP_CHECK(hipStreamWaitEvent(streams[1], push_done[0], 0));
            hipLaunchKernelGGL(pull_and_reduce_kernel, dim3(grid), dim3(block), 0, streams[1], d_in[1], h_buf0, d_out[1], num_elems);
        }

        for (int d = 0; d < 2; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(streams[d]));
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        if (it >= 3) {
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            times_ms.push_back(ms);
        }
    }

    std::sort(times_ms.begin(), times_ms.end());
    double p50 = times_ms[times_ms.size() / 2];
    double p95 = times_ms[(size_t)(times_ms.size() * 0.95)];

    printf("Batch=%2d (%6.1f KB/step, 104 barriers) | P2P=%d | P50 = %6.3f ms | P95 = %6.3f ms | Per barrier = %5.2f us\n",
           batch_size, bytes / 1024.0, can_peer, p50, p95, (p50 * 1000.0) / num_steps);

    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipEventDestroy(push_done[d]));
        HIP_CHECK(hipFree(d_in[d]));
        HIP_CHECK(hipFree(d_out[d]));
        HIP_CHECK(hipStreamDestroy(streams[d]));
    }
    HIP_CHECK(hipHostFree(h_buf0));
    HIP_CHECK(hipHostFree(h_buf1));
}

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== B760 + 2xMI50 (gfx906) Event-Driven Host-Mapped AllReduce Benchmark ===\n");
    run_benchmark(1,  5120, 104, 20);
    run_benchmark(8,  5120, 104, 20);
    run_benchmark(12, 5120, 104, 20);
    return 0;
}