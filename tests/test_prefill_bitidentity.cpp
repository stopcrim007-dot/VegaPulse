// test_prefill_bitidentity.cpp — v0.85-fix verification (Action 1 + Шаг 3 prep).
//
// Цель: подтвердить, что после фикса acc[2][2] (вынесен из цикла bb) оба MMQ-пути
// дают математически корректный результат, совпадающий с эталонным 2row_pf8-путём
// (независимое корректное ядро, работающее для любого count) в пределах FP16
// округления (<= 1e-2).
//
// Сравниваются (count = 32, 256):
//   1) QKVGate:  fused_qkvg_mmq_32x32_kernel  vs  fused_qkvg_2row_pf8_kernel (эталон)
//   2) FFN GEMM: gemm_q4_q8_mmq_32x32_kernel (исправленный)  vs  gemm_q4_q8_2row_pf8_kernel (эталон)
//
// Примечание: 2row_pf8 и MMQ используют разную тайлизацию/порядок накопления, поэтому
// побитовая идентичность не ожидается — допуск 1e-2 (абс.) покрывает FP16 округление.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <unordered_map>
#include <fstream>
#include "../src/model_spec.hpp"

// Локальное определение GLIM_HIP_CHECK (избегаем тяжёлого comm_b760.hpp — тест одноплатный).
#define GLIM_HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "[glimmer] HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

namespace glimmer {
__global__ void quantize_f16_to_q8_w64_kernel(const __half*, BlockQ8W64*, int);
__global__ void gemm_q4_q8_mmq_32x32_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void gemm_q4_q8_2row_pf8_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_mmq_32x32_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void fused_qkvg_2row_pf8_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
}

using namespace glimmer;

struct LoadedShard {
    GlimHeader header;
    std::unordered_map<std::string, void*> d_ptrs;
};

LoadedShard load_glim_to_gpu(const std::string& path, int gpu_id) {
    GLIM_HIP_CHECK(hipSetDevice(gpu_id));
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
    LoadedShard shard;
    f.read(reinterpret_cast<char*>(&shard.header), sizeof(GlimHeader));
    std::vector<GlimTensorInfo> infos(shard.header.num_tensors);
    f.read(reinterpret_cast<char*>(infos.data()), infos.size() * sizeof(GlimTensorInfo));
    std::vector<uint8_t> buf;
    for (const auto& info : infos) {
        buf.resize(info.size_bytes);
        f.seekg(info.offset, std::ios::beg);
        f.read(reinterpret_cast<char*>(buf.data()), info.size_bytes);

        void* d_ptr = nullptr;
        size_t upload_size = info.size_bytes;
        std::vector<uint8_t> upload_buf;

        if (info.dtype == static_cast<uint32_t>(GlimDType::Q4_W64)) {
            size_t num_blocks = info.size_bytes / sizeof(BlockQ4W64Disk);
            upload_buf.resize(num_blocks * sizeof(BlockQ4W64));
            const BlockQ4W64Disk* disk_blocks = reinterpret_cast<const BlockQ4W64Disk*>(buf.data());
            BlockQ4W64* vram_blocks = reinterpret_cast<BlockQ4W64*>(upload_buf.data());
            for (size_t i = 0; i < num_blocks; ++i) {
                vram_blocks[i].d_fp16 = disk_blocks[i].d_fp16;
                vram_blocks[i].pad = 0;
                std::memcpy(vram_blocks[i].qs, disk_blocks[i].qs, 32);
            }
            upload_size = upload_buf.size();
            GLIM_HIP_CHECK(hipMalloc(&d_ptr, upload_size));
            GLIM_HIP_CHECK(hipMemcpy(d_ptr, upload_buf.data(), upload_size, hipMemcpyHostToDevice));
        } else {
            GLIM_HIP_CHECK(hipMalloc(&d_ptr, upload_size));
            GLIM_HIP_CHECK(hipMemcpy(d_ptr, buf.data(), upload_size, hipMemcpyHostToDevice));
        }

        shard.d_ptrs[info.name] = d_ptr;
    }
    return shard;
}

// Deterministic pseudo-random f16 input for testing
std::vector<__half> generate_deterministic_input(int count) {
    std::vector<__half> input(count * HIDDEN_SIZE);
    uint32_t seed = 12345;
    for (int i = 0; i < count * HIDDEN_SIZE; ++i) {
        seed = seed * 1103515245 + 12345;
        float val = static_cast<float>((seed >> 16) & 0x7FFF) / 32767.0f * 2.0f - 1.0f;
        input[i] = __float2half(val);
    }
    return input;
}

// Сравнение с допуском FP16 округления. Возвращает 0 если PASS.
int compare_tol(const std::vector<__half>& a, const std::vector<__half>& b, const char* name, float tol) {
    float max_abs = 0.0f, max_rel = 0.0f;
    int over = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float fa = __half2float(a[i]);
        float fb = __half2float(b[i]);
        float ad = std::abs(fa - fb);
        float denom = std::max(std::abs(fa), std::abs(fb));
        float rd = ad / (denom + 1e-6f);
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        if (ad > tol) over++;
    }
    bool pass = (max_abs <= tol);
    printf("  %-22s max_abs_diff=%.6f  max_rel_diff=%.6f  over_tol=%d  %s\n",
           name, max_abs, max_rel, over, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

void run_verify_test(int count, const LoadedShard& shard, int gpu_id) {
    printf("\n=== Prefill MMQ-vs-2row_pf8 Verification: count=%d ===\n", count);

    GLIM_HIP_CHECK(hipSetDevice(gpu_id));
    hipStream_t stream;
    GLIM_HIP_CHECK(hipStreamCreate(&stream));

    auto h_input = generate_deterministic_input(count);
    __half *d_input;
    GLIM_HIP_CHECK(hipMalloc(&d_input, count * HIDDEN_SIZE * sizeof(__half)));
    GLIM_HIP_CHECK(hipMemcpy(d_input, h_input.data(), count * HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice));

    int num_blocks = HIDDEN_SIZE / 64;
    BlockQ8W64 *d_x_q8;
    GLIM_HIP_CHECK(hipMalloc(&d_x_q8, count * num_blocks * sizeof(BlockQ8W64)));
    hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((num_blocks + 3) / 4, count), dim3(256), 0, stream,
                       d_input, d_x_q8, HIDDEN_SIZE);
    GLIM_HIP_CHECK(hipStreamSynchronize(stream));

    auto& p = shard.d_ptrs;
    const BlockQ4W64* wq = (const BlockQ4W64*)p.at("blk.0.attn_q.weight");
    const BlockQ4W64* wk = (const BlockQ4W64*)p.at("blk.0.attn_k.weight");
    const BlockQ4W64* wv = (const BlockQ4W64*)p.at("blk.0.attn_v.weight");
    const BlockQ4W64* wg = (const BlockQ4W64*)p.at("blk.0.attn_gate.weight");
    const BlockQ4W64* wgate = (const BlockQ4W64*)p.at("blk.0.ffn_gate.weight");

    // ---------- 1) QKVGate: fused_qkvg_mmq_32x32 vs fused_qkvg_2row_pf8 ----------
    __half *qa, *ka, *va, *ga, *qb, *kb, *vb, *gb;
    GLIM_HIP_CHECK(hipMalloc(&qa, count * 2048 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&ka, count * 128 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&va, count * 128 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&ga, count * 2048 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&qb, count * 2048 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&kb, count * 128 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&vb, count * 128 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&gb, count * 2048 * sizeof(__half)));

    // Path A: MMQ 32x32 (count >= 32)
    hipLaunchKernelGGL(fused_qkvg_mmq_32x32_kernel, dim3((4352 + 31) / 32, (count + 31) / 32), dim3(256), 0, stream,
                       wq, wk, wv, wg, d_x_q8, qa, ka, va, ga, 2048, 128, 2048, HIDDEN_SIZE, count);
    // Path B: 2row_pf8 (эталон, корректен для любого count)
    hipLaunchKernelGGL(fused_qkvg_2row_pf8_kernel, dim3((4352 + 7) / 8, (count + 7) / 8), dim3(256), 0, stream,
                       wq, wk, wv, wg, d_x_q8, qb, kb, vb, gb, 2048, 128, 2048, HIDDEN_SIZE, count);

    GLIM_HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<__half> h_qa(count*2048), h_ka(count*128), h_va(count*128), h_ga(count*2048);
    std::vector<__half> h_qb(count*2048), h_kb(count*128), h_vb(count*128), h_gb(count*2048);
    GLIM_HIP_CHECK(hipMemcpy(h_qa.data(), qa, count*2048*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_ka.data(), ka, count*128*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_va.data(), va, count*128*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_ga.data(), ga, count*2048*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_qb.data(), qb, count*2048*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_kb.data(), kb, count*128*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_vb.data(), vb, count*128*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_gb.data(), gb, count*2048*2, hipMemcpyDeviceToHost));

    int fails = 0;
    printf("  [QKVGate] MMQ vs 2row_pf8 (tol=1e-2):\n");
    fails += compare_tol(h_qa, h_qb, "Q",    1e-2f);
    fails += compare_tol(h_ka, h_kb, "K",    1e-2f);
    fails += compare_tol(h_va, h_vb, "V",    1e-2f);
    fails += compare_tol(h_ga, h_gb, "Gate", 1e-2f);

    // ---------- 2) FFN GEMM: gemm_q4_q8_mmq_32x32 (fixed) vs gemm_q4_q8_2row_pf8 ----------
    // ffn_gate: rows=9984, cols=HIDDEN_SIZE=2048
    __half *fa, *fb;
    GLIM_HIP_CHECK(hipMalloc(&fa, count * 9984 * sizeof(__half)));
    GLIM_HIP_CHECK(hipMalloc(&fb, count * 9984 * sizeof(__half)));

    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((9984 + 31) / 32, (count + 31) / 32), dim3(256), 0, stream,
                       wgate, d_x_q8, fa, 9984, HIDDEN_SIZE, count);
    hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((9984 + 7) / 8, (count + 7) / 8), dim3(256), 0, stream,
                       wgate, d_x_q8, fb, 9984, HIDDEN_SIZE, count);

    GLIM_HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<__half> h_fa(count*9984), h_fb(count*9984);
    GLIM_HIP_CHECK(hipMemcpy(h_fa.data(), fa, count*9984*2, hipMemcpyDeviceToHost));
    GLIM_HIP_CHECK(hipMemcpy(h_fb.data(), fb, count*9984*2, hipMemcpyDeviceToHost));

    printf("  [FFN ffn_gate GEMM] MMQ(fixed) vs 2row_pf8 (tol=1e-2):\n");
    fails += compare_tol(h_fa, h_fb, "ffn_gate", 1e-2f);

    printf("  => %s\n", (fails == 0) ? "ALL PASS" : "HAS FAILURES");

    hipFree(d_input); hipFree(d_x_q8);
    hipFree(qa); hipFree(ka); hipFree(va); hipFree(ga);
    hipFree(qb); hipFree(kb); hipFree(vb); hipFree(gb);
    hipFree(fa); hipFree(fb);
    hipStreamDestroy(stream);
}

int main() {
    std::string dir = "/work/weights_test";
    if (const char* env_d = std::getenv("GLIM_WEIGHTS_DIR")) dir = env_d;

    printf("=== Prefill MMQ-vs-2row_pf8 Verification (v0.85-fix: acc hoist + Step 3) ===\n");
    printf("Loading weights from %s\n", dir.c_str());

    LoadedShard shard = load_glim_to_gpu(dir + "/main_shard0.glim", 0);

    run_verify_test(32, shard, 0);
    run_verify_test(256, shard, 0);

    printf("\n=== Test Complete ===\n");
    return 0;
}