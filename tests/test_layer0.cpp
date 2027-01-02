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
#include <chrono>
#include <algorithm>
#include "../src/model_spec.hpp"
#include "../src/comm_b760.hpp"

namespace glimmer {
__global__ void gemv_q4_w64_kernel(const BlockQ4W64*, const __half*, __half*, int, int);
__global__ void rmsnorm_f16_kernel(const __half*, const float*, __half*, int, float);
__global__ void fused_post_res_pre_norm_f16_kernel(const __half*, const float*, __half*, const float*, __half*, int, float, float);
__global__ void qk_norm_rope_kv_cache_kernel(__half*, __half*, const __half*, const float*, const float*, __half*, __half*, int, int, int, int, float, float);
__global__ void gated_attn_decode_f16_kernel(const __half*, const __half*, const __half*, const __half*, __half*, int, int, int, int);
__global__ void swiglu_f16_kernel(const __half*, const __half*, __half*, int);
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
        
        // v1.5.1: распаковка BlockQ4W64Disk (34B) -> BlockQ4W64 (36B) для Q4_W64
        void* d_ptr = nullptr;
        size_t upload_size = info.size_bytes;
        std::vector<uint8_t> upload_buf;
        
        if (info.dtype == static_cast<uint32_t>(GlimDType::Q4_W64)) {
            // Считаем количество блоков (64 веса на блок)
            size_t num_blocks = info.size_bytes / sizeof(BlockQ4W64Disk);
            upload_buf.resize(num_blocks * sizeof(BlockQ4W64));
            
            const BlockQ4W64Disk* disk_blocks = reinterpret_cast<const BlockQ4W64Disk*>(buf.data());
            BlockQ4W64* vram_blocks = reinterpret_cast<BlockQ4W64*>(upload_buf.data());
            
            for (size_t i = 0; i < num_blocks; ++i) {
                vram_blocks[i].d_fp16 = disk_blocks[i].d_fp16;
                vram_blocks[i].pad = 0;  // выравнивание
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

std::vector<__half> load_npy_f16(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
    char magic[6]; f.read(magic, 6);
    uint8_t maj, min; f.read(reinterpret_cast<char*>(&maj), 1); f.read(reinterpret_cast<char*>(&min), 1);
    uint16_t hlen = 0; f.read(reinterpret_cast<char*>(&hlen), 2);
    f.seekg(hlen, std::ios::cur);
    std::vector<__half> data(HIDDEN_SIZE);
    f.read(reinterpret_cast<char*>(data.data()), HIDDEN_SIZE * sizeof(__half));
    return data;
}

// Запись FP16-массива в npy v1.0 (совпадает по формату с ref_layer0_*.npy).
void dump_npy_f16(const std::string& path, const __half* data, int n) {
    std::string dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (" + std::to_string(n) + ",), }";
    size_t header_len = dict.size() + 1;                 // +1 под '\n'
    size_t region = 10 + header_len;                     // magic+ver+len+header
    header_len += (64 - (region % 64)) % 64;             // выравнивание data на 64 байта
    std::string header = dict;
    header.append(header_len - dict.size() - 1, ' ');
    header.push_back('\n');

    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); std::exit(1); }
    f.write("\x93NUMPY", 6);
    char ver[2] = {1, 0};
    f.write(ver, 2);
    uint16_t hl = static_cast<uint16_t>(header_len);
    f.write(reinterpret_cast<char*>(&hl), 2);
    f.write(header.data(), static_cast<std::streamsize>(header_len));
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(__half)));
    printf("[test_layer0] Dumped reference -> %s (%d elems)\n", path.c_str(), n);
}

void launch_gemv(const BlockQ4W64* w, const __half* x, __half* y, int rows, int cols, hipStream_t s) {
    hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((rows + 3) / 4), dim3(256), 0, s, w, x, y, rows, cols);
}

int main() {
    std::string dir = "/work/weights_test";
    if (const char* env_d = std::getenv("GLIM_WEIGHTS_DIR")) dir = env_d;

    LoadedShard shards[2] = {
        load_glim_to_gpu(dir + "/main_shard0.glim", 0),
        load_glim_to_gpu(dir + "/main_shard1.glim", 1)
    };
    auto h_in = load_npy_f16(dir + "/ref_layer0_in.npy");
    auto h_ref = load_npy_f16(dir + "/ref_layer0_out.npy");

    CommBackend comm;
    comm.init(2, HIDDEN_SIZE);
    printf("[test_layer0] CommBackend initialized (can_peer=%d)\n", comm.can_peer);

    hipStream_t streams[2];
    __half *d_x[2], *d_h[2], *d_q[2], *d_k[2], *d_v[2], *d_gate[2], *d_attn_act[2];
    __half *d_attn_part[2], *d_attn_sum[2], *d_k_cache[2], *d_v_cache[2];
    __half *d_fgate[2], *d_fup[2], *d_fact[2], *d_ffn_part[2], *d_ffn_sum[2];

    for (int d = 0; d < 2; ++d) {
        GLIM_HIP_CHECK(hipSetDevice(d));
        GLIM_HIP_CHECK(hipStreamCreate(&streams[d]));
        GLIM_HIP_CHECK(hipMalloc(&d_x[d], HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_h[d], HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_q[d], 2048 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_k[d], 128 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_v[d], 128 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_gate[d], 2048 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_attn_act[d], 2048 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_attn_part[d], HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_attn_sum[d], HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_k_cache[d], SWA_WINDOW * 128 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_v_cache[d], SWA_WINDOW * 128 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_fgate[d], 9984 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_fup[d], 9984 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_fact[d], 9984 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_ffn_part[d], HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_ffn_sum[d], HIDDEN_SIZE * sizeof(__half)));
    }

    std::vector<double> lat_us;
    for (int it = 0; it < 25; ++it) {
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpy(d_x[d], h_in.data(), HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice));
            GLIM_HIP_CHECK(hipDeviceSynchronize());
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            auto& p = shards[d].d_ptrs;
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                d_x[d], (const float*)p["blk.0.attn_norm.weight"], d_h[d], HIDDEN_SIZE, RMS_EPS);
            launch_gemv((const BlockQ4W64*)p["blk.0.attn_q.weight"], d_h[d], d_q[d], 2048, HIDDEN_SIZE, streams[d]);
            launch_gemv((const BlockQ4W64*)p["blk.0.attn_k.weight"], d_h[d], d_k[d], 128, HIDDEN_SIZE, streams[d]);
            launch_gemv((const BlockQ4W64*)p["blk.0.attn_v.weight"], d_h[d], d_v[d], 128, HIDDEN_SIZE, streams[d]);
            launch_gemv((const BlockQ4W64*)p["blk.0.attn_gate.weight"], d_h[d], d_gate[d], 2048, HIDDEN_SIZE, streams[d]);
            hipLaunchKernelGGL(qk_norm_rope_kv_cache_kernel, dim3(17), dim3(64), 0, streams[d],
                d_q[d], d_k[d], d_v[d], (const float*)p["blk.0.attn_q_norm.weight"],
                (const float*)p["blk.0.attn_k_norm.weight"], d_k_cache[d], d_v_cache[d], 16, 1, 0, 0, ROPE_THETA, RMS_EPS);
            hipLaunchKernelGGL(gated_attn_decode_f16_kernel, dim3(16), dim3(64), 0, streams[d],
                d_q[d], d_k_cache[d], d_v_cache[d], d_gate[d], d_attn_act[d], 16, 1, 1, SWA_WINDOW);
            launch_gemv((const BlockQ4W64*)p["blk.0.attn_output.weight"], d_attn_act[d], d_attn_part[d], HIDDEN_SIZE, 2048, streams[d]);
        }

        comm.allreduce_fp16(d_attn_part, d_attn_sum, HIDDEN_SIZE, streams);

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            auto& p = shards[d].d_ptrs;
            hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                d_attn_sum[d], (const float*)p["blk.0.post_attention_norm.weight"],
                d_x[d], (const float*)p["blk.0.ffn_norm.weight"], d_h[d], HIDDEN_SIZE, RMS_EPS, 1.0f);
            launch_gemv((const BlockQ4W64*)p["blk.0.ffn_gate.weight"], d_h[d], d_fgate[d], 9984, HIDDEN_SIZE, streams[d]);
            launch_gemv((const BlockQ4W64*)p["blk.0.ffn_up.weight"], d_h[d], d_fup[d], 9984, HIDDEN_SIZE, streams[d]);
            hipLaunchKernelGGL(swiglu_f16_kernel, dim3((9984 + 255) / 256), dim3(256), 0, streams[d],
                d_fgate[d], d_fup[d], d_fact[d], 9984);
            launch_gemv((const BlockQ4W64*)p["blk.0.ffn_down.weight"], d_fact[d], d_ffn_part[d], HIDDEN_SIZE, 9984, streams[d]);
        }

        comm.allreduce_fp16(d_ffn_part, d_ffn_sum, HIDDEN_SIZE, streams);

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            auto& p = shards[d].d_ptrs;
            hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                d_ffn_sum[d], (const float*)p["blk.0.post_ffw_norm.weight"],
                d_x[d], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS, 1.0f);
        }

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        if (it >= 5) lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    std::vector<__half> h_out(HIDDEN_SIZE);
    GLIM_HIP_CHECK(hipSetDevice(0));
    GLIM_HIP_CHECK(hipMemcpy(h_out.data(), d_x[0], HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost));

    // Режим перегенерации эталона: GLIM_DUMP_REF=<path> сохраняет выход ядра как новый ref.
    if (const char* dump_path = std::getenv("GLIM_DUMP_REF")) {
        dump_npy_f16(dump_path, h_out.data(), HIDDEN_SIZE);
    }

    double dot = 0.0, norm_a = 0.0, norm_b = 0.0, max_err = 0.0;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        double a = __half2float(h_out[i]);
        double b = __half2float(h_ref[i]);
        dot += a * b; norm_a += a * a; norm_b += b * b;
        max_err = std::max(max_err, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-12);
    std::sort(lat_us.begin(), lat_us.end());
    double p50_us = lat_us[lat_us.size() / 2];

    printf("[test_layer0] Cosine Similarity = %.6f | Max Abs Err = %.5f | Layer0 P50 = %.1f us (52 layers est = %.2f ms)\n",
           cos_sim, max_err, p50_us, (p50_us * 52.0) / 1000.0);
    comm.destroy();
    return 0;
}
