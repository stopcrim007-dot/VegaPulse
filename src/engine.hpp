#include <rocblas/rocblas.h>
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <vector>
#include <string>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "model_spec.hpp"
#include "comm_b760.hpp"
#include "kv_cache.hpp"

namespace glimmer {
__global__ void gemv_q4_w64_kernel(const BlockQ4W64*, const __half*, __half*, int, int);
__global__ void gemm_q4_w64_kernel(const BlockQ4W64*, const __half*, __half*, int, int, int);
__global__ void fused_qkvg_q4_w64_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const __half*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void fused_gate_up_swiglu_q4_w64_kernel(const BlockQ4W64*, const BlockQ4W64*, const __half*, __half*, int, int, int);
__global__ void rmsnorm_f16_kernel(const __half*, const float*, __half*, int, float);
__global__ void fused_post_res_pre_norm_f16_kernel(const __half*, const float*, __half*, const float*, __half*, int, float);
__global__ void qk_norm_rope_kv_cache_kernel(__half*, __half*, const __half*, const float*, const float*, __half*, __half*, int, int, int, int, float, float);
__global__ void gated_attn_decode_f16_kernel(const __half*, const __half*, const __half*, const __half*, __half*, int, int, int, int);
__global__ void swiglu_f16_kernel(const __half*, const __half*, __half*, int);
__global__ void apply_logit_scale_softcap_kernel(__half* logits, int vocab_size, float scale, float softcap);
__global__ void apply_logit_scale_kernel(__half* logits, int vocab_size, float scale);
__global__ void dequant_q4_w64_to_f16_kernel(const BlockQ4W64*, __half*, int);
__global__ void dflash_shard_topk16_stage1_kernel(const __half*, float*, int*, int, int);
__global__ void dflash_shard_topk16_stage2_kernel(const float*, const int*, float*, int*, int);
__global__ void verifier_top1_stage1_kernel(const __half*, float*, int*, int, int);
__global__ void verifier_top1_stage2_kernel(const float*, const int*, float*, int*, int);
__global__ void gemm_q4_q8_2row_argmax_kernel(const BlockQ4W64*, const BlockQ8W64*, float*, int*, int, int, int, int);

struct LayerDevicePtrs {
    const float* attn_norm = nullptr;
    const float* post_attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* post_ffw_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const BlockQ4W64* attn_q = nullptr;
    const BlockQ4W64* attn_k = nullptr;
    const BlockQ4W64* attn_v = nullptr;
    const BlockQ4W64* attn_gate = nullptr;
    const BlockQ4W64* attn_out = nullptr;
    const BlockQ4W64* ffn_gate = nullptr;
    const BlockQ4W64* ffn_up = nullptr;
    const BlockQ4W64* ffn_down = nullptr;
};

struct ShardWeights {
    GlimHeader header{};
    std::vector<LayerDevicePtrs> layers;
    const __half* token_embd = nullptr;
    const float* output_norm = nullptr;
    const BlockQ4W64* output_head = nullptr;
    std::vector<void*> all_allocs;
};

__global__ void quantize_f16_to_q8_w64_kernel(const __half*, BlockQ8W64*, int);
__global__ void copy_batch_rows_kernel(const __half*, __half*, int, int, int, int, int);
__global__ void fused_rmsnorm_quantize_q8_kernel(const __half*, const float*, BlockQ8W64*, int, float);
__global__ void fused_post_res_pre_norm_q8_kernel(const __half*, const float*, __half*, const float*, BlockQ8W64*, int, float);
__global__ void embed_lookup_rmsnorm_kernel(const __half*, const __half*, const int*, __half*, int, int, float);
__global__ void gemm_q4_q8_2row_pf8_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void gemm_q4_q8_mmq_32x32_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_mmq_32x32_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void gemm_q4_q8_mmq_32x8_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_mmq_32x8_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void gemm_q4_q8_1row_pf16_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void gemm_q4_q8_2row_pf16_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_2row_pf8_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void fused_swiglu_quantize_q8_kernel(const __half*, const __half*, BlockQ8W64*, int);
__global__ void gemm_q4_q8_2row_reg_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_2row_reg_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void swiglu_mul_f16_kernel(const __half*, const __half*, __half*, int);
__global__ void qk_norm_rope_kv_batch_kernel(__half*, __half*, const __half*, const float*, const float*, int8_t*, int8_t*, int, int, int, int, int, float, float, const int*, int);
__global__ void gated_attn_batch_f16_kernel(const __half*, const int8_t*, const int8_t*, const __half*, __half*, int, int, int, int, const int*, int);
__global__ void qk_norm_rope_kv_batch_ptr_kernel(__half*, __half*, const __half*, const float*, const float*, int8_t*, int8_t*, const int*, int, int, int, float, float);
__global__ void gated_attn_batch_f16_ptr_kernel(const __half*, const int8_t*, const int8_t*, const __half*, __half*, const int*, int, int, int);
__global__ void gated_attn_splitk_sdot4_stage1_kernel(const __half*, const __half*, const __half*, float*, float*, float*, int, int, int, int, int);
__global__ void gated_attn_splitk_uint2_stage1_kernel(const __half*, const int8_t*, const int8_t*, float*, float*, float*, int, int, int, int, int, const int*, int);
__global__ void gated_attn_splitk_stage2_kernel(const float*, const float*, const float*, const __half*, __half*, int, int);

class GlimmerEngine {
public:
    int num_layers = NUM_LAYERS;
    int vocab_per_shard = VOCAB_SIZE / 2;
    ShardWeights shards[2];
    PagedKVCache kv[2];  // v3.1.1: страницный KV-кэш с блочным Prefix Cache
    CommBackend comm;
    __half* d_up_batch[2] = {nullptr, nullptr};
    BlockQ8W64* d_x_q8_tp[2] = {nullptr, nullptr};
    BlockQ8W64* d_attn_q8_tp[2] = {nullptr, nullptr};
    BlockQ8W64* d_fact_q8_tp[2] = {nullptr, nullptr};
    hipStream_t streams[2]{};
    rocblas_handle blas_handles[2]{};
    __half* d_w_f16[2]{};

    __half *d_x[2]{}, *d_h[2]{}, *d_q[2]{}, *d_k[2]{}, *d_v[2]{}, *d_gate[2]{}, *d_attn_act[2]{};
    __half *d_attn_part[2]{}, *d_attn_sum[2]{};
    __half *d_fgate[2]{}, *d_fup[2]{}, *d_fact[2]{}, *d_ffn_part[2]{}, *d_ffn_sum[2]{};
    __half *d_logits[2]{};
    std::vector<__half> h_logits_all;

    // v1.8.5: Coherent Host-Mapped буферы Top-16 (Zero-CPU DFlash-2).
    // compute_batch_topk16_from_hidden пишет финальные слитые top-16 кандидатов сюда;
    // dflash_lattice_walk_kernel на GPU0 читает их zero-copy по PCIe (без hipMemcpyAsync H2D).
    // hipHostMallocMapped | hipHostMallocCoherent — когерентно с L1/L2 обеих карт (инвариант 15).
    int* h_topk_ids[2] = {nullptr, nullptr};      // [16 * 16] слитые ID кандидатов
    float* h_topk_vals[2] = {nullptr, nullptr};   // [16 * 16] значения (unary scores) кандидатов

    // --- Speculative decoding: съём hidden_states целевых слоёв {2,14,26,38,50} ---
    static constexpr int NUM_TARGET_LAYERS = 5;
    static constexpr int TARGET_LAYERS[NUM_TARGET_LAYERS] = {2, 14, 26, 38, 50};
    __half *d_hidden_snap[2]{};  // [NUM_TARGET_LAYERS * HIDDEN_SIZE] на каждый GPU
    std::vector<__half> h_hidden_snap;
    std::vector<__half> h_emb_all;  // host-копия для драфтера
    bool capture_hidden = false;  // флаг: включать ли съём в forward_token

    // Батч-буферы для верификации (bs=7..16)
    static constexpr int MAX_VERIFY_BATCH = 256;
    __half *d_x_batch[2]{};
    int *d_toks_batch[2]{};
    const __half* d_emb_full[2][2] = {{nullptr}};   // [MAX_VERIFY_BATCH * HIDDEN_SIZE]
    __half *d_h_batch[2]{};   // [MAX_VERIFY_BATCH * HIDDEN_SIZE]
    __half *d_q_batch[2]{};   // [MAX_VERIFY_BATCH * 2048]
    __half *d_k_batch[2]{};   // [MAX_VERIFY_BATCH * 128]
    __half *d_v_batch[2]{};   // [MAX_VERIFY_BATCH * 128]
    __half *d_gate_batch[2]{}; // [MAX_VERIFY_BATCH * 2048]
    __half *d_attn_act_batch[2]{}; // [MAX_VERIFY_BATCH * 2048]
    float *d_attn_split_max[2]{};  // [MAX_VERIFY_BATCH * 16 * 16] partial_max (sdot4 Split-K)
    float *d_attn_split_sum[2]{};  // [MAX_VERIFY_BATCH * 16 * 16] partial_sum (sdot4 Split-K)
    float *d_attn_split_acc[2]{};  // [MAX_VERIFY_BATCH * 16 * 16 * 128] partial_acc (sdot4 Split-K)
    __half *d_attn_part_batch[2]{}, *d_attn_sum_batch[2]{};
    __half *d_fgate_batch[2]{}, *d_fup_batch[2]{}, *d_fact_batch[2]{};
    __half *d_ffn_part_batch[2]{}, *d_ffn_sum_batch[2]{};
    __half *d_logits_batch[2]{};
    float *d_topk_pvals[2]{}, *d_topk_vals[2]{};
    int *d_topk_pids[2]{}, *d_topk_ids[2]{}; // [MAX_VERIFY_BATCH * vocab_per_shard]
    std::vector<__half> h_logits_batch; // host: [MAX_VERIFY_BATCH * VOCAB_SIZE]

    // sdot4 Split-K Flash-Decoding для 13 Global-слоёв на длинном контексте (> 2K), batch_size < 32.
    // stage1: gridDim.x = n_kv_heads * (gqa/4) = 4, gridDim.y = batch_size, gridDim.z = num_splits; blockDim.x = 512 (8 волн, active lanes 0..31)
    // stage2: gridDim.x = n_q_heads = 16, gridDim.y = batch_size; blockDim.x = 128 (редукция сплитов + Swish/Sigmoid gating)
    inline void launch_gated_attn_splitk(
        int d, int batch_size, int attn_len_base, int max_slots,
        const __half* q, const int8_t* k_cache, const int8_t* v_cache, const __half* gate, __half* out,
        float* split_max, float* split_sum, float* split_acc, hipStream_t stream,
        const int* block_table = nullptr, int page_mask = 0
    ) {
        int seq_max = attn_len_base + batch_size;
        // Кэшированная проверка GLIM_NO_SPLITK=1: принудительно 1-головый 8-волновой fast-path
        // (A/B-замер Split-K vs без него без перекомпиляции). Инициализируется один раз.
        static const bool no_splitk = []{
            const char* e = std::getenv("GLIM_NO_SPLITK");
            return e != nullptr && std::atoi(e) == 1;
        }();
        // Fast-path: восстановленный 1-головый 8-волновой kernel (char2, 0 лишнего LDS)
        // для Prefill (batch_size >= 32) и короткого контекста / всех 39 SWA-слоёв (seq_max <= 2048).
        // v2.0.2: A/B тест на 5146 токенах кода доказал, что sdot4 Split-K быстрее char2 на +14% (22.70 vs 19.93 tok/s)
        if (no_splitk || batch_size >= 32 || seq_max <= 2048) {
            hipLaunchKernelGGL(gated_attn_batch_f16_kernel,
                dim3(16, batch_size), dim3(512), 0, stream,
                q, k_cache, v_cache, gate, out, 16, 1, attn_len_base, max_slots, block_table, page_mask);
            return;
        }
        // Split-K только для 13 Global-слоёв на длинном контексте (> 2K), batch_size < 32.
        // v3.0.0 (Задача A): num_splits = clamp((128 + 16*batch - 1) / (16*batch), 2, 16)
        // и <= (seq_max + 255) / 256. Full-Wave64 FP32 Q × uint2 Q8_0 K/V Split-K.
        int num_splits = std::min(std::max((128 + 16 * batch_size - 1) / (16 * batch_size), 2), 16);
        num_splits = std::min(num_splits, (seq_max + 255) / 256);
        hipLaunchKernelGGL(gated_attn_splitk_uint2_stage1_kernel,
            dim3(16, batch_size, num_splits), dim3(512), 0, stream,
            q, k_cache, v_cache, split_max, split_sum, split_acc, 16, 1, attn_len_base, max_slots, num_splits, block_table, page_mask);
        hipLaunchKernelGGL(gated_attn_splitk_stage2_kernel,
            dim3(16, batch_size), dim3(128), 0, stream,
            split_max, split_sum, split_acc, gate, out, 16, num_splits);
    }

    void load_shard(const std::string& path, int gpu_id) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[engine] Cannot open %s\n", path.c_str()); std::exit(1); }

        auto& sw = shards[gpu_id];
        f.read(reinterpret_cast<char*>(&sw.header), sizeof(GlimHeader));
        num_layers = sw.header.num_layers;
        sw.layers.resize(num_layers);

        std::vector<GlimTensorInfo> infos(sw.header.num_tensors);
        f.read(reinterpret_cast<char*>(infos.data()), infos.size() * sizeof(GlimTensorInfo));

        std::vector<uint8_t> buf;
        for (const auto& info : infos) {
            buf.resize(info.size_bytes);
            f.seekg(info.offset, std::ios::beg);
            f.read(reinterpret_cast<char*>(buf.data()), info.size_bytes);

            // Патч 1.4.2b: распаковка BlockQ4W64Disk (34 байта) -> BlockQ4W64 (36 байт, выравнивание для 32-битных загрузок)
            void* d_ptr = nullptr;
            size_t upload_size = info.size_bytes;
            std::vector<BlockQ4W64> aligned_buf;
            if (info.dtype == static_cast<uint32_t>(GlimDType::Q4_W64)) {
                const BlockQ4W64Disk* disk = reinterpret_cast<const BlockQ4W64Disk*>(buf.data());
                size_t num_blocks = info.size_bytes / sizeof(BlockQ4W64Disk);
                aligned_buf.resize(num_blocks);
                for (size_t i = 0; i < num_blocks; ++i) {
                    aligned_buf[i].d_fp16 = disk[i].d_fp16;
                    aligned_buf[i].pad = 0;
                    std::memcpy(aligned_buf[i].qs, disk[i].qs, 32);
                }
                upload_size = aligned_buf.size() * sizeof(BlockQ4W64);
            }

            GLIM_HIP_CHECK(hipMalloc(&d_ptr, upload_size));
            if (info.dtype == static_cast<uint32_t>(GlimDType::Q4_W64)) {
                GLIM_HIP_CHECK(hipMemcpy(d_ptr, aligned_buf.data(), upload_size, hipMemcpyHostToDevice));
            } else {
                GLIM_HIP_CHECK(hipMemcpy(d_ptr, buf.data(), info.size_bytes, hipMemcpyHostToDevice));
            }
            sw.all_allocs.push_back(d_ptr);

            std::string name(info.name);
            if (name == "token_embd.weight") sw.token_embd = (const __half*)d_ptr;
            else if (name == "output_norm.weight") sw.output_norm = (const float*)d_ptr;
            else if (name == "output.weight") sw.output_head = (const BlockQ4W64*)d_ptr;
            else if (name.rfind("blk.", 0) == 0) {
                int dot2 = name.find('.', 4);
                int lid = std::stoi(name.substr(4, dot2 - 4));
                std::string suf = name.substr(dot2 + 1);
                auto& L = sw.layers[lid];
                if (suf == "attn_norm.weight") L.attn_norm = (const float*)d_ptr;
                else if (suf == "post_attention_norm.weight") L.post_attn_norm = (const float*)d_ptr;
                else if (suf == "ffn_norm.weight") L.ffn_norm = (const float*)d_ptr;
                else if (suf == "post_ffw_norm.weight") L.post_ffw_norm = (const float*)d_ptr;
                else if (suf == "attn_q_norm.weight") L.q_norm = (const float*)d_ptr;
                else if (suf == "attn_k_norm.weight") L.k_norm = (const float*)d_ptr;
                else if (suf == "attn_q.weight") L.attn_q = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_k.weight") L.attn_k = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_v.weight") L.attn_v = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_gate.weight") L.attn_gate = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_output.weight") L.attn_out = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_gate.weight") L.ffn_gate = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_up.weight") L.ffn_up = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_down.weight") L.ffn_down = (const BlockQ4W64*)d_ptr;
            }
        }
        printf("[engine] Loaded %s onto GPU%d (%d layers)\n", path.c_str(), gpu_id, num_layers);
    }

    int* d_cur_pos[2] = {nullptr, nullptr};
    hipGraphExec_t g_attn_exec[8][52][2] = {{{nullptr}}};
    hipGraphExec_t g_ffn_exec[8][52][2] = {{{nullptr}}};
    hipGraphExec_t g_head_exec[8][2] = {{nullptr}};
    // HIP Graph для 52-слойного цикла forward_speculative при batch_size == 4.
    // v1.7.0: два независимых одноплатных графа (один на каждый GPU) для захвата без hipEventRecord.
    hipGraphExec_t g_spec4_gpu_exec[2] = {nullptr, nullptr};
    bool g_spec4_gpu_captured[2] = {false, false};
    // HIP Graph для 52-слойного цикла forward_speculative при batch_size == 8
    // (7 draft + 1 anchor = 8 токенов за один проход pf8-ядер по весам).
    hipGraphExec_t g_spec8_exec = nullptr;
    bool g_spec8_captured = false;
    // Событие для присоединения хвостовой работы streams[1] к streams[0] при захвате HIP Graph
    hipEvent_t graph_join_ev = nullptr;

    void init(const std::string& weights_dir, int global_ctx = 131072) {
        load_shard(weights_dir + "/main_shard0.glim", 0);
        load_shard(weights_dir + "/main_shard1.glim", 1);

        comm.init(2, MAX_VERIFY_BATCH * HIDDEN_SIZE);
        size_t emb_half_bytes = static_cast<size_t>(vocab_per_shard) * HIDDEN_SIZE * sizeof(__half);
        std::vector<__half> tmp_emb(static_cast<size_t>(vocab_per_shard) * HIDDEN_SIZE);
        for (int d = 0; d < 2; ++d) {
            d_emb_full[d][d] = shards[d].token_embd;
            __half* peer_copy = nullptr;
            GLIM_HIP_CHECK(hipSetDevice(1 - d));
            GLIM_HIP_CHECK(hipMemcpy(tmp_emb.data(), shards[1 - d].token_embd, emb_half_bytes, hipMemcpyDeviceToHost));
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMalloc(&peer_copy, emb_half_bytes));
            GLIM_HIP_CHECK(hipMemcpy(peer_copy, tmp_emb.data(), emb_half_bytes, hipMemcpyHostToDevice));
            d_emb_full[d][1 - d] = peer_copy;
        }
        h_logits_all.resize(VOCAB_SIZE);

        // v1.8.5: Coherent Host-Mapped буферы Top-16 (Zero-CPU DFlash-2).
        // 16*16 = 256 слотов (max 5 позиций черновика * 16 кандидатов + запас).
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_topk_ids[d]), 16 * 16 * sizeof(int), hipHostMallocMapped | hipHostMallocCoherent));
            GLIM_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_topk_vals[d]), 16 * 16 * sizeof(float), hipHostMallocMapped | hipHostMallocCoherent));
        }

        for (int d = 0; d < 2; ++d) {
            kv[d].init(d, num_layers, global_ctx);
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamCreate(&streams[d]));
            GLIM_HIP_CHECK(hipMalloc(&d_cur_pos[d], sizeof(int)));
            GLIM_HIP_CHECK(hipMalloc(&d_x[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_h[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_q[d], 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_k[d], 128 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_v[d], 128 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_gate[d], 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_act[d], 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_part[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_sum[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fgate[d], 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fup[d], 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fact[d], 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_part[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_sum[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_logits[d], vocab_per_shard * sizeof(__half)));

            // Speculative: hidden snapshot + batch buffers
            GLIM_HIP_CHECK(hipMalloc(&d_hidden_snap[d], MAX_VERIFY_BATCH * NUM_TARGET_LAYERS * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_x_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_toks_batch[d], MAX_VERIFY_BATCH * sizeof(int)));
            GLIM_HIP_CHECK(hipMalloc(&d_h_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_q_batch[d], MAX_VERIFY_BATCH * 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_k_batch[d], MAX_VERIFY_BATCH * 128 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_v_batch[d], MAX_VERIFY_BATCH * 128 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_gate_batch[d], MAX_VERIFY_BATCH * 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_act_batch[d], MAX_VERIFY_BATCH * 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_split_max[d], MAX_VERIFY_BATCH * 16 * 16 * sizeof(float)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_split_sum[d], MAX_VERIFY_BATCH * 16 * 16 * sizeof(float)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_split_acc[d], MAX_VERIFY_BATCH * 16 * 16 * 128 * sizeof(float)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_part_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_sum_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fgate_batch[d], MAX_VERIFY_BATCH * 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fup_batch[d], MAX_VERIFY_BATCH * 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fact_batch[d], MAX_VERIFY_BATCH * 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_up_batch[d], MAX_VERIFY_BATCH * 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_x_q8_tp[d], MAX_VERIFY_BATCH * (HIDDEN_SIZE / 64) * sizeof(BlockQ8W64)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_q8_tp[d], MAX_VERIFY_BATCH * (2048 / 64) * sizeof(BlockQ8W64)));
            GLIM_HIP_CHECK(hipMalloc(&d_fact_q8_tp[d], MAX_VERIFY_BATCH * (9984 / 64) * sizeof(BlockQ8W64)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_part_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_sum_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_logits_batch[d], MAX_VERIFY_BATCH * vocab_per_shard * sizeof(__half)));
            // v1.5.1: частичные argmax от gemm_q4_q8_2row_argmax_kernel —
            // grid_lm = (vocab_per_shard + 7) / 8 = 12628 частей на токен.
            // Запас: MAX_VERIFY_BATCH * 16384 >= 256 * 12628 элементов.
            GLIM_HIP_CHECK(hipMalloc(&d_topk_pvals[d], MAX_VERIFY_BATCH * 16384 * sizeof(float)));
            GLIM_HIP_CHECK(hipMalloc(&d_topk_pids[d], MAX_VERIFY_BATCH * 16384 * sizeof(int)));
            GLIM_HIP_CHECK(hipMalloc(&d_topk_vals[d], MAX_VERIFY_BATCH * 16 * sizeof(float)));
            GLIM_HIP_CHECK(hipMalloc(&d_topk_ids[d], MAX_VERIFY_BATCH * 16 * sizeof(int)));
        }
        // Событие для join хвостовой работы streams[1] в streams[0] при захвате HIP Graph
        GLIM_HIP_CHECK(hipSetDevice(1));
        GLIM_HIP_CHECK(hipEventCreateWithFlags(&graph_join_ev, hipEventDisableTiming));
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            rocblas_create_handle(&blas_handles[d]);
            rocblas_set_stream(blas_handles[d], streams[d]);
            GLIM_HIP_CHECK(hipMalloc(&d_w_f16[d], static_cast<size_t>(9984) * HIDDEN_SIZE * sizeof(__half)));
        }
        h_hidden_snap.resize(MAX_VERIFY_BATCH * NUM_TARGET_LAYERS * HIDDEN_SIZE);
        h_logits_batch.resize(MAX_VERIFY_BATCH * VOCAB_SIZE);
    }

    inline void gemm_prefill_rocblas(int d, const BlockQ4W64* w, const __half* x_f16, __half* y_f16, int rows, int cols, int count) {
        int total_blocks = (rows * cols) >> 6;
        hipLaunchKernelGGL(dequant_q4_w64_to_f16_kernel, dim3((total_blocks + 3) / 4), dim3(256), 0, streams[d], w, d_w_f16[d], total_blocks);
        float alpha = 1.0f, beta = 0.0f;
        rocblas_gemm_ex(blas_handles[d], rocblas_operation_transpose, rocblas_operation_none,
                        rows, count, cols, &alpha,
                        d_w_f16[d], rocblas_datatype_f16_r, cols,
                        x_f16, rocblas_datatype_f16_r, cols,
                        &beta, y_f16, rocblas_datatype_f16_r, rows,
                        y_f16, rocblas_datatype_f16_r, rows,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    }

    inline void gemv(const BlockQ4W64* w, const __half* x, __half* y, int rows, int cols, hipStream_t s) {
        hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((rows + 3) / 4), dim3(256), 0, s, w, x, y, rows, cols);
    }

    int forward_token(int token_id) {
        // v1.7.2: begin_step — увеличивает host_gen на 104 и копирует step_base в d_step_gen
        comm.begin_step(streams);
        int pos = kv[0].cur_seq_len;
        int owner = (token_id < vocab_per_shard) ? 0 : 1;
        int local_tok = (owner == 0) ? token_id : (token_id - vocab_per_shard);

        std::vector<__half> emb_buf(HIDDEN_SIZE);
        GLIM_HIP_CHECK(hipSetDevice(owner));
        GLIM_HIP_CHECK(hipMemcpy(emb_buf.data(), shards[owner].token_embd + static_cast<size_t>(local_tok) * HIDDEN_SIZE,
                                 HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost));
        double sq_sum = 0.0;
        for (int k = 0; k < HIDDEN_SIZE; ++k) {
            double v = __half2float(emb_buf[k]);
            sq_sum += v * v;
        }
        float inv_emb_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / HIDDEN_SIZE) + RMS_EPS);
        for (int k = 0; k < HIDDEN_SIZE; ++k) {
            emb_buf[k] = __float2half(__half2float(emb_buf[k]) * inv_emb_rms);
        }
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_x[d], emb_buf.data(), HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice, streams[d]));
        }

        // v3.1.2: PagedKV — гарантировать страницы под позицию pos на ОБЕИХ GPU.
        // mapped_pages — член каждого инстанса (общий для prefill/decode/spec).
        // Граничная страница decode получает уникальный sentinel-хеш внутри
        // ensure_pages_for_range (не hash=0, который схлопывал все страницы в одну).
        {
            bool ok0 = kv[0].ensure_pages_for_range(pos + 1, pos, {}) >= 0;
            bool ok1 = kv[1].ensure_pages_for_range(pos + 1, pos, {}) >= 0;
            if (ok0 && ok1) {
                kv[0].upload_all_block_tables();
                kv[1].upload_all_block_tables();
            }
        }

        for (int i = 0; i < num_layers; ++i) {
            // Съём hidden_states для драфтера DFlash (слои {2,14,26,38,50})
            if (capture_hidden) {
                for (int t = 0; t < NUM_TARGET_LAYERS; ++t) {
                    if (TARGET_LAYERS[t] == i) {
                        for (int d = 0; d < 2; ++d) {
                            GLIM_HIP_CHECK(hipSetDevice(d));
                            // Копируем d_x[d] (residual после слоя i) в d_hidden_snap[d][t*HIDDEN_SIZE]
                            GLIM_HIP_CHECK(hipMemcpyAsync(
                                d_hidden_snap[d] + t * HIDDEN_SIZE, d_x[d],
                                HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice, streams[d]));
                        }
                    }
                }
            }
            int write_slot = kv[0].get_write_slot(i, pos);
            int max_slots = kv[0].layers[i].max_slots;
            // C1: единый Q8 KV-кэш — batch-ядра с batch_size=1 вместо устаревших
            // FP16 decode-ядер (qk_norm_rope_kv_cache_kernel писал 256B FP16 в
            // 132-байтный Q8-слот -> переполнение буфера HybridKVCache).
            // seq_len для gated_attn_batch_f16_kernel = attn_len_base + b + 1,
            // при b=0 это ровно get_attn_len(i) + 1 — та же семантика, что и у
            // decode-ядра (включая SWA: get_attn_len уже ограничен SWA_WINDOW).
            int attn_len_base = kv[0].get_attn_len(i);
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                // v3.1.1: PagedKV — ring-safe block_table + page_mask для ядра записи KV
                const int* bt = kv[d].layers[i].d_block_table;
                int pm = kv[d].layers[i].page_mask;
                hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(1), dim3(256), 0, streams[d], d_x[d], L.attn_norm, d_h[d], HIDDEN_SIZE, RMS_EPS);
                hipLaunchKernelGGL(fused_qkvg_q4_w64_kernel, dim3((4352 + 3) / 4), dim3(256), 0, streams[d],
                    L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_h[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], d_gate_batch[d], 2048, 128, 2048, HIDDEN_SIZE, 1);

                // Раскладка d_q_batch/d_k_batch/d_v_batch/d_gate_batch при batch=1
                // идентична d_q/d_k/d_v/d_gate: [Q(2048), K(128), V(128), Gate(2048)].
                hipLaunchKernelGGL(qk_norm_rope_kv_batch_kernel, dim3(17, 1), dim3(64), 0, streams[d],
                    d_q_batch[d], d_k_batch[d], d_v_batch[d], L.q_norm, L.k_norm, kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool,
                    16, 1, pos, write_slot, max_slots, ROPE_THETA, RMS_EPS, bt, pm);

                // Q8-чтение KV (int8 + per-slot scale) — 132B/слот, как в prefill и spec.
                // Split-K Flash-Decoding для batch_size < 32 (загружает все 64 CU)
                launch_gated_attn_splitk(d, 1, attn_len_base, max_slots,
                    d_q_batch[d], kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool, d_gate_batch[d], d_attn_act_batch[d],
                    d_attn_split_max[d], d_attn_split_sum[d], d_attn_split_acc[d], streams[d], bt, pm);

                gemv(L.attn_out, d_attn_act_batch[d], d_attn_part[d], HIDDEN_SIZE, 2048, streams[d]);
            }

            comm.allreduce_fp16(d_attn_part, d_attn_sum, HIDDEN_SIZE, streams, i * 2);

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                    d_attn_sum[d], L.post_attn_norm, d_x[d], L.ffn_norm, d_h[d], HIDDEN_SIZE, RMS_EPS);

                hipLaunchKernelGGL(fused_gate_up_swiglu_q4_w64_kernel, dim3((9984 + 3) / 4), dim3(256), 0, streams[d],
                    L.ffn_gate, L.ffn_up, d_h[d], d_fact[d], 9984, HIDDEN_SIZE, 1);
                gemv(L.ffn_down, d_fact[d], d_ffn_part[d], HIDDEN_SIZE, 9984, streams[d]);
            }

            comm.allreduce_fp16(d_ffn_part, d_ffn_sum, HIDDEN_SIZE, streams, i * 2 + 1);

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                    d_ffn_sum[d], L.post_ffw_norm, d_x[d], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS);
            }

        }

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                d_x[d], shards[d].output_norm, d_h[d], HIDDEN_SIZE, RMS_EPS);
            gemv(shards[d].output_head, d_h[d], d_logits[d], vocab_per_shard, HIDDEN_SIZE, streams[d]);
            hipLaunchKernelGGL(apply_logit_scale_softcap_kernel, dim3((vocab_per_shard + 255) / 256), dim3(256), 0, streams[d],
                d_logits[d], vocab_per_shard, LOGIT_SCALE, LOGIT_SOFTCAP);
            GLIM_HIP_CHECK(hipMemcpyAsync(h_logits_all.data() + d * vocab_per_shard, d_logits[d],
                vocab_per_shard * sizeof(__half), hipMemcpyDeviceToHost, streams[d]));
        }

        if (capture_hidden) {
            h_hidden_snap.resize(NUM_TARGET_LAYERS * HIDDEN_SIZE);
            GLIM_HIP_CHECK(hipSetDevice(0));
            GLIM_HIP_CHECK(hipMemcpyAsync(h_hidden_snap.data(), d_hidden_snap[0],
                NUM_TARGET_LAYERS * HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost, streams[0]));
        }

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
        }

        kv[0].cur_seq_len++;
        kv[1].cur_seq_len++;

        int best_id = 0;
        float best_val = -1e30f;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            float val = __half2float(h_logits_all[v]);
            if (val > best_val) { best_val = val; best_id = v; }
        }
        return best_id;
    }

    // ------------------------------------------------------------------------
    // Вспомогательные методы для DFlashDrafter (эмбеддинг без norm и LM Head TP=2)
    // ------------------------------------------------------------------------
    const __half* get_raw_token_embd_dev0_ptr(int token_id) const {
        return (token_id < vocab_per_shard)
            ? (d_emb_full[0][0] + static_cast<size_t>(token_id) * HIDDEN_SIZE)
            : (d_emb_full[0][1] + static_cast<size_t>(token_id - vocab_per_shard) * HIDDEN_SIZE);
    }

    void get_raw_token_embd(int token_id, std::vector<__half>& out) {
        out.resize(HIDDEN_SIZE);
        int owner = (token_id < vocab_per_shard) ? 0 : 1;
        int local_tok = (owner == 0) ? token_id : (token_id - vocab_per_shard);
        GLIM_HIP_CHECK(hipSetDevice(owner));
        GLIM_HIP_CHECK(hipMemcpy(out.data(), shards[owner].token_embd + static_cast<size_t>(local_tok) * HIDDEN_SIZE,
                                 HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost));
    }

    const __half* d_gpu0_topk_src = nullptr;
    void compute_batch_topk16_from_hidden(const __half* h_host, int count,
                                          std::vector<std::vector<int>>& out_ids,
                                          std::vector<std::vector<float>>& out_vals) {
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            if (d == 0 && d_gpu0_topk_src != nullptr) {
                GLIM_HIP_CHECK(hipMemcpyAsync(d_x_batch[0], d_gpu0_topk_src, static_cast<size_t>(count) * HIDDEN_SIZE * sizeof(__half),
                                              hipMemcpyDeviceToDevice, streams[0]));
            } else {
                GLIM_HIP_CHECK(hipMemcpyAsync(d_x_batch[d], h_host, static_cast<size_t>(count) * HIDDEN_SIZE * sizeof(__half),
                                              hipMemcpyHostToDevice, streams[d]));
            }
            if (count >= 2 && count <= 4) {
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_x_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((vocab_per_shard + 7) / 8, (count + 3) / 4), dim3(256), 0, streams[d],
                                   shards[d].output_head, d_x_q8_tp[d], d_logits_batch[d], vocab_per_shard, HIDDEN_SIZE, count);
            } else if (count >= 5 && count <= 8) {
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_x_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((vocab_per_shard + 7) / 8, (count + 7) / 8), dim3(256), 0, streams[d],
                                   shards[d].output_head, d_x_q8_tp[d], d_logits_batch[d], vocab_per_shard, HIDDEN_SIZE, count);
            } else {
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((vocab_per_shard + 3) / 4), dim3(256), 0, streams[d],
                                   shards[d].output_head, d_x_batch[d], d_logits_batch[d], vocab_per_shard, HIDDEN_SIZE, count);
            }
            // v2.3.0: возврат dflash_softcap_post = before_correction (softcap_post = false) —
            // apply_logit_scale_softcap_kernel (LOGIT_SCALE + tanh) применяется к логитам
            // ДО Top-16. Замер llama-muse-совместимого after_correction (2.61–2.84 tok/step,
            // 56+ tok/s) подтвердил преимущество before_correction на Muse-Glimmer-1.5-30B.
            hipLaunchKernelGGL(apply_logit_scale_softcap_kernel,
                               dim3((count * vocab_per_shard + 255) / 256), dim3(256), 0, streams[d],
                               d_logits_batch[d], count * vocab_per_shard, LOGIT_SCALE, LOGIT_SOFTCAP);
            hipLaunchKernelGGL(dflash_shard_topk16_stage1_kernel, dim3(32, count), dim3(256), 0, streams[d],
                               d_logits_batch[d], d_topk_pvals[d], d_topk_pids[d], vocab_per_shard, d * vocab_per_shard);
            hipLaunchKernelGGL(dflash_shard_topk16_stage2_kernel, dim3(1, count), dim3(256), 0, streams[d],
                               d_topk_pvals[d], d_topk_pids[d], d_topk_vals[d], d_topk_ids[d], 32 * 16);
        }

        float h_vals[2][MAX_VERIFY_BATCH * 16];
        int h_ids[2][MAX_VERIFY_BATCH * 16];
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
            GLIM_HIP_CHECK(hipMemcpy(h_vals[d], d_topk_vals[d], count * 16 * sizeof(float), hipMemcpyDeviceToHost));
            GLIM_HIP_CHECK(hipMemcpy(h_ids[d], d_topk_ids[d], count * 16 * sizeof(int), hipMemcpyDeviceToHost));
        }

        for (int b = 0; b < count; ++b) {
            int i0 = 0, i1 = 0;
            for (int k = 0; k < 16; ++k) {
                float v0 = h_vals[0][b * 16 + i0];
                float v1 = h_vals[1][b * 16 + i1];
                if (v0 >= v1) {
                    out_vals[b][k] = v0; out_ids[b][k] = h_ids[0][b * 16 + i0]; i0++;
                } else {
                    out_vals[b][k] = v1; out_ids[b][k] = h_ids[1][b * 16 + i1]; i1++;
                }
                // v1.8.5: Zero-CPU — пишем слитый top-16 в Coherent Host-Mapped буфер,
                // откуда dflash_lattice_walk_kernel на GPU0 читает его zero-copy (без H2D).
                if (b < 16 && h_topk_ids[0] != nullptr && h_topk_vals[0] != nullptr) {
                    h_topk_ids[0][b * 16 + k] = out_ids[b][k];
                    h_topk_vals[0][b * 16 + k] = out_vals[b][k];
                }
            }
        }
    }

    void compute_batch_logits_from_hidden(const __half* h_host, int count, std::vector<__half>& out_logits) {
        out_logits.resize(static_cast<size_t>(count) * VOCAB_SIZE);
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_x_batch[d], h_host, static_cast<size_t>(count) * HIDDEN_SIZE * sizeof(__half),
                                          hipMemcpyHostToDevice, streams[d]));
            hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((vocab_per_shard + 3) / 4), dim3(256), 0, streams[d],
                               shards[d].output_head, d_x_batch[d], d_logits_batch[d],
                               vocab_per_shard, HIDDEN_SIZE, count);
            hipLaunchKernelGGL(apply_logit_scale_softcap_kernel,
                               dim3((count * vocab_per_shard + 255) / 256), dim3(256), 0, streams[d],
                               d_logits_batch[d], count * vocab_per_shard, LOGIT_SCALE, LOGIT_SOFTCAP);
        }
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
            std::vector<__half> shard_buf(static_cast<size_t>(count) * vocab_per_shard);
            GLIM_HIP_CHECK(hipMemcpy(shard_buf.data(), d_logits_batch[d],
                                     shard_buf.size() * sizeof(__half), hipMemcpyDeviceToHost));
            for (int b = 0; b < count; ++b) {
                std::memcpy(out_logits.data() + static_cast<size_t>(b) * VOCAB_SIZE + d * vocab_per_shard,
                            shard_buf.data() + static_cast<size_t>(b) * vocab_per_shard,
                            vocab_per_shard * sizeof(__half));
            }
        }
    }


    int forward_prefill_chunk(const int* toks, int count, bool compute_next_tok) {
        // v1.7.2: begin_step — увеличивает host_gen на 104 и копирует step_base в d_step_gen
        comm.begin_step(streams);
        int base_pos = kv[0].cur_seq_len;

        // v3.1.2: PagedKV — построить FNV-1a цепочку хешей 16-токенных страниц чанка
        // и гарантировать маппинг страниц под [base_pos, base_pos + count) на ОБЕИХ GPU.
        // chunk_hashes индексируются ОТ base_pos (ensure_pages_for_range вычисляет
        // chunk_page = p - base_pos/16). mapped_pages — член каждого инстанса.
        std::vector<uint64_t> chunk_hashes;
        {
            chunk_hashes.reserve(count / 16 + 1);
            uint64_t h = 0xcbf29ce484222325ULL;
            // v3.4.4 (audit fix): условие `p * 16 < count` хешировало только ПЕРВУЮ страницу
            // чанка (p=16 → 256 < count уже ложь) — страницы 1..15 получали sentinel-хеш
            // и никогда не переиспользовались prefix-кэшем. Теперь хешируются все count/16 страниц.
            for (int p = 0; p < count; p += 16) {
                int page_buf[16] = {};
                for (int j = 0; j < 16 && p + j < count; ++j) page_buf[j] = toks[p + j];
                h = PagedKVCache::hash_kv_page(h, page_buf);
                chunk_hashes.push_back(h);
            }
            bool ok0 = kv[0].ensure_pages_for_range(base_pos + count, base_pos, chunk_hashes) >= 0;
            bool ok1 = kv[1].ensure_pages_for_range(base_pos + count, base_pos, chunk_hashes) >= 0;
            if (ok0 && ok1) {
                kv[0].upload_all_block_tables();
                kv[1].upload_all_block_tables();
            }
        }

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_toks_batch[d], toks, count * sizeof(int), hipMemcpyHostToDevice, streams[d]));
            hipLaunchKernelGGL(embed_lookup_rmsnorm_kernel, dim3(count), dim3(256), 0, streams[d],
                               d_emb_full[d][0], d_emb_full[d][1], d_toks_batch[d], d_x_batch[d], vocab_per_shard, HIDDEN_SIZE, RMS_EPS);
        }
        for (int i = 0; i < num_layers; ++i) {
            if (capture_hidden) {
                for (int t = 0; t < NUM_TARGET_LAYERS; ++t) if (TARGET_LAYERS[t] == i) {
                    GLIM_HIP_CHECK(hipSetDevice(0));
                    for (int b = 0; b < count; ++b) {
                        size_t dst_off = (static_cast<size_t>(b) * NUM_TARGET_LAYERS + t) * HIDDEN_SIZE;
                        GLIM_HIP_CHECK(hipMemcpyAsync(d_hidden_snap[0] + dst_off, d_x_batch[0] + static_cast<size_t>(b) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice, streams[0]));
                    }
                }
            }
            int attn_len_base = kv[0].get_attn_len(i), write_slot_base = kv[0].get_write_slot(i, base_pos), max_slots = kv[0].layers[i].max_slots;
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                // v3.1.1: PagedKV — ring-safe block_table + page_mask
                const int* bt = kv[d].layers[i].d_block_table;
                int pm = kv[d].layers[i].page_mask;
                if (count >= 32) {
                    // v3.4.5: восстановлена эталонная цепочка v3.2.0 (b50a229) —
                    // rmsnorm_f16 + quantize_f16_to_q8_w64 + 4× gemm_q4_q8_mmq_32x32 (Q/K/V/Gate).
                    // v3.3.0 fused_rmsnorm_quantize_q8 + fused_qkvg_mmq_32x32 дали численное
                    // расхождение (1.06 tok/step на 4K) из-за uint2-чтения X по 68-байтному
                    // BlockQ8W64 в MMQ-ядрах. Эталон v3.2.0 давал 2.13 tok/step (30.64 tok/s).
                    hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(count), dim3(256), 0, streams[d], d_x_batch[d], L.attn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);
                    hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((2048 + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.attn_q, d_x_q8_tp[d], d_q_batch[d], 2048, HIDDEN_SIZE, count);
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((128 + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.attn_k, d_x_q8_tp[d], d_k_batch[d], 128, HIDDEN_SIZE, count);
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((128 + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.attn_v, d_x_q8_tp[d], d_v_batch[d], 128, HIDDEN_SIZE, count);
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((2048 + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.attn_gate, d_x_q8_tp[d], d_gate_batch[d], 2048, HIDDEN_SIZE, count);
                } else {
                    hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(count), dim3(256), 0, streams[d], d_x_batch[d], L.attn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);
                    if (count >= 2) {
                        // v2.0.2: A/B тест на 5146 токенах — 2row_pf8 (127.8 tok/s)优于 rocBLAS FP16 в TP=2 без P2P
                        // многократный деквант Q4 -> FP16 для rocBLAS даёт те же ~127 tok/s при большем расходе памяти
                        hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                        hipLaunchKernelGGL(fused_qkvg_2row_pf8_kernel, dim3((4352 + 7) / 8, (count + 7) / 8), dim3(256), 0, streams[d], L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_x_q8_tp[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], d_gate_batch[d], 2048, 128, 2048, HIDDEN_SIZE, count);
                    } else {
                        hipLaunchKernelGGL(fused_qkvg_q4_w64_kernel, dim3((4352 + 3) / 4), dim3(256), 0, streams[d], L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_h_batch[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], d_gate_batch[d], 2048, 128, 2048, HIDDEN_SIZE, 1);
                    }
                }
                hipLaunchKernelGGL(qk_norm_rope_kv_batch_kernel, dim3(17, count), dim3(64), 0, streams[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], L.q_norm, L.k_norm, kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool, 16, 1, base_pos, write_slot_base, max_slots, ROPE_THETA, RMS_EPS, bt, pm);
                // Единый диспетчер: fast-path (1-головый 8-волновой kernel) для count >= 32 и коротких чанков,
                // Split-K только для Global-слоёв на длинном контексте (> 2K).
                launch_gated_attn_splitk(d, count, attn_len_base, max_slots,
                    d_q_batch[d], kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool, d_gate_batch[d], d_attn_act_batch[d],
                    d_attn_split_max[d], d_attn_split_sum[d], d_attn_split_acc[d], streams[d], bt, pm);
                if (count >= 32) {
                    // v3.1.0: attn_out тоже переведён на 32×32 MMQ (6656 × 2048)
                    hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((2048 / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_attn_act_batch[d], d_attn_q8_tp[d], 2048);
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((HIDDEN_SIZE + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.attn_out, d_attn_q8_tp[d], d_attn_part_batch[d], HIDDEN_SIZE, 2048, count);
                } else if (count >= 2) {
                    // v2.0.2: проверенный 2row_pf8
                    hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((2048 / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_attn_act_batch[d], d_attn_q8_tp[d], 2048);
                    hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((HIDDEN_SIZE + 7) / 8, (count + 7) / 8), dim3(256), 0, streams[d], L.attn_out, d_attn_q8_tp[d], d_attn_part_batch[d], HIDDEN_SIZE, 2048, count);
                } else {
                    hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[d], L.attn_out, d_attn_act_batch[d], d_attn_part_batch[d], HIDDEN_SIZE, 2048, 1);
                }
            }
                        comm.allreduce_fp16(d_attn_part_batch, d_attn_sum_batch, count * HIDDEN_SIZE, streams, i * 2);
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                if (count >= 32) {
                    // v3.4.5: восстановлена эталонная цепочка v3.2.0 (b50a229) —
                    // fused_post_res_pre_norm_f16 + quantize_f16_to_q8_w64 (вместо
                    // fused_post_res_pre_norm_q8 из v3.3.0). FFN GEMM остаётся 32×32 MMQ.
                    hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(count), dim3(256), 0, streams[d], d_attn_sum_batch[d], L.post_attn_norm, d_x_batch[d], L.ffn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);
                    hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                    // v3.1.0: FFN (ffn_gate/ffn_up/ffn_down) переведены на 32×32 MMQ —
                    // тяжёлые проекции 9984×6656 и 6656×9984 (~80% FLOPS слоя)
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((9984 + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.ffn_gate, d_x_q8_tp[d], d_fact_batch[d], 9984, HIDDEN_SIZE, count);
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((9984 + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.ffn_up, d_x_q8_tp[d], d_up_batch[d], 9984, HIDDEN_SIZE, count);
                    hipLaunchKernelGGL(fused_swiglu_quantize_q8_kernel, dim3((9984 / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_fact_batch[d], d_up_batch[d], d_fact_q8_tp[d], 9984);
                    hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((HIDDEN_SIZE + 31) / 32, (count + 31) / 32), dim3(256), 0, streams[d], L.ffn_down, d_fact_q8_tp[d], d_ffn_part_batch[d], HIDDEN_SIZE, 9984, count);
                } else {
                    hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(count), dim3(256), 0, streams[d], d_attn_sum_batch[d], L.post_attn_norm, d_x_batch[d], L.ffn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);
                    if (count >= 2) {
                        // v2.0.2: проверенный 2row_pf8
                        hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((9984 + 7) / 8, (count + 7) / 8), dim3(256), 0, streams[d], L.ffn_gate, d_x_q8_tp[d], d_fact_batch[d], 9984, HIDDEN_SIZE, count);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((9984 + 7) / 8, (count + 7) / 8), dim3(256), 0, streams[d], L.ffn_up, d_x_q8_tp[d], d_up_batch[d], 9984, HIDDEN_SIZE, count);
                        hipLaunchKernelGGL(fused_swiglu_quantize_q8_kernel, dim3((9984 / 64 + 3) / 4, count), dim3(256), 0, streams[d], d_fact_batch[d], d_up_batch[d], d_fact_q8_tp[d], 9984);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((HIDDEN_SIZE + 7) / 8, (count + 7) / 8), dim3(256), 0, streams[d], L.ffn_down, d_fact_q8_tp[d], d_ffn_part_batch[d], HIDDEN_SIZE, 9984, count);
                    } else {
                        hipLaunchKernelGGL(fused_gate_up_swiglu_q4_w64_kernel, dim3((9984 + 3) / 4), dim3(256), 0, streams[d], L.ffn_gate, L.ffn_up, d_h_batch[d], d_fact_batch[d], 9984, HIDDEN_SIZE, 1);
                        hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[d], L.ffn_down, d_fact_batch[d], d_ffn_part_batch[d], HIDDEN_SIZE, 9984, 1);
                    }
                }
            }
            comm.allreduce_fp16(d_ffn_part_batch, d_ffn_sum_batch, count * HIDDEN_SIZE, streams, i * 2 + 1);
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                if (count >= 32) {
                    // v3.3.0 (Этап 2): межслоевой fused post-res (q8-вариант, nullptr —
                    // чистый residual-add; норм+квант следующего слоя в его начале).
                    hipLaunchKernelGGL(fused_post_res_pre_norm_q8_kernel, dim3(count), dim3(256), 0, streams[d], d_ffn_sum_batch[d], L.post_ffw_norm, d_x_batch[d], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS);
                } else {
                    hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(count), dim3(256), 0, streams[d], d_ffn_sum_batch[d], L.post_ffw_norm, d_x_batch[d], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS);
                }
            }
        }
        kv[0].cur_seq_len += count; kv[1].cur_seq_len += count;
        if (!compute_next_tok) {
            for (int d = 0; d < 2; ++d) { GLIM_HIP_CHECK(hipSetDevice(d)); GLIM_HIP_CHECK(hipStreamSynchronize(streams[d])); }
            return 0;
        }
        const __half* lx[2] = {d_x_batch[0] + static_cast<size_t>(count - 1) * HIDDEN_SIZE, d_x_batch[1] + static_cast<size_t>(count - 1) * HIDDEN_SIZE};
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(1), dim3(256), 0, streams[d], lx[d], shards[d].output_norm, d_h[d], HIDDEN_SIZE, RMS_EPS);
            hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((vocab_per_shard + 3) / 4), dim3(256), 0, streams[d], shards[d].output_head, d_h[d], d_logits[d], vocab_per_shard, HIDDEN_SIZE);
            hipLaunchKernelGGL(apply_logit_scale_softcap_kernel, dim3((vocab_per_shard + 255) / 256), dim3(256), 0, streams[d], d_logits[d], vocab_per_shard, LOGIT_SCALE, LOGIT_SOFTCAP);
        }
        h_logits_all.resize(VOCAB_SIZE);
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(h_logits_all.data() + d * vocab_per_shard, d_logits[d], vocab_per_shard * sizeof(__half), hipMemcpyDeviceToHost, streams[d]));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
        }
        int best_id = 0; float best_val = -1e30f;
        for (int v = 0; v < VOCAB_SIZE; ++v) { float val = __half2float(h_logits_all[v]); if (val > best_val) { best_val = val; best_id = v; } }
        return best_id;
    }


    int forward_speculative(const int cur_tok, const std::vector<int>& draft_tokens,
                            std::vector<int>& out_tokens) {
        // v1.7.2: begin_step — увеличивает host_gen на 104 и копирует step_base в d_step_gen
        comm.begin_step(streams);
        out_tokens.clear();
        int verify_pos = kv[0].cur_seq_len;
        int num_draft = static_cast<int>(draft_tokens.size());

        if (num_draft == 0 || num_draft + 1 > MAX_VERIFY_BATCH) {
            capture_hidden = true;
            int next_tok = forward_token(cur_tok);
            capture_hidden = false;
            out_tokens.push_back(next_tok);
            return 1;
        }

        int batch_size = num_draft + 1;
        std::vector<int> batch_toks(batch_size);
        batch_toks[0] = cur_tok;
        for (int i = 0; i < num_draft; ++i) batch_toks[i + 1] = draft_tokens[i];

        // v3.1.2: PagedKV — гарантировать страницы под [verify_pos, verify_pos + batch_size)
        // на ОБЕИХ GPU. Граничные страницы получают sentinel-хеш внутри ensure_pages.
        {
            bool ok0 = kv[0].ensure_pages_for_range(verify_pos + batch_size, verify_pos, {}) >= 0;
            bool ok1 = kv[1].ensure_pages_for_range(verify_pos + batch_size, verify_pos, {}) >= 0;
            if (ok0 && ok1) {
                kv[0].upload_all_block_tables();
                kv[1].upload_all_block_tables();
            }
        }

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_toks_batch[d], batch_toks.data(), batch_size * sizeof(int), hipMemcpyHostToDevice, streams[d]));
            hipLaunchKernelGGL(embed_lookup_rmsnorm_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                               d_emb_full[d][0], d_emb_full[d][1], d_toks_batch[d], d_x_batch[d], vocab_per_shard, HIDDEN_SIZE, RMS_EPS);
        }
        // Lambda-тело 52-слойного цикла. При batch_size==4 используется ptr-ядра,
        // читающие позиции из d_cur_pos, чтобы граф оставался валидным на всех шагах.
        auto run_layer_body = [&](bool use_ptr_kernels) {
            for (int i = 0; i < num_layers; ++i) {
                for (int t = 0; t < NUM_TARGET_LAYERS; ++t) {
                    if (TARGET_LAYERS[t] == i) {
                        GLIM_HIP_CHECK(hipSetDevice(0));
                        // D2D hipMemcpyAsync внутри захвата графа возвращает invalid argument
                        // на ROCm — используем ядро (kernel-нода валидна в capture всегда).
                        hipLaunchKernelGGL(copy_batch_rows_kernel, dim3(1, batch_size), dim3(256), 0, streams[0],
                                           d_x_batch[0], d_hidden_snap[0], batch_size, HIDDEN_SIZE,
                                           NUM_TARGET_LAYERS * HIDDEN_SIZE, t * HIDDEN_SIZE, HIDDEN_SIZE);
                    }
                }
                int attn_len_base = kv[0].get_attn_len(i);
                int write_slot_base = kv[0].get_write_slot(i, verify_pos);
                int max_slots = kv[0].layers[i].max_slots;

                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    const auto& L = shards[d].layers[i];
                    // v3.1.1: PagedKV — ring-safe block_table + page_mask
                    const int* bt = kv[d].layers[i].d_block_table;
                    int pm = kv[d].layers[i].page_mask;
                    // v3.4.4 (audit fix): для batch 5..8 fused_post_res_pre_norm_f16_kernel(..., nullptr, nullptr)
                    // в конце слоя i-1 НЕ обновляет d_h_batch/d_x_q8_tp — attn RMSNorm+quantize
                    // должны выполняться на КАЖДОМ слое i = 0..num_layers-1, иначе
                    // quantize_f16_to_q8_w64_kernel квантует устаревший d_h_batch предыдущего
                    // слоя (мусор на слоях i = 1..51 при --max-draft 5).
                    // Для batch 2..4 d_x_q8_tp при i > 0 заполнен fused_post_res_pre_norm_q8_kernel
                    // в конце слоя i-1 (Патч 1.4.2a) — rmsnorm+quantize только при i == 0.
                    if (i == 0 || (batch_size >= 5 && batch_size <= 8)) {
                        hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[d], d_x_batch[d], L.attn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);
                        if (batch_size >= 2 && batch_size <= 4) {
                            hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                        }
                    }
                    if (batch_size >= 2 && batch_size <= 4) {
                        hipLaunchKernelGGL(fused_qkvg_2row_reg_kernel, dim3((4352 + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[d], L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_x_q8_tp[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], d_gate_batch[d], 2048, 128, 2048, HIDDEN_SIZE, batch_size);
                    } else if (batch_size >= 5 && batch_size <= 8) {
                        hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                        // v3.4.5: восстановлен проверенный 2row_pf8 из v3.2.0 (b50a229)
                        // вместо экспериментального fused_qkvg_mmq_32x8 (v3.4.0).
                        hipLaunchKernelGGL(fused_qkvg_2row_pf8_kernel, dim3((4352 + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[d], L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_x_q8_tp[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], d_gate_batch[d], 2048, 128, 2048, HIDDEN_SIZE, batch_size);
                    } else {
                        hipLaunchKernelGGL(fused_qkvg_q4_w64_kernel, dim3((4352 + 3) / 4), dim3(256), 0, streams[d], L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_h_batch[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], d_gate_batch[d], 2048, 128, 2048, HIDDEN_SIZE, batch_size);
                    }
                    if (use_ptr_kernels) {
                        hipLaunchKernelGGL(qk_norm_rope_kv_batch_ptr_kernel, dim3(17, batch_size), dim3(64), 0, streams[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], L.q_norm, L.k_norm, kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool, d_cur_pos[d], 16, 1, max_slots, ROPE_THETA, RMS_EPS);
                        hipLaunchKernelGGL(gated_attn_batch_f16_ptr_kernel, dim3(16, batch_size), dim3(512), 0, streams[d], d_q_batch[d], kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool, d_gate_batch[d], d_attn_act_batch[d], d_cur_pos[d], 16, 1, max_slots);
                    } else {
                        hipLaunchKernelGGL(qk_norm_rope_kv_batch_kernel, dim3(17, batch_size), dim3(64), 0, streams[d], d_q_batch[d], d_k_batch[d], d_v_batch[d], L.q_norm, L.k_norm, kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool, 16, 1, verify_pos, write_slot_base, max_slots, ROPE_THETA, RMS_EPS, bt, pm);
                        // Split-K Flash-Decoding для batch_size < 32 (else-ветка без ptr-ядер)
                        launch_gated_attn_splitk(d, batch_size, attn_len_base, max_slots,
                            d_q_batch[d], kv[d].layers[i].d_k_pool, kv[d].layers[i].d_v_pool, d_gate_batch[d], d_attn_act_batch[d],
                            d_attn_split_max[d], d_attn_split_sum[d], d_attn_split_acc[d], streams[d], bt, pm);
                    }
                    if (batch_size >= 2 && batch_size <= 4) {
                        hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((2048 / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_attn_act_batch[d], d_attn_q8_tp[d], 2048);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[d], L.attn_out, d_attn_q8_tp[d], d_attn_part_batch[d], HIDDEN_SIZE, 2048, batch_size);
                    } else if (batch_size >= 5 && batch_size <= 8) {
                        hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((2048 / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_attn_act_batch[d], d_attn_q8_tp[d], 2048);
                        // v3.4.5: восстановлен проверенный 2row_pf8 из v3.2.0 (b50a229)
                        hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[d], L.attn_out, d_attn_q8_tp[d], d_attn_part_batch[d], HIDDEN_SIZE, 2048, batch_size);
                    } else {
                        hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[d], L.attn_out, d_attn_act_batch[d], d_attn_part_batch[d], HIDDEN_SIZE, 2048, batch_size);
                    }
                }
                // v1.6.1: возврат к 104-блочной связке (allreduce_fp16 + fused_post_res_pre_norm_q8)
                // 4-блочный fused_pcie_allreduce_q8_post_norm_q8_kernel проигрывает на +12 мс/шаг
                comm.allreduce_fp16(d_attn_part_batch, d_attn_sum_batch, batch_size * HIDDEN_SIZE, streams, i * 2);
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    const auto& L = shards[d].layers[i];
                    if (batch_size >= 2 && batch_size <= 4) {
                        hipLaunchKernelGGL(fused_post_res_pre_norm_q8_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                            d_attn_sum_batch[d], L.post_attn_norm, d_x_batch[d], L.ffn_norm, d_x_q8_tp[d], HIDDEN_SIZE, RMS_EPS);
                    } else {
                        hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                            d_attn_sum_batch[d], L.post_attn_norm, d_x_batch[d], L.ffn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);
                    }
                }

                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    const auto& L = shards[d].layers[i];
                    if (batch_size >= 2 && batch_size <= 4) {
                        // Патч 1.4.1: d_x_q8_tp[d] уже заполнен fused_post_res_pre_norm_q8_kernel выше
                        hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((9984 + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[d], L.ffn_gate, d_x_q8_tp[d], d_fact_batch[d], 9984, HIDDEN_SIZE, batch_size);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((9984 + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[d], L.ffn_up, d_x_q8_tp[d], d_up_batch[d], 9984, HIDDEN_SIZE, batch_size);
                        hipLaunchKernelGGL(fused_swiglu_quantize_q8_kernel, dim3((9984 / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_fact_batch[d], d_up_batch[d], d_fact_q8_tp[d], 9984);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[d], L.ffn_down, d_fact_q8_tp[d], d_ffn_part_batch[d], HIDDEN_SIZE, 9984, batch_size);
                    } else if (batch_size >= 5 && batch_size <= 8) {
                        hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                        // v3.4.5: восстановлен проверенный 2row_pf8 из v3.2.0 (b50a229)
                        hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((9984 + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[d], L.ffn_gate, d_x_q8_tp[d], d_fact_batch[d], 9984, HIDDEN_SIZE, batch_size);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((9984 + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[d], L.ffn_up, d_x_q8_tp[d], d_up_batch[d], 9984, HIDDEN_SIZE, batch_size);
                        hipLaunchKernelGGL(fused_swiglu_quantize_q8_kernel, dim3((9984 / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_fact_batch[d], d_up_batch[d], d_fact_q8_tp[d], 9984);
                        hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[d], L.ffn_down, d_fact_q8_tp[d], d_ffn_part_batch[d], HIDDEN_SIZE, 9984, batch_size);
                    } else {
                        hipLaunchKernelGGL(fused_gate_up_swiglu_q4_w64_kernel, dim3((9984 + 3) / 4), dim3(256), 0, streams[d], L.ffn_gate, L.ffn_up, d_h_batch[d], d_fact_batch[d], 9984, HIDDEN_SIZE, batch_size);
                        hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[d], L.ffn_down, d_fact_batch[d], d_ffn_part_batch[d], HIDDEN_SIZE, 9984, batch_size);
                    }
                }
                // v1.6.1: возврат к 104-блочной связке (allreduce_fp16 + fused_post_res_pre_norm_q8)
                comm.allreduce_fp16(d_ffn_part_batch, d_ffn_sum_batch, batch_size * HIDDEN_SIZE, streams, i * 2 + 1);
                for (int d = 0; d < 2; ++d) {
                    GLIM_HIP_CHECK(hipSetDevice(d));
                    const auto& L = shards[d].layers[i];
                    if (batch_size >= 2 && batch_size <= 4 && i + 1 < num_layers) {
                        hipLaunchKernelGGL(fused_post_res_pre_norm_q8_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                            d_ffn_sum_batch[d], L.post_ffw_norm, d_x_batch[d],
                            shards[d].layers[i + 1].attn_norm, d_x_q8_tp[d], HIDDEN_SIZE, RMS_EPS);
                    } else {
                        hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                            d_ffn_sum_batch[d], L.post_ffw_norm, d_x_batch[d], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS);
                    }
                }
            }
        };

        // v1.7.1: Прямой запуск 52 слоёв без HIP Graph (Lock-Free Coherent B760 AllReduce)
        // HIP Graph с PCIe spin-wait внутри графа ухудшает время шага с 46.0 мс до ~73 мс
        // из-за планирования AQL-очередей при межкарточном поллинге.
        run_layer_body(false);

        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[d], d_x_batch[d], shards[d].output_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);
            if (batch_size >= 2 && batch_size <= 4) {
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                // v1.5.1: Fused LM Head + Top-1 Argmax — GEMM и частичный argmax в одном
                // ядре; нет записи/чтения d_logits_batch (808 КБ) и verifier_top1_stage1_kernel.
                int grid_lm = (vocab_per_shard + 7) / 8;  // 12628
                hipLaunchKernelGGL(gemm_q4_q8_2row_argmax_kernel, dim3(grid_lm, 1), dim3(256), 0, streams[d], shards[d].output_head, d_x_q8_tp[d], d_topk_pvals[d], d_topk_pids[d], vocab_per_shard, HIDDEN_SIZE, batch_size, d * vocab_per_shard);
                hipLaunchKernelGGL(verifier_top1_stage2_kernel, dim3(1, batch_size), dim3(256), 0, streams[d], d_topk_pvals[d], d_topk_pids[d], d_topk_vals[d], d_topk_ids[d], grid_lm);
            } else if (batch_size >= 5 && batch_size <= 8) {
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, batch_size), dim3(256), 0, streams[d], d_h_batch[d], d_x_q8_tp[d], HIDDEN_SIZE);
                // v3.4.5: восстановлен проверенный 2row_pf8 из v3.2.0 (b50a229), включая LM Head
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((vocab_per_shard + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[d], shards[d].output_head, d_x_q8_tp[d], d_logits_batch[d], vocab_per_shard, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(verifier_top1_stage1_kernel, dim3(64, batch_size), dim3(256), 0, streams[d], d_logits_batch[d], d_topk_pvals[d], d_topk_pids[d], vocab_per_shard, d * vocab_per_shard);
                hipLaunchKernelGGL(verifier_top1_stage2_kernel, dim3(1, batch_size), dim3(256), 0, streams[d], d_topk_pvals[d], d_topk_pids[d], d_topk_vals[d], d_topk_ids[d], 64);
            } else {
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((vocab_per_shard + 3) / 4), dim3(256), 0, streams[d], shards[d].output_head, d_h_batch[d], d_logits_batch[d], vocab_per_shard, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(verifier_top1_stage1_kernel, dim3(64, batch_size), dim3(256), 0, streams[d], d_logits_batch[d], d_topk_pvals[d], d_topk_pids[d], vocab_per_shard, d * vocab_per_shard);
                hipLaunchKernelGGL(verifier_top1_stage2_kernel, dim3(1, batch_size), dim3(256), 0, streams[d], d_topk_pvals[d], d_topk_pids[d], d_topk_vals[d], d_topk_ids[d], 64);
            }
        }
        float h_v[2][MAX_VERIFY_BATCH]; int h_id[2][MAX_VERIFY_BATCH];
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(h_v[d], d_topk_vals[d], batch_size * sizeof(float), hipMemcpyDeviceToHost, streams[d]));
            GLIM_HIP_CHECK(hipMemcpyAsync(h_id[d], d_topk_ids[d], batch_size * sizeof(int), hipMemcpyDeviceToHost, streams[d]));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
        }
        int n_acc = 0;
        for (int b = 0; b < batch_size; ++b) {
            int best_id = (h_v[0][b] >= h_v[1][b]) ? h_id[0][b] : h_id[1][b];
            out_tokens.push_back(best_id); n_acc++;
            if (b >= num_draft || best_id != draft_tokens[b]) break;
        }
        int final_seq_len = verify_pos + n_acc;
        kv[0].rollback(final_seq_len); kv[1].rollback(final_seq_len);
        return n_acc;
    }

    ~GlimmerEngine() {
        // v1.7.0: освобождение двух независимых графов на каждом GPU
        for (int d = 0; d < 2; ++d) {
            if (g_spec4_gpu_exec[d]) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipGraphExecDestroy(g_spec4_gpu_exec[d]));
                g_spec4_gpu_exec[d] = nullptr;
            }
        }
        if (g_spec8_exec) {
            GLIM_HIP_CHECK(hipSetDevice(0));
            GLIM_HIP_CHECK(hipGraphExecDestroy(g_spec8_exec));
            g_spec8_exec = nullptr;
        }
        if (graph_join_ev) {
            GLIM_HIP_CHECK(hipSetDevice(1));
            GLIM_HIP_CHECK(hipEventDestroy(graph_join_ev));
            graph_join_ev = nullptr;
        }
        // v1.8.5: освобождение Coherent Host-Mapped буферов Top-16
        for (int d = 0; d < 2; ++d) {
            if (h_topk_ids[d]) { GLIM_HIP_CHECK(hipHostFree(h_topk_ids[d])); h_topk_ids[d] = nullptr; }
            if (h_topk_vals[d]) { GLIM_HIP_CHECK(hipHostFree(h_topk_vals[d])); h_topk_vals[d] = nullptr; }
        }
    }
};
} // namespace glimmer
