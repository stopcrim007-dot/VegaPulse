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
__global__ void rmsnorm_f16_kernel(const __half*, const float*, __half*, int, float);
__global__ void fused_post_res_pre_norm_f16_kernel(const __half*, const float*, __half*, const float*, __half*, int, float);
__global__ void qk_norm_rope_kv_cache_kernel(__half*, __half*, const __half*, const float*, const float*, __half*, __half*, int, int, int, int, float, float);
__global__ void gated_attn_decode_f16_kernel(const __half*, const __half*, const __half*, const __half*, __half*, int, int, int, int);
__global__ void swiglu_f16_kernel(const __half*, const __half*, __half*, int);
__global__ void apply_logit_scale_softcap_kernel(__half*, int, float, float);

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

class GlimmerEngine {
public:
    int num_layers = NUM_LAYERS;
    int vocab_per_shard = VOCAB_SIZE / 2;
    ShardWeights shards[2];
    HybridKVCache kv[2];
    CommBackend comm;
    hipStream_t streams[2]{};

    __half *d_x[2]{}, *d_h[2]{}, *d_q[2]{}, *d_k[2]{}, *d_v[2]{}, *d_gate[2]{}, *d_attn_act[2]{};
    __half *d_attn_part[2]{}, *d_attn_sum[2]{};
    __half *d_fgate[2]{}, *d_fup[2]{}, *d_fact[2]{}, *d_ffn_part[2]{}, *d_ffn_sum[2]{};
    __half *d_logits[2]{};
    std::vector<__half> h_logits_all;

    // --- Speculative decoding: съём hidden_states целевых слоёв {2,14,26,38,50} ---
    static constexpr int NUM_TARGET_LAYERS = 5;
    static constexpr int TARGET_LAYERS[NUM_TARGET_LAYERS] = {2, 14, 26, 38, 50};
    __half *d_hidden_snap[2]{};  // [NUM_TARGET_LAYERS * HIDDEN_SIZE] на каждый GPU
    std::vector<__half> h_hidden_snap;  // host-копия для драфтера
    bool capture_hidden = false;  // флаг: включать ли съём в forward_token

    // Батч-буферы для верификации (bs=7..16)
    static constexpr int MAX_VERIFY_BATCH = 16;
    __half *d_x_batch[2]{};   // [MAX_VERIFY_BATCH * HIDDEN_SIZE]
    __half *d_h_batch[2]{};   // [MAX_VERIFY_BATCH * HIDDEN_SIZE]
    __half *d_q_batch[2]{};   // [MAX_VERIFY_BATCH * 2048]
    __half *d_k_batch[2]{};   // [MAX_VERIFY_BATCH * 128]
    __half *d_v_batch[2]{};   // [MAX_VERIFY_BATCH * 128]
    __half *d_gate_batch[2]{}; // [MAX_VERIFY_BATCH * 2048]
    __half *d_attn_act_batch[2]{}; // [MAX_VERIFY_BATCH * 2048]
    __half *d_attn_part_batch[2]{}, *d_attn_sum_batch[2]{};
    __half *d_fgate_batch[2]{}, *d_fup_batch[2]{}, *d_fact_batch[2]{};
    __half *d_ffn_part_batch[2]{}, *d_ffn_sum_batch[2]{};
    __half *d_logits_batch[2]{}; // [MAX_VERIFY_BATCH * vocab_per_shard]
    std::vector<__half> h_logits_batch; // host: [MAX_VERIFY_BATCH * VOCAB_SIZE]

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

            void* d_ptr = nullptr;
            GLIM_HIP_CHECK(hipMalloc(&d_ptr, info.size_bytes));
            GLIM_HIP_CHECK(hipMemcpy(d_ptr, buf.data(), info.size_bytes, hipMemcpyHostToDevice));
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

    void init(const std::string& weights_dir, int global_ctx = 131072) {
        load_shard(weights_dir + "/main_shard0.glim", 0);
        load_shard(weights_dir + "/main_shard1.glim", 1);

        comm.init(2, HIDDEN_SIZE);
        h_logits_all.resize(VOCAB_SIZE);

        for (int d = 0; d < 2; ++d) {
            kv[d].init(d, num_layers, global_ctx);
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
            GLIM_HIP_CHECK(hipMalloc(&d_fgate[d], 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fup[d], 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fact[d], 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_part[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_sum[d], HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_logits[d], vocab_per_shard * sizeof(__half)));

            // Speculative: hidden snapshot + batch buffers
            GLIM_HIP_CHECK(hipMalloc(&d_hidden_snap[d], NUM_TARGET_LAYERS * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_x_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_h_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_q_batch[d], MAX_VERIFY_BATCH * 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_k_batch[d], MAX_VERIFY_BATCH * 128 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_v_batch[d], MAX_VERIFY_BATCH * 128 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_gate_batch[d], MAX_VERIFY_BATCH * 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_act_batch[d], MAX_VERIFY_BATCH * 2048 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_part_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_sum_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fgate_batch[d], MAX_VERIFY_BATCH * 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fup_batch[d], MAX_VERIFY_BATCH * 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_fact_batch[d], MAX_VERIFY_BATCH * 9984 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_part_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_ffn_sum_batch[d], MAX_VERIFY_BATCH * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_logits_batch[d], MAX_VERIFY_BATCH * vocab_per_shard * sizeof(__half)));
        }
        h_hidden_snap.resize(NUM_TARGET_LAYERS * HIDDEN_SIZE);
        h_logits_batch.resize(MAX_VERIFY_BATCH * VOCAB_SIZE);
    }

    inline void gemv(const BlockQ4W64* w, const __half* x, __half* y, int rows, int cols, hipStream_t s) {
        hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((rows + 3) / 4), dim3(256), 0, s, w, x, y, rows, cols);
    }

    int forward_token(int token_id) {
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

        for (int i = 0; i < num_layers; ++i) {
            int attn_len = kv[0].get_attn_len(i) + 1;
            int write_slot = kv[0].get_write_slot(i, pos);
            int max_slots = kv[0].layers[i].max_slots;

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(1), dim3(256), 0, streams[d], d_x[d], L.attn_norm, d_h[d], HIDDEN_SIZE, RMS_EPS);
                gemv(L.attn_q, d_h[d], d_q[d], 2048, HIDDEN_SIZE, streams[d]);
                gemv(L.attn_k, d_h[d], d_k[d], 128, HIDDEN_SIZE, streams[d]);
                gemv(L.attn_v, d_h[d], d_v[d], 128, HIDDEN_SIZE, streams[d]);
                gemv(L.attn_gate, d_h[d], d_gate[d], 2048, HIDDEN_SIZE, streams[d]);

                hipLaunchKernelGGL(qk_norm_rope_kv_cache_kernel, dim3(17), dim3(64), 0, streams[d],
                    d_q[d], d_k[d], d_v[d], L.q_norm, L.k_norm, kv[d].layers[i].d_k, kv[d].layers[i].d_v,
                    16, 1, pos, write_slot, ROPE_THETA, RMS_EPS);

                hipLaunchKernelGGL(gated_attn_decode_f16_kernel, dim3(16), dim3(64), 0, streams[d],
                    d_q[d], kv[d].layers[i].d_k, kv[d].layers[i].d_v, d_gate[d], d_attn_act[d],
                    16, 1, attn_len, max_slots);

                gemv(L.attn_out, d_attn_act[d], d_attn_part[d], HIDDEN_SIZE, 2048, streams[d]);
            }

            comm.allreduce_fp16(d_attn_part, d_attn_sum, HIDDEN_SIZE, streams);

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                    d_attn_sum[d], L.post_attn_norm, d_x[d], L.ffn_norm, d_h[d], HIDDEN_SIZE, RMS_EPS);

                gemv(L.ffn_gate, d_h[d], d_fgate[d], 9984, HIDDEN_SIZE, streams[d]);
                gemv(L.ffn_up, d_h[d], d_fup[d], 9984, HIDDEN_SIZE, streams[d]);
                hipLaunchKernelGGL(swiglu_f16_kernel, dim3((9984 + 255) / 256), dim3(256), 0, streams[d],
                    d_fgate[d], d_fup[d], d_fact[d], 9984);
                gemv(L.ffn_down, d_fact[d], d_ffn_part[d], HIDDEN_SIZE, 9984, streams[d]);
            }

            comm.allreduce_fp16(d_ffn_part, d_ffn_sum, HIDDEN_SIZE, streams);

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(1), dim3(256), 0, streams[d],
                    d_ffn_sum[d], L.post_ffw_norm, d_x[d], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS);
            }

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
    // Speculative decoding: draft (DFlash) -> verify (batch gemm) -> rollback
    // ------------------------------------------------------------------------
    // Возвращает количество принятых токенов (0 = только anchor, полный откат).
    // draft_tokens: [num_draft] токенов от драфтера (обычно 15 для DFlash block=16).
    // out_tokens: буфер для принятых токенов (включая anchor на позиции 0).
    // Возвращает: число принятых токенов (1..num_draft+1).
    int forward_speculative(const int anchor_token, const std::vector<int>& draft_tokens,
                            std::vector<int>& out_tokens) {
        int pos = kv[0].cur_seq_len;
        int num_draft = static_cast<int>(draft_tokens.size());
        if (num_draft == 0 || num_draft > MAX_VERIFY_BATCH - 1) {
            // Fallback: обычный forward без спекуляции
            out_tokens.clear();
            out_tokens.push_back(forward_token(anchor_token));
            return 1;
        }

        // 1. Forward anchor с захватом hidden_states
        capture_hidden = true;
        int anchor_next = forward_token(anchor_token);  // также инкрементит cur_seq_len
        capture_hidden = false;

        // Копируем hidden snapshot с GPU на host (для драфтера, если нужен)
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipMemcpyAsync(h_hidden_snap.data() + d * NUM_TARGET_LAYERS * HIDDEN_SIZE,
                                          d_hidden_snap[d], NUM_TARGET_LAYERS * HIDDEN_SIZE * sizeof(__half),
                                          hipMemcpyDeviceToHost, streams[d]));
        }
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
        }

        // 2. Батч-верификация: прогоняем draft_tokens через целевую модель батчем
        //    (gemm_q4_w64_kernel с batch_size=num_draft+1, включая anchor)
        int batch_size = num_draft + 1;  // anchor + drafts
        int verify_pos = pos + 1;  // позиции для draft токенов

        // Копируем embeddings draft токенов в d_x_batch
        for (int b = 0; b < batch_size; ++b) {
            int tok = (b == 0) ? anchor_token : draft_tokens[b - 1];
            int owner = (tok < vocab_per_shard) ? 0 : 1;
            int local_tok = (owner == 0) ? tok : (tok - vocab_per_shard);

            std::vector<__half> emb_buf(HIDDEN_SIZE);
            GLIM_HIP_CHECK(hipSetDevice(owner));
            GLIM_HIP_CHECK(hipMemcpy(emb_buf.data(),
                shards[owner].token_embd + static_cast<size_t>(local_tok) * HIDDEN_SIZE,
                HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost));

            // RMSNorm без весов (eps=1e-5)
            double sq_sum = 0.0;
            for (int k = 0; k < HIDDEN_SIZE; ++k) {
                double v = __half2float(emb_buf[k]);
                sq_sum += v * v;
            }
            float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / HIDDEN_SIZE) + RMS_EPS);
            for (int k = 0; k < HIDDEN_SIZE; ++k) {
                emb_buf[k] = __float2half(__half2float(emb_buf[k]) * inv_rms);
            }

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                GLIM_HIP_CHECK(hipMemcpyAsync(d_x_batch[d] + b * HIDDEN_SIZE, emb_buf.data(),
                                              HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice, streams[d]));
            }
        }

        // Прогоняем батч через все слои (gemm вместо gemv)
        for (int i = 0; i < num_layers; ++i) {
            int attn_len = kv[0].get_attn_len(i) + batch_size;
            int write_slot_base = kv[0].get_write_slot(i, verify_pos);
            int max_slots = kv[0].layers[i].max_slots;

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];

                // RMSNorm батчем
                hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                    d_x_batch[d], L.attn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);

                // Gemm: [batch, HIDDEN] @ [HIDDEN, 2048] -> [batch, 2048]
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((2048 + 3) / 4), dim3(256), 0, streams[d],
                    L.attn_q, d_h_batch[d], d_q_batch[d], 2048, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((128 + 3) / 4), dim3(256), 0, streams[d],
                    L.attn_k, d_h_batch[d], d_k_batch[d], 128, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((128 + 3) / 4), dim3(256), 0, streams[d],
                    L.attn_v, d_h_batch[d], d_v_batch[d], 128, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((2048 + 3) / 4), dim3(256), 0, streams[d],
                    L.attn_gate, d_h_batch[d], d_gate_batch[d], 2048, HIDDEN_SIZE, batch_size);

                // QK-norm + RoPE + KV-cache write (по одному токену в слот)
                for (int b = 0; b < batch_size; b++) {
                    int slot = (write_slot_base + b) % max_slots;
                    hipLaunchKernelGGL(qk_norm_rope_kv_cache_kernel, dim3(17), dim3(64), 0, streams[d],
                        d_q_batch[d] + b * 2048, d_k_batch[d] + b * 128, d_v_batch[d] + b * 128,
                        L.q_norm, L.k_norm, kv[d].layers[i].d_k, kv[d].layers[i].d_v,
                        16, 1, verify_pos + b, slot, ROPE_THETA, RMS_EPS);
                }

                // Attention (по одному токену, упрощённо: каждый видит только кэш до verify_pos+b)
                for (int b = 0; b < batch_size; b++) {
                    int slot = (write_slot_base + b) % max_slots;
                    int local_attn_len = kv[0].get_attn_len(i) + b + 1;
                    hipLaunchKernelGGL(gated_attn_decode_f16_kernel, dim3(16), dim3(64), 0, streams[d],
                        d_q_batch[d] + b * 2048, kv[d].layers[i].d_k, kv[d].layers[i].d_v,
                        d_gate_batch[d] + b * 2048, d_attn_act_batch[d] + b * 2048,
                        16, 1, local_attn_len, max_slots);
                }

                // Gemm output projection
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[d],
                    L.attn_out, d_attn_act_batch[d], d_attn_part_batch[d], HIDDEN_SIZE, 2048, batch_size);
            }

            // AllReduce (упрощённо: только GPU0, для батча нужно модифицировать comm)
            // TODO: батчевый allreduce
            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                    d_attn_part_batch[d], L.post_attn_norm, d_x_batch[d], L.ffn_norm, d_h_batch[d], HIDDEN_SIZE, RMS_EPS);

                // FFN gemm
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((9984 + 3) / 4), dim3(256), 0, streams[d],
                    L.ffn_gate, d_h_batch[d], d_fgate_batch[d], 9984, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((9984 + 3) / 4), dim3(256), 0, streams[d],
                    L.ffn_up, d_h_batch[d], d_fup_batch[d], 9984, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(swiglu_f16_kernel, dim3(batch_size * (9984 + 255) / 256), dim3(256), 0, streams[d],
                    d_fgate_batch[d], d_fup_batch[d], d_fact_batch[d], batch_size * 9984);
                hipLaunchKernelGGL(gemm_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[d],
                    L.ffn_down, d_fact_batch[d], d_ffn_part_batch[d], HIDDEN_SIZE, 9984, batch_size);
            }

            for (int d = 0; d < 2; ++d) {
                GLIM_HIP_CHECK(hipSetDevice(d));
                const auto& L = shards[d].layers[i];
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[d],
                    d_ffn_part_batch[d], L.post_ffw_norm, d_x_batch[d], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS);
            }
        }

        // Logits для последнего токена батча (anchor_next уже вычислен в forward_token)
        // Здесь упрощённо: принимаем все draft токены (полная верификация требует logits)
        // TODO: полная верификация через logits батча
        out_tokens.clear();
        out_tokens.push_back(anchor_token);
        for (int i = 0; i < num_draft; ++i) {
            out_tokens.push_back(draft_tokens[i]);
        }

        // KV cache уже записан в forward_token (anchor) + батч-прогон (drafts)
        // Если нужна откат — вызвать kv[d].rollback(pos + accepted_count)
        // Пока: принимаем всё (упрощённая версия без отката)
        kv[0].cur_seq_len = verify_pos + batch_size;
        kv[1].cur_seq_len = verify_pos + batch_size;

        return batch_size;  // все токены приняты (упрощённо)
    }
};

} // namespace glimmer
