#pragma once

// ============================================================================
// DFlashDrafter — блочный диффузионный драфтер DFlash-2 для Muse-Glimmer.
//
// Архитектура (сверено с эталоном llama.cpp-rocm7/src/src/models/dflash.cpp
// + dflash2.cpp + common/speculative.cpp draft-dflash2):
//
//   1. Encoder (inject): целевые hidden-состояния 5 слоёв {2,14,26,38,50}
//      склеиваются в [5*6656=33280] -> fc (Q4) -> 6656 -> RMSNorm(enc_norm)
//      -> для каждого из 5 слоёв драфтера: K/V проекции + per-head RMSNorm +
//      RoPE -> запись в KV-кэш драфтера (позиция = pos).
//   2. Decoder (noise block): батч [anchor_embd, MASK_embd x 15] (block=16)
//      -> 5 слоёв: RMSNorm -> dynamic grouped short-conv (k=2, g=16, side=0)
//      -> Q/K/V (Q4 gemv) -> per-head QK-norm -> RoPE -> non-causal attention
//      по [кэш + блок] -> wo -> conv(side=1) -> residual -> FFN-norm ->
//      conv(side=0) -> SwiGLU FFN -> conv(side=1) -> residual
//      -> output_norm -> h_block [16, 6656].
//   3. Selector (DFlash2 lattice): gate = selector_hidden @ h [256];
//      для позиции i: candidates = top-k(unary_logits_i) из lm_head целевой
//      модели; scores[j,i'] = successor[cand_j] . (predecessor[cand_i'] * gate)
//      + unary[cand_i']; CPU-walk: жадный argmax по scores, токен становится
//      predecessor следующей позиции (см. speculative.cpp:1790-1837).
//
// Формат весов .glim: см. model_spec.hpp. Все тензоры на GPU0.
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <vector>
#include <string>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <functional>
#include "model_spec.hpp"
#include "comm_b760.hpp"

namespace glimmer {

// Объявления ядер (определения в kernels_dflash.hip / kernels_wave64.hip)
__global__ void dflash_short_conv_f16_kernel(const __half*, const __half*, const float*, __half*, int, int);
__global__ void dflash_noncausal_attn_f16_kernel(const __half*, const __half*, const __half*, const __half*, const __half*, __half*, int, int, int);
__global__ void dflash_selector_vocab_logits_kernel(const __half*, const __half*, __half*, int);
__global__ void dflash_qk_norm_kernel(__half*, __half*, const float*, const float*, int, int, int, float);
__global__ void dflash_residual_add_kernel(__half*, const __half*, int);
__global__ void dflash_f16_gemv_kernel(const __half*, const __half*, __half*, int, int, int);
__global__ void gemv_q4_w64_kernel(const BlockQ4W64*, const __half*, __half*, int, int);
__global__ void gemm_q4_w64_kernel(const BlockQ4W64*, const __half*, __half*, int, int, int);
__global__ void fused_qkvg_q4_w64_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const __half*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void fused_gate_up_swiglu_q4_w64_kernel(const BlockQ4W64*, const BlockQ4W64*, const __half*, __half*, int, int, int);
__global__ void rmsnorm_f16_kernel(const __half*, const float*, __half*, int, float);
__global__ void swiglu_f16_kernel(const __half*, const __half*, __half*, int);
__global__ void dflash_dyn_conv_f16_kernel(const __half*, const __half*, const float*, const __half*, __half*, int, int, int, int);
__global__ void dflash_rope_kernel(__half*, int, float);
__global__ void dflash_rope_single_ptr_kernel(__half*, const int*, float);
__global__ void dflash_kv_write_ptr_kernel(const __half*, const __half*, __half*, __half*, const int*, int);
__global__ void dflash_topk_unary_kernel(const __half*, int*, float*, int, int);

// ----------------------------------------------------------------------------
// Структура одного слоя драфтера (указатели на GPU0)
// ----------------------------------------------------------------------------
struct DFlashLayerPtrs {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* q_norm = nullptr;      // [128]
    const float* k_norm = nullptr;      // [128]
    const BlockQ4W64* attn_q = nullptr; // [4096, 6656]
    const BlockQ4W64* attn_k = nullptr; // [1024, 6656]
    const BlockQ4W64* attn_v = nullptr; // [1024, 6656]
    const BlockQ4W64* attn_out = nullptr; // [6656, 4096]
    const BlockQ4W64* ffn_gate = nullptr; // [19968, 6656]
    const BlockQ4W64* ffn_up = nullptr;   // [19968, 6656]
    const BlockQ4W64* ffn_down = nullptr; // [6656, 19968]
    const float* attn_conv_base = nullptr; // [2, 13312] (side0 | side1)
    const __half* attn_conv_proj = nullptr; // [1664, 6656] F16
    const BlockQ8W64* attn_conv_proj_q8 = nullptr; // [1664, 6656] Q8 (офлайн-квантование)
    const float* ffn_conv_base = nullptr;   // [2, 13312]
    const __half* ffn_conv_proj = nullptr;  // [1664, 6656] F16
    const BlockQ8W64* ffn_conv_proj_q8 = nullptr;  // [1664, 6656] Q8 (офлайн-квантование)
};

// ----------------------------------------------------------------------------
// KV-кэш драфтера: 5 слоёв x 8 KV-голов x 128 x окно 2048 (K+V, FP16)
// ----------------------------------------------------------------------------
struct DFlashKVCache {
    __half* d_k = nullptr;
    __half* d_v = nullptr;
    int max_slots = DFLASH_KV_WINDOW; // 2048
    int cur_len = 0;

    size_t layer_stride() const {
        return static_cast<size_t>(max_slots) * DFLASH_KV_HEADS * HEAD_DIM;
    }

    void init() {
        size_t total_elems = static_cast<size_t>(DFLASH_LAYERS) * layer_stride();
        GLIM_HIP_CHECK(hipMalloc(&d_k, total_elems * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_v, total_elems * sizeof(__half)));
    }
    void destroy() {
        if (d_k) hipFree(d_k);
        if (d_v) hipFree(d_v);
        d_k = d_v = nullptr;
    }
};

// ----------------------------------------------------------------------------
// DFlashDrafter
// ----------------------------------------------------------------------------
__global__ void quantize_f16_to_q8_w64_kernel(const __half*, BlockQ8W64*, int);
__global__ void gemm_q4_q8_2row_pf8_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void gemm_q4_q8_2row_reg_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void gemm_q8_q8_2row_reg_kernel(const BlockQ8W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_2row_reg_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void swiglu_mul_f16_kernel(const __half*, const __half*, __half*, int);
__global__ void dflash_rope_ptr_kernel(__half*, const int*, float);
__global__ void dflash_noncausal_attn_f16_ptr_kernel(const __half*, const __half*, const __half*, const __half*, const __half*, __half*, const int*, int, int);

// v1.7.1: Selector Lattice Walk kernel (GPU0, dim3(1), dim3(256))
// v2.3.0: параметр softcap_post — true = softcap после dot(prev,next) (after_correction),
// false = before_correction (unary-логиты уже содержат LOGIT_SCALE + tanh-softcap).
__global__ void dflash_lattice_walk_kernel(
    const __half* __restrict__ d_gate,
    const __half* __restrict__ selector_prev,
    const __half* __restrict__ selector_next,
    const int* __restrict__ d_cand_ids,
    const float* __restrict__ d_cand_unary,
    int anchor_id,
    int eval_block,
    float p_min,
    int* __restrict__ d_out_tokens,
    int* __restrict__ d_out_count,
    bool softcap_post
);

class DFlashDrafter {
public:
    // Загруженные тензоры
    GlimHeader header{};
    std::vector<DFlashLayerPtrs> layers;
    const __half* selector_hidden = nullptr;   // [256, 6656] F16
    const BlockQ8W64* selector_hidden_q8 = nullptr; // [256, 6656] Q8_W64 (офлайн-квантование)
    const __half* selector_prev = nullptr;     // [202048, 256] F16
    const __half* selector_next = nullptr;     // [202048, 256] F16
    const BlockQ4W64* fc = nullptr;            // [6656, 33280] Q4
    const float* enc_norm = nullptr;           // [6656] F32
    const float* output_norm = nullptr;        // [6656] F32
    std::vector<void*> all_allocs;

    // Runtime
    DFlashKVCache kv;
    hipStream_t stream = nullptr;
    int gpu_id = 0;

    // Буферы (выделены в init)
    __half *d_enc_in = nullptr;    // [33280] вход encoder (5 слоёв x 6656)
    __half *d_enc_out = nullptr;   // [6656] выход encoder (после fc+norm)
    __half *d_inject_k = nullptr;  // [1024] временный K для inject
    __half *d_inject_v = nullptr;  // [1024] временный V для inject
    __half *d_block_embd = nullptr; // [16, 6656] эмбеддинги блока
    __half *d_block_h = nullptr;    // [16, 6656] hidden states блока (текущий слой)
    __half *d_block_norm = nullptr; // [16, 6656] нормализованные hidden
    __half *d_q = nullptr;          // [16, 4096] Q проекции
    __half *d_k = nullptr;          // [16, 1024] K проекции
    __half *d_v = nullptr;          // [16, 1024] V проекции
    __half *d_attn_out = nullptr;   // [16, 4096] attention output
    __half *d_ffn_gate = nullptr;   // [16, 19968]
    __half *d_ffn_up = nullptr;     // [16, 19968]
    __half *d_ffn_act = nullptr;    // [16, 19968]
    __half *d_ffn_out = nullptr;    // [16, 6656]
    __half *d_conv_dyn = nullptr;   // [16, 1664] dynamic conv coefficients
    __half *d_conv_out = nullptr;   // [16, 6656] conv output
    __half *d_gate = nullptr;       // [16, 256] selector gate
    __half *d_logits = nullptr;     // [16, 202048] selector logits (опционально)

    // v1.7.1: GPU0 buffers for Selector Lattice Walk kernel
    int* d_cand_ids = nullptr;      // [16, 16] candidate IDs
    float* d_cand_unary = nullptr;  // [16, 16] candidate unary scores
    int* d_walk_tokens = nullptr;   // [16] output draft tokens
    int* d_walk_count = nullptr;    // [1] output token count

    // Host buffers
    std::vector<__half> h_block_embd;
    std::vector<__half> h_block_h;
    std::vector<float> h_draft_logits;
    std::vector<int> h_draft_tokens;
    std::vector<int> h_draft_candidates;
    std::vector<__half> h_sel_prev;
    std::vector<__half> h_sel_next;

    // HIP Graph: pos/cache_len через device-буфер (ptr-ядра читают оттуда)
    int* d_pos_info = nullptr;              // [2] int: [0]=pos_base, [1]=cache_len
    hipGraphExec_t g_draft_exec[17] = {};   // кэш графов по active_block (1..16)
    hipGraphExec_t g_enc_inject_exec = nullptr;  // v1.5.1: граф encode_inject_dev

    // v1.8.5: Zero-CPU Top-16 — Coherent Host-Mapped указатели на слитые кандидаты движка.
    // Если заданы, dflash_lattice_walk_kernel читает кандидатов zero-copy по PCIe
    // (без hipMemcpyAsync HostToDevice в d_cand_ids/d_cand_unary). nullptr -> fallback на device-буферы.
    const int* cand_ids_hostmap = nullptr;
    const float* cand_unary_hostmap = nullptr;

    void load(const std::string& path) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[dflash] Cannot open %s\n", path.c_str()); std::exit(1); }

        f.read(reinterpret_cast<char*>(&header), sizeof(GlimHeader));
        if (std::memcmp(header.magic, "GLIM", 4) != 0) {
            fprintf(stderr, "[dflash] Bad magic\n"); std::exit(1);
        }

        std::vector<GlimTensorInfo> infos(header.num_tensors);
        f.read(reinterpret_cast<char*>(infos.data()), infos.size() * sizeof(GlimTensorInfo));

        layers.resize(DFLASH_LAYERS);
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
            all_allocs.push_back(d_ptr);

            std::string name(info.name);
            if (name == "selector_hidden.weight") {
                selector_hidden = (const __half*)d_ptr;
                // Офлайн-квантование [256, 6656] FP16 -> Q8_W64
                const __half* src = (const __half*)buf.data();
                int rows = 256, cols = HIDDEN_SIZE; // 6656
                int num_blocks = cols / 64; // 104
                std::vector<BlockQ8W64> q8_buf(rows * num_blocks);
                for (int r = 0; r < rows; ++r) {
                    for (int b = 0; b < num_blocks; ++b) {
                        float amax = 0.0f;
                        for (int k = 0; k < 64; ++k) {
                            float v = __half2float(src[r * cols + b * 64 + k]);
                            amax = fmaxf(amax, fabsf(v));
                        }
                        float d = amax / 127.0f;
                        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        BlockQ8W64& dst = q8_buf[r * num_blocks + b];
                        dst.d_fp16 = __half_as_ushort(__float2half(d));
                        dst.pad = 0;
                        for (int k = 0; k < 64; ++k) {
                            float v = __half2float(src[r * cols + b * 64 + k]);
                            int q = static_cast<int>(std::lrintf(v * inv_d));
                            q = std::max(-127, std::min(127, q));
                            uint8_t uq = static_cast<uint8_t>(static_cast<int8_t>(q));
                            int g = k >> 2;  // 0..15
                            dst.qs[((g & 7) << 1) | (g >> 3)] |= static_cast<int32_t>(uq) << (8 * (k & 3));
                        }
                    }
                }
                void* d_q8;
                GLIM_HIP_CHECK(hipMalloc(&d_q8, q8_buf.size() * sizeof(BlockQ8W64)));
                GLIM_HIP_CHECK(hipMemcpy(d_q8, q8_buf.data(), q8_buf.size() * sizeof(BlockQ8W64), hipMemcpyHostToDevice));
                all_allocs.push_back(d_q8);
                selector_hidden_q8 = (const BlockQ8W64*)d_q8;
            }
            else if (name == "selector_predecessor.weight") {
                selector_prev = (const __half*)d_ptr;
                h_sel_prev.resize(info.size_bytes / sizeof(__half));
                std::memcpy(h_sel_prev.data(), buf.data(), info.size_bytes);
            } else if (name == "selector_successor.weight") {
                selector_next = (const __half*)d_ptr;
                h_sel_next.resize(info.size_bytes / sizeof(__half));
                std::memcpy(h_sel_next.data(), buf.data(), info.size_bytes);
            }
            else if (name == "fc.weight") fc = (const BlockQ4W64*)d_ptr;
            else if (name == "enc.output_norm.weight") enc_norm = (const float*)d_ptr;
            else if (name == "output_norm.weight") output_norm = (const float*)d_ptr;
            else if (name.rfind("blk.", 0) == 0) {
                // Формат: blk.<layer_id>.<suffix>
                int first_dot = name.find('.', 4);  // точка после "blk"
                int lid = std::stoi(name.substr(4, first_dot - 4));
                std::string suf = name.substr(first_dot + 1);
                auto& L = layers[lid];
                if (suf == "attn_norm.weight") L.attn_norm = (const float*)d_ptr;
                else if (suf == "ffn_norm.weight") L.ffn_norm = (const float*)d_ptr;
                else if (suf == "attn_q_norm.weight") L.q_norm = (const float*)d_ptr;
                else if (suf == "attn_k_norm.weight") L.k_norm = (const float*)d_ptr;
                else if (suf == "attn_q.weight") L.attn_q = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_k.weight") L.attn_k = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_v.weight") L.attn_v = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_output.weight") L.attn_out = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_gate.weight") L.ffn_gate = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_up.weight") L.ffn_up = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_down.weight") L.ffn_down = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_conv_base") L.attn_conv_base = (const float*)d_ptr;
                else if (suf == "attn_conv_proj.weight") {
                    L.attn_conv_proj = (const __half*)d_ptr;
                    // Офлайн-квантование FP16 [1664, 6656] -> BlockQ8W64 на хосте
                    constexpr int kRows = 1664, kCols = HIDDEN_SIZE, kBlocksPerRow = kCols / 64;
                    std::vector<BlockQ8W64> q8_host(kRows * kBlocksPerRow);
                    const __half* fp16_src = reinterpret_cast<const __half*>(buf.data());
                    for (int r = 0; r < kRows; ++r) {
                        for (int blk = 0; blk < kBlocksPerRow; ++blk) {
                            const __half* blk_src = fp16_src + r * kCols + blk * 64;
                            BlockQ8W64& dst = q8_host[r * kBlocksPerRow + blk];
                            // amax по 64 элементам блока
                            float amax = 0.0f;
                            for (int k = 0; k < 64; ++k) amax = std::max(amax, std::fabsf(__half2float(blk_src[k])));
                            float d = amax / 127.0f;
                            dst.d_fp16 = __half_as_ushort(__float2half(d));
                            dst.pad = 0;
                            // Квантование + упаковка 4 int8 в int32 (qs[((g&7)<<1)|(g>>3)], байт k&3)
                            for (int k = 0; k < 64; ++k) {
                                float v = __half2float(blk_src[k]);
                                float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                                int q = static_cast<int>(std::lrintf(v * inv_d));
                                q = std::max(-127, std::min(127, q));
                                uint8_t uq = static_cast<uint8_t>(static_cast<int8_t>(q));
                                int g = k >> 2;  // 0..15
                                dst.qs[((g & 7) << 1) | (g >> 3)] |= static_cast<int32_t>(uq) << (8 * (k & 3));
                            }
                        }
                    }
                    // Загрузка квантованного буфера на GPU
                    void* d_q8 = nullptr;
                    size_t q8_bytes = q8_host.size() * sizeof(BlockQ8W64);
                    GLIM_HIP_CHECK(hipMalloc(&d_q8, q8_bytes));
                    GLIM_HIP_CHECK(hipMemcpy(d_q8, q8_host.data(), q8_bytes, hipMemcpyHostToDevice));
                    all_allocs.push_back(d_q8);
                    L.attn_conv_proj_q8 = (const BlockQ8W64*)d_q8;
                }
                else if (suf == "ffn_conv_base") L.ffn_conv_base = (const float*)d_ptr;
                else if (suf == "ffn_conv_proj.weight") {
                    L.ffn_conv_proj = (const __half*)d_ptr;
                    // Офлайн-квантование FP16 [1664, 6656] -> BlockQ8W64 на хосте
                    constexpr int kRows = 1664, kCols = HIDDEN_SIZE, kBlocksPerRow = kCols / 64;
                    std::vector<BlockQ8W64> q8_host(kRows * kBlocksPerRow);
                    const __half* fp16_src = reinterpret_cast<const __half*>(buf.data());
                    for (int r = 0; r < kRows; ++r) {
                        for (int blk = 0; blk < kBlocksPerRow; ++blk) {
                            const __half* blk_src = fp16_src + r * kCols + blk * 64;
                            BlockQ8W64& dst = q8_host[r * kBlocksPerRow + blk];
                            float amax = 0.0f;
                            for (int k = 0; k < 64; ++k) amax = std::max(amax, std::fabsf(__half2float(blk_src[k])));
                            float d = amax / 127.0f;
                            dst.d_fp16 = __half_as_ushort(__float2half(d));
                            dst.pad = 0;
                            for (int k = 0; k < 64; ++k) {
                                float v = __half2float(blk_src[k]);
                                float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                                int q = static_cast<int>(std::lrintf(v * inv_d));
                                q = std::max(-127, std::min(127, q));
                                uint8_t uq = static_cast<uint8_t>(static_cast<int8_t>(q));
                                int g = k >> 2;  // 0..15
                                dst.qs[((g & 7) << 1) | (g >> 3)] |= static_cast<int32_t>(uq) << (8 * (k & 3));
                            }
                        }
                    }
                    void* d_q8 = nullptr;
                    size_t q8_bytes = q8_host.size() * sizeof(BlockQ8W64);
                    GLIM_HIP_CHECK(hipMalloc(&d_q8, q8_bytes));
                    GLIM_HIP_CHECK(hipMemcpy(d_q8, q8_host.data(), q8_bytes, hipMemcpyHostToDevice));
                    all_allocs.push_back(d_q8);
                    L.ffn_conv_proj_q8 = (const BlockQ8W64*)d_q8;
                }
            }
        }
        printf("[dflash] Loaded %s (%d tensors, %d layers)\n", path.c_str(), header.num_tensors, DFLASH_LAYERS);
    }

    void init(int dev_id = 0) {
        gpu_id = dev_id;
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        GLIM_HIP_CHECK(hipStreamCreate(&stream));

        // KV cache
        kv.init();

        // Выделение буферов
        GLIM_HIP_CHECK(hipMalloc(&d_enc_in, 5 * HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_enc_out, HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_inject_k, DFLASH_KV_HEADS * HEAD_DIM * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_inject_v, DFLASH_KV_HEADS * HEAD_DIM * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_block_embd, 256 * HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_block_h, 256 * HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_block_norm, 256 * HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_q, DFLASH_BLOCK_SIZE * DFLASH_HEADS * HEAD_DIM * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_k, 256 * DFLASH_KV_HEADS * HEAD_DIM * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_v, 256 * DFLASH_KV_HEADS * HEAD_DIM * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_attn_out, DFLASH_BLOCK_SIZE * DFLASH_HEADS * HEAD_DIM * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_ffn_gate, DFLASH_BLOCK_SIZE * INTERMEDIATE_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_ffn_up, DFLASH_BLOCK_SIZE * INTERMEDIATE_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_ffn_act, DFLASH_BLOCK_SIZE * INTERMEDIATE_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_ffn_up_buf, DFLASH_BLOCK_SIZE * INTERMEDIATE_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_q8_buf, 256 * ((5 * HIDDEN_SIZE) / 64) * sizeof(BlockQ8W64)));
        GLIM_HIP_CHECK(hipMalloc(&d_ffn_out, 256 * HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_conv_dyn, DFLASH_BLOCK_SIZE * 1664 * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_conv_out, 256 * HIDDEN_SIZE * sizeof(__half)));
        GLIM_HIP_CHECK(hipMalloc(&d_gate, DFLASH_BLOCK_SIZE * DFLASH_SELECTOR_RANK * sizeof(__half)));

        // v1.7.1: GPU0 buffers for Selector Lattice Walk kernel
        GLIM_HIP_CHECK(hipMalloc(&d_cand_ids, 16 * 16 * sizeof(int)));
        GLIM_HIP_CHECK(hipMalloc(&d_cand_unary, 16 * 16 * sizeof(float)));
        GLIM_HIP_CHECK(hipMalloc(&d_walk_tokens, 16 * sizeof(int)));
        GLIM_HIP_CHECK(hipMalloc(&d_walk_count, sizeof(int)));

        // HIP Graph: device-буфер для pos_base/cache_len (ptr-ядра читают оттуда)
        GLIM_HIP_CHECK(hipMalloc(&d_pos_info, 2 * sizeof(int)));

        h_block_embd.resize(256 * HIDDEN_SIZE);
        h_block_h.resize(256 * HIDDEN_SIZE);

        printf("[dflash] Initialized on GPU%d (KV cache %d slots x %d heads x %d)\n",
               gpu_id, kv.max_slots, DFLASH_KV_HEADS, HEAD_DIM);
    }

    void destroy() {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        kv.destroy();
        for (void* p : all_allocs) if (p) hipFree(p);
        all_allocs.clear();
        if (d_enc_in) hipFree(d_enc_in);
        if (d_enc_out) hipFree(d_enc_out);
        if (d_inject_k) hipFree(d_inject_k);
        if (d_inject_v) hipFree(d_inject_v);
        if (d_block_embd) hipFree(d_block_embd);
        if (d_block_h) hipFree(d_block_h);
        if (d_block_norm) hipFree(d_block_norm);
        if (d_q) hipFree(d_q);
        if (d_k) hipFree(d_k);
        if (d_v) hipFree(d_v);
        if (d_attn_out) hipFree(d_attn_out);
        if (d_ffn_gate) hipFree(d_ffn_gate);
        if (d_ffn_up) hipFree(d_ffn_up);
        if (d_ffn_act) hipFree(d_ffn_act);
        if (d_ffn_out) hipFree(d_ffn_out);
        if (d_conv_dyn) hipFree(d_conv_dyn);
        if (d_conv_out) hipFree(d_conv_out);
        if (d_gate) hipFree(d_gate);
        // v1.7.1: free Selector Lattice Walk buffers
        if (d_cand_ids) hipFree(d_cand_ids);
        if (d_cand_unary) hipFree(d_cand_unary);
        if (d_walk_tokens) hipFree(d_walk_tokens);
        if (d_walk_count) hipFree(d_walk_count);
        if (d_pos_info) hipFree(d_pos_info);
        for (int b = 1; b <= 16; ++b) {
            if (g_draft_exec[b]) hipGraphExecDestroy(g_draft_exec[b]);
            g_draft_exec[b] = nullptr;
        }
        if (g_enc_inject_exec) hipGraphExecDestroy(g_enc_inject_exec);
        g_enc_inject_exec = nullptr;
        if (stream) hipStreamDestroy(stream);
    }

    // ------------------------------------------------------------------------
    // Encoder: 5 целевых hidden-состояний [5, 6656] -> fc -> enc_norm -> [6656]
    // ------------------------------------------------------------------------
    void encode(const __half* target_feats_5x6656, __half* out_6656) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        // Копируем 5x6656 на GPU
        GLIM_HIP_CHECK(hipMemcpy(d_enc_in, target_feats_5x6656, 5 * HIDDEN_SIZE * sizeof(__half), target_feats_on_dev ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice));

        // fc: [6656, 33280] Q4 @ [33280] -> [6656]
        hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, stream,
                           fc, d_enc_in, d_enc_out, HIDDEN_SIZE, 5 * HIDDEN_SIZE);

        // enc_norm: RMSNorm [6656]
        hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(1), dim3(256), 0, stream,
                           d_enc_out, enc_norm, d_enc_out, HIDDEN_SIZE, RMS_EPS);

        GLIM_HIP_CHECK(hipStreamSynchronize(stream));
        GLIM_HIP_CHECK(hipMemcpy(out_6656, d_enc_out, HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost));
    }

    // ------------------------------------------------------------------------
    // Encode + Inject целиком на GPU (target_feats_on_dev == true):
    // БЕЗ hipStreamSynchronize и БЕЗ копий на хост — K/V gemv читают d_enc_out
    // напрямую сразу после rmsnorm (порядок гарантируется очередью stream).
    // ------------------------------------------------------------------------
    void encode_inject_dev(const __half* target_feats_5x6656, int pos) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));

        // 1. Копируем 5x6656 фич на GPU (D2D, async — хост не участвует)
        GLIM_HIP_CHECK(hipMemcpyAsync(d_enc_in, target_feats_5x6656, 5 * HIDDEN_SIZE * sizeof(__half),
                                      hipMemcpyDeviceToDevice, stream));

        // 2. pos -> d_pos_info[0] (RoPE и kv_write читают позицию с устройства)
        GLIM_HIP_CHECK(hipMemcpyAsync(d_pos_info, &pos, sizeof(int), hipMemcpyHostToDevice, stream));

        auto run_enc_inject = [&]() {
            // 3. fc: [6656, 33280] Q4 @ [33280] -> d_enc_out
            hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, stream,
                               fc, d_enc_in, d_enc_out, HIDDEN_SIZE, 5 * HIDDEN_SIZE);

            // 4. enc_norm: RMSNorm [6656] (in-place в d_enc_out)
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(1), dim3(256), 0, stream,
                               d_enc_out, enc_norm, d_enc_out, HIDDEN_SIZE, RMS_EPS);

            // 5. Inject: K/V проекции читают d_enc_out напрямую, запись в KV-кэш
            for (int i = 0; i < DFLASH_LAYERS; ++i) {
                const auto& L = layers[i];

                // K = attn_k @ d_enc_out [1024, 6656] -> [1024]
                hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((DFLASH_KV_HEADS * HEAD_DIM + 3) / 4), dim3(256), 0, stream,
                                   L.attn_k, d_enc_out, d_inject_k, DFLASH_KV_HEADS * HEAD_DIM, HIDDEN_SIZE);

                // V = attn_v @ d_enc_out [1024, 6656] -> [1024]
                hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((DFLASH_KV_HEADS * HEAD_DIM + 3) / 4), dim3(256), 0, stream,
                                   L.attn_v, d_enc_out, d_inject_v, DFLASH_KV_HEADS * HEAD_DIM, HIDDEN_SIZE);

                // K-norm: per-head RMSNorm [8 heads, 128]
                hipLaunchKernelGGL(dflash_qk_norm_kernel, dim3(DFLASH_KV_HEADS), dim3(64), 0, stream,
                                   nullptr, d_inject_k, nullptr, L.k_norm, 0, DFLASH_KV_HEADS, HEAD_DIM, RMS_EPS);

                // RoPE для K (позиция из d_pos_info[0], b = 0)
                hipLaunchKernelGGL(dflash_rope_single_ptr_kernel, dim3(DFLASH_KV_HEADS), dim3(64), 0, stream,
                                   d_inject_k, d_pos_info, ROPE_THETA);

                // Запись в KV-кэш: [max_slots, 8, 128], слот = d_pos_info[0] & (max_slots - 1)
                hipLaunchKernelGGL(dflash_kv_write_ptr_kernel, dim3((DFLASH_KV_HEADS * HEAD_DIM + 255) / 256), dim3(256), 0, stream,
                                   d_inject_k, d_inject_v,
                                   kv.d_k + i * kv.layer_stride(), kv.d_v + i * kv.layer_stride(),
                                   d_pos_info, kv.max_slots);
            }
        };

        // v1.5.1: HIP Graph — захват конвейера один раз, затем replay
        // (18 последовательных запусков ядер с хоста -> 1 hipGraphLaunch).
        if (g_enc_inject_exec == nullptr) {
            hipGraph_t graph;
            GLIM_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            run_enc_inject();
            GLIM_HIP_CHECK(hipStreamEndCapture(stream, &graph));
            GLIM_HIP_CHECK(hipGraphInstantiate(&g_enc_inject_exec, graph, nullptr, nullptr, 0));
            GLIM_HIP_CHECK(hipGraphDestroy(graph));
        }
        GLIM_HIP_CHECK(hipGraphLaunch(g_enc_inject_exec, stream));

        kv.cur_len = std::max(kv.cur_len, pos + 1);
        // БЕЗ hipStreamSynchronize: очередь stream гарантирует порядок,
        // а последующий decode_block/topk выровняются на том же stream.
    }

    // ------------------------------------------------------------------------
    // Inject: K/V проекции из enc_out [6656] -> запись в KV-кэш (позиция pos)
    // ------------------------------------------------------------------------

    void encode_inject_batch_dev(const __half* d_snaps_cx5x6656, int pos_base, int count) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        if (count >= 2 && count <= 256) {
            hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3(((5 * HIDDEN_SIZE) / 64 + 3) / 4, count), dim3(256), 0, stream,
                               d_snaps_cx5x6656, d_q8_buf, 5 * HIDDEN_SIZE);
            hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((HIDDEN_SIZE + 7) / 8, (count + 7) / 8), dim3(256), 0, stream,
                               fc, d_q8_buf, d_block_h, HIDDEN_SIZE, 5 * HIDDEN_SIZE, count);
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(count), dim3(256), 0, stream,
                               d_block_h, enc_norm, d_block_norm, HIDDEN_SIZE, RMS_EPS);
            hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, count), dim3(256), 0, stream,
                               d_block_norm, d_q8_buf, HIDDEN_SIZE);
            for (int i = 0; i < DFLASH_LAYERS; ++i) {
                const auto& L = layers[i];
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((DFLASH_KV_HEADS * HEAD_DIM + 7) / 8, (count + 7) / 8), dim3(256), 0, stream,
                                   L.attn_k, d_q8_buf, d_k, DFLASH_KV_HEADS * HEAD_DIM, HIDDEN_SIZE, count);
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((DFLASH_KV_HEADS * HEAD_DIM + 7) / 8, (count + 7) / 8), dim3(256), 0, stream,
                                   L.attn_v, d_q8_buf, d_v, DFLASH_KV_HEADS * HEAD_DIM, HIDDEN_SIZE, count);
                hipLaunchKernelGGL(dflash_qk_norm_kernel, dim3(DFLASH_KV_HEADS, count), dim3(64), 0, stream,
                                   nullptr, d_k, nullptr, L.k_norm, 0, DFLASH_KV_HEADS, HEAD_DIM, RMS_EPS);
                hipLaunchKernelGGL(dflash_rope_kernel, dim3(DFLASH_KV_HEADS, count), dim3(64), 0, stream,
                                   d_k, pos_base, ROPE_THETA);
                int write_slot = pos_base % kv.max_slots;
                int first_part = std::min(count, kv.max_slots - write_slot);
                int second_part = count - first_part;
                size_t row_elems = static_cast<size_t>(DFLASH_KV_HEADS) * HEAD_DIM;
                size_t kv_off1 = i * kv.layer_stride() + static_cast<size_t>(write_slot) * row_elems;
                GLIM_HIP_CHECK(hipMemcpyAsync(kv.d_k + kv_off1, d_k, first_part * row_elems * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                GLIM_HIP_CHECK(hipMemcpyAsync(kv.d_v + kv_off1, d_v, first_part * row_elems * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                if (second_part > 0) {
                    size_t kv_off2 = i * kv.layer_stride();
                    GLIM_HIP_CHECK(hipMemcpyAsync(kv.d_k + kv_off2, d_k + first_part * row_elems, second_part * row_elems * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                    GLIM_HIP_CHECK(hipMemcpyAsync(kv.d_v + kv_off2, d_v + first_part * row_elems, second_part * row_elems * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                }
            }
            kv.cur_len = pos_base + count;
            GLIM_HIP_CHECK(hipStreamSynchronize(stream));
        } else {
            __half enc_tmp[HIDDEN_SIZE];
            encode(d_snaps_cx5x6656, enc_tmp);
            inject(enc_tmp, pos_base);
        }
    }

    void inject(const __half* enc_out_6656, int pos) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        GLIM_HIP_CHECK(hipMemcpy(d_enc_out, enc_out_6656, HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice));

        int write_slot = pos % kv.max_slots;
        for (int i = 0; i < DFLASH_LAYERS; ++i) {
            const auto& L = layers[i];

            // K = attn_k @ enc_out [1024, 6656] -> [1024]
            hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((DFLASH_KV_HEADS * HEAD_DIM + 3) / 4), dim3(256), 0, stream,
                               L.attn_k, d_enc_out, d_inject_k, DFLASH_KV_HEADS * HEAD_DIM, HIDDEN_SIZE);

            // V = attn_v @ enc_out [1024, 6656] -> [1024]
            hipLaunchKernelGGL(gemv_q4_w64_kernel, dim3((DFLASH_KV_HEADS * HEAD_DIM + 3) / 4), dim3(256), 0, stream,
                               L.attn_v, d_enc_out, d_inject_v, DFLASH_KV_HEADS * HEAD_DIM, HIDDEN_SIZE);

            // K-norm: per-head RMSNorm [8 heads, 128]
            hipLaunchKernelGGL(dflash_qk_norm_kernel, dim3(DFLASH_KV_HEADS), dim3(64), 0, stream,
                               nullptr, d_inject_k, nullptr, L.k_norm, 0, DFLASH_KV_HEADS, HEAD_DIM, RMS_EPS);

            // RoPE для K (позиция pos)
            hipLaunchKernelGGL(dflash_rope_kernel, dim3(DFLASH_KV_HEADS), dim3(64), 0, stream,
                               d_inject_k, pos, ROPE_THETA);

            // Запись в KV-кэш: [max_slots, 8, 128]
            size_t kv_off = i * kv.layer_stride() + (static_cast<size_t>(write_slot) * DFLASH_KV_HEADS) * HEAD_DIM;
            GLIM_HIP_CHECK(hipMemcpyAsync(kv.d_k + kv_off, d_inject_k, DFLASH_KV_HEADS * HEAD_DIM * sizeof(__half),
                                          hipMemcpyDeviceToDevice, stream));
            GLIM_HIP_CHECK(hipMemcpyAsync(kv.d_v + kv_off, d_inject_v, DFLASH_KV_HEADS * HEAD_DIM * sizeof(__half),
                                          hipMemcpyDeviceToDevice, stream));
        }

        kv.cur_len = std::max(kv.cur_len, pos + 1);
    }

    // ------------------------------------------------------------------------
    // Decoder: блок [16, 6656] -> 5 слоёв -> output_norm -> [16, 6656]
    // HIP Graph: захват один раз на active_block, затем replay через hipGraphLaunch
    // ------------------------------------------------------------------------
    void decode_block(const __half* block_embd_16x6656, __half* out_16x6656, int active_block = DFLASH_BLOCK_SIZE) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        // d_block_embd уже заполнен в draft_block; хостовое копирование только для прямого вызова из tests/test_dflash.cpp
        if (!anchor_on_dev && block_embd_16x6656 != nullptr) {
            GLIM_HIP_CHECK(hipMemcpy(d_block_embd, block_embd_16x6656, active_block * HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice));
        }
        GLIM_HIP_CHECK(hipMemcpyAsync(d_block_h, d_block_embd, active_block * HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice, stream));

        int pos_base = std::max(0, kv.cur_len - 1);
        int cache_len = kv.cur_len;

        // Обновляем d_pos_info через H2D memcpy (вне захвата графа)
        int h_pos[2] = {pos_base, cache_len};
        GLIM_HIP_CHECK(hipMemcpyAsync(d_pos_info, h_pos, 2 * sizeof(int), hipMemcpyHostToDevice, stream));

        // Лямбда: тело 5 слоёв + финальный rmsnorm (использует ptr-ядра для rope/attn)
        auto run_layers = [&]() {
            for (int i = 0; i < DFLASH_LAYERS; ++i) {
                const auto& L = layers[i];

                // 1. attn_norm
                hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(active_block), dim3(256), 0, stream,
                                   d_block_h, L.attn_norm, d_block_norm, HIDDEN_SIZE, RMS_EPS);

                // 2-3. Dynamic conv (side=0) по всем 6656 каналам и всем active_block токенам
                // Квантование d_block_norm -> d_q8_buf, затем Q8×Q8 GEMM (вместо FP16-GEMV)
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, active_block), dim3(256), 0, stream, d_block_norm, d_q8_buf, HIDDEN_SIZE);
                hipLaunchKernelGGL(gemm_q8_q8_2row_reg_kernel, dim3((1664 + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                                   L.attn_conv_proj_q8, d_q8_buf, d_conv_dyn, 1664, HIDDEN_SIZE, active_block);
                hipLaunchKernelGGL(dflash_dyn_conv_f16_kernel, dim3(active_block, (HIDDEN_SIZE + 255) / 256), dim3(256), 0, stream,
                                   d_block_norm, nullptr, L.attn_conv_base, d_conv_dyn, d_conv_out, HIDDEN_SIZE, active_block, 0, 0);

                // 4. Q/K/V проекции (4-Row Register-Only sdot4)
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, active_block), dim3(256), 0, stream, d_conv_out, d_q8_buf, HIDDEN_SIZE);
                hipLaunchKernelGGL(fused_qkvg_2row_reg_kernel, dim3((6144 + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                                   L.attn_q, L.attn_k, L.attn_v, nullptr, d_q8_buf, d_q, d_k, d_v, nullptr, DFLASH_HEADS * HEAD_DIM, DFLASH_KV_HEADS * HEAD_DIM, 0, HIDDEN_SIZE, active_block);

                // 5-6. QK-norm + RoPE (ptr-вариант: позиция из d_pos_info[0])
                hipLaunchKernelGGL(dflash_qk_norm_kernel, dim3(DFLASH_HEADS + DFLASH_KV_HEADS, active_block), dim3(64), 0, stream,
                                   d_q, d_k, L.q_norm, L.k_norm, DFLASH_HEADS, DFLASH_KV_HEADS, HEAD_DIM, RMS_EPS);
                hipLaunchKernelGGL(dflash_rope_ptr_kernel, dim3(DFLASH_HEADS, active_block), dim3(64), 0, stream, d_q, d_pos_info, ROPE_THETA);
                hipLaunchKernelGGL(dflash_rope_ptr_kernel, dim3(DFLASH_KV_HEADS, active_block), dim3(64), 0, stream, d_k, d_pos_info, ROPE_THETA);

                // 7-9. Non-causal attn (ptr-вариант: cache_len из d_pos_info[1]) -> wo -> Dynamic conv (side=1)
                hipLaunchKernelGGL(dflash_noncausal_attn_f16_ptr_kernel, dim3(DFLASH_HEADS, active_block), dim3(64), 0, stream,
                                   d_q, d_k, d_v, kv.d_k + i * kv.layer_stride(), kv.d_v + i * kv.layer_stride(),
                                   d_attn_out, d_pos_info, kv.max_slots, active_block);
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3(((DFLASH_HEADS * HEAD_DIM) / 64 + 3) / 4, active_block), dim3(256), 0, stream, d_attn_out, d_q8_buf, DFLASH_HEADS * HEAD_DIM);
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((HIDDEN_SIZE + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                                   L.attn_out, d_q8_buf, d_ffn_out, HIDDEN_SIZE, DFLASH_HEADS * HEAD_DIM, active_block);
                hipLaunchKernelGGL(dflash_dyn_conv_f16_kernel, dim3(active_block, (HIDDEN_SIZE + 255) / 256), dim3(256), 0, stream,
                                   d_ffn_out, nullptr, L.attn_conv_base, d_conv_dyn, d_conv_out, HIDDEN_SIZE, active_block, 1, 0);

                // 10-12. Residual + ffn_norm + Dynamic conv (side=0)
                hipLaunchKernelGGL(dflash_residual_add_kernel, dim3((active_block * HIDDEN_SIZE + 255) / 256), dim3(256), 0, stream,
                                   d_block_h, d_conv_out, active_block * HIDDEN_SIZE);
                hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(active_block), dim3(256), 0, stream,
                                   d_block_h, L.ffn_norm, d_block_norm, HIDDEN_SIZE, RMS_EPS);
                // Квантование d_block_norm -> d_q8_buf, затем Q8×Q8 GEMM (вместо FP16-GEMV)
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, active_block), dim3(256), 0, stream, d_block_norm, d_q8_buf, HIDDEN_SIZE);
                hipLaunchKernelGGL(gemm_q8_q8_2row_reg_kernel, dim3((1664 + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                                   L.ffn_conv_proj_q8, d_q8_buf, d_conv_dyn, 1664, HIDDEN_SIZE, active_block);
                hipLaunchKernelGGL(dflash_dyn_conv_f16_kernel, dim3(active_block, (HIDDEN_SIZE + 255) / 256), dim3(256), 0, stream,
                                   d_block_norm, nullptr, L.ffn_conv_base, d_conv_dyn, d_conv_out, HIDDEN_SIZE, active_block, 0, 0);

                // 13-15. SwiGLU FFN + Dynamic conv (side=1) + Residual (4-Row Register-Only sdot4)
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, active_block), dim3(256), 0, stream, d_conv_out, d_q8_buf, HIDDEN_SIZE);
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((INTERMEDIATE_SIZE + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                                   L.ffn_gate, d_q8_buf, d_ffn_act, INTERMEDIATE_SIZE, HIDDEN_SIZE, active_block);
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((INTERMEDIATE_SIZE + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                                   L.ffn_up, d_q8_buf, d_ffn_up_buf, INTERMEDIATE_SIZE, HIDDEN_SIZE, active_block);
                hipLaunchKernelGGL(swiglu_mul_f16_kernel, dim3((active_block * INTERMEDIATE_SIZE + 255) / 256), dim3(256), 0, stream,
                                   d_ffn_act, d_ffn_up_buf, d_ffn_act, active_block * INTERMEDIATE_SIZE);
                hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((INTERMEDIATE_SIZE / 64 + 3) / 4, active_block), dim3(256), 0, stream, d_ffn_act, d_q8_buf, INTERMEDIATE_SIZE);
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((HIDDEN_SIZE + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                                   L.ffn_down, d_q8_buf, d_ffn_out, HIDDEN_SIZE, INTERMEDIATE_SIZE, active_block);
                hipLaunchKernelGGL(dflash_dyn_conv_f16_kernel, dim3(active_block, (HIDDEN_SIZE + 255) / 256), dim3(256), 0, stream,
                                   d_ffn_out, nullptr, L.ffn_conv_base, d_conv_dyn, d_conv_out, HIDDEN_SIZE, active_block, 1, 0);
                hipLaunchKernelGGL(dflash_residual_add_kernel, dim3((active_block * HIDDEN_SIZE + 255) / 256), dim3(256), 0, stream,
                                   d_block_h, d_conv_out, active_block * HIDDEN_SIZE);
            }

            // 16. output_norm -> в d_block_norm (не in-place!)
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(active_block), dim3(256), 0, stream,
                               d_block_h, output_norm, d_block_norm, HIDDEN_SIZE, RMS_EPS);
        };

        // HIP Graph: захват один раз на active_block, затем replay
        if (g_draft_exec[active_block] == nullptr) {
            hipGraph_t graph;
            GLIM_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            run_layers();
            GLIM_HIP_CHECK(hipStreamEndCapture(stream, &graph));
            GLIM_HIP_CHECK(hipGraphInstantiate(&g_draft_exec[active_block], graph, nullptr, nullptr, 0));
            GLIM_HIP_CHECK(hipGraphDestroy(graph));
        }
        GLIM_HIP_CHECK(hipGraphLaunch(g_draft_exec[active_block], stream));

        // D2H копируем только если topk_dev_fn == nullptr (иначе результат читается на GPU)
        if (topk_dev_fn == nullptr && out_16x6656 != nullptr && active_block > 1) {
            GLIM_HIP_CHECK(hipMemcpy(out_16x6656 + HIDDEN_SIZE, d_block_norm + HIDDEN_SIZE, (active_block - 1) * HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost));
        }
    }

    void compute_gate(const __half* h_16x6656, __half* out_16x256, int active_block = DFLASH_BLOCK_SIZE) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        if (h_16x6656 != nullptr) GLIM_HIP_CHECK(hipMemcpy(d_block_norm, h_16x6656, active_block * HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice));
        compute_gate_from_dev(active_block, out_16x256);
    }

    void compute_gate_from_dev(int active_block, __half* out_16x256) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        // Патч 1.4.1: Q8×Q8 sdot4 GEMM вместо FP16 GEMV (при active_block 2..4)
        if (active_block >= 2 && active_block <= 4 && selector_hidden_q8 != nullptr) {
            hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, active_block), dim3(256), 0, stream,
                               d_block_norm, d_q8_buf, HIDDEN_SIZE);
            hipLaunchKernelGGL(gemm_q8_q8_2row_reg_kernel, dim3((DFLASH_SELECTOR_RANK + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                               selector_hidden_q8, d_q8_buf, d_gate, DFLASH_SELECTOR_RANK, HIDDEN_SIZE, active_block);
        } else {
            hipLaunchKernelGGL(dflash_f16_gemv_kernel, dim3((DFLASH_SELECTOR_RANK + 3) / 4), dim3(256), 0, stream,
                               selector_hidden, d_block_norm, d_gate, DFLASH_SELECTOR_RANK, HIDDEN_SIZE, active_block);
        }
        GLIM_HIP_CHECK(hipStreamSynchronize(stream));
        GLIM_HIP_CHECK(hipMemcpy(out_16x256, d_gate, active_block * DFLASH_SELECTOR_RANK * sizeof(__half), hipMemcpyDeviceToHost));
    }

    // v1.7.1: Async gate computation WITHOUT hipStreamSynchronize and WITHOUT D2H copy
    // Launches quantize + GEMM kernels on GPU0 stream, leaves d_gate on device for lattice walk kernel.
    void compute_gate_async(int active_block) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        // Q8×Q8 sdot4 GEMM for active_block 2..4 (same as compute_gate_from_dev)
        if (active_block >= 2 && active_block <= 4 && selector_hidden_q8 != nullptr) {
            hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((HIDDEN_SIZE / 64 + 3) / 4, active_block), dim3(256), 0, stream,
                               d_block_norm, d_q8_buf, HIDDEN_SIZE);
            hipLaunchKernelGGL(gemm_q8_q8_2row_reg_kernel, dim3((DFLASH_SELECTOR_RANK + 7) / 8, (active_block + 3) / 4), dim3(256), 0, stream,
                               selector_hidden_q8, d_q8_buf, d_gate, DFLASH_SELECTOR_RANK, HIDDEN_SIZE, active_block);
        } else {
            hipLaunchKernelGGL(dflash_f16_gemv_kernel, dim3((DFLASH_SELECTOR_RANK + 3) / 4), dim3(256), 0, stream,
                               selector_hidden, d_block_norm, d_gate, DFLASH_SELECTOR_RANK, HIDDEN_SIZE, active_block);
        }
        // NO hipStreamSynchronize, NO hipMemcpy — d_gate stays on device
    }

    // ------------------------------------------------------------------------
    // draft_block: полный цикл DFlash-2 (encoder + inject + decode + Selector Lattice Walk)
    // ------------------------------------------------------------------------
        using TopK16Fn = std::function<void(const __half* h_block, int count, std::vector<std::vector<int>>& out_ids, std::vector<std::vector<float>>& out_vals)>;

    std::function<void(const __half*, int, std::vector<std::vector<int>>&, std::vector<std::vector<float>>&)> topk_dev_fn = nullptr;
    bool target_feats_on_dev = false;
    bool anchor_on_dev = false;
    __half* d_ffn_up_buf = nullptr;
    BlockQ8W64* d_q8_buf = nullptr;
    std::vector<int> draft_block(const __half* target_feats_5x6656, const __half* anchor_embd_6656,
                                 const __half* mask_embd_6656, int pos, int anchor_id = 0,
                                 TopK16Fn topk_fn = nullptr, float p_min = 0.01f, int max_draft = 3,
                                 bool softcap_post = false) {
        int active_block = std::min(DFLASH_BLOCK_SIZE, max_draft + 1); // 1 anchor + max_draft draft (max_draft=3 → 4 токена, batch 4 в 2row_reg без VGPR spill)

        // 1. Encoder + 2. Inject
        if (target_feats_on_dev) {
            // Полностью на GPU: без hipStreamSynchronize и без хост-копий
            encode_inject_dev(target_feats_5x6656, pos);
        } else {
            __half enc_out[6656];
            encode(target_feats_5x6656, enc_out);
            inject(enc_out, pos);
        }

        // 3. Build block embeddings: [anchor, MASK x (active_block - 1)]
        if (anchor_on_dev) {
            GLIM_HIP_CHECK(hipSetDevice(gpu_id));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_block_embd, anchor_embd_6656, HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice, stream));
            for (int t = 1; t < active_block; ++t) {
                GLIM_HIP_CHECK(hipMemcpyAsync(d_block_embd + t * HIDDEN_SIZE, mask_embd_6656, HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice, stream));
            }
        } else {
            std::memcpy(h_block_embd.data(), anchor_embd_6656, HIDDEN_SIZE * sizeof(__half));
            for (int t = 1; t < active_block; ++t) {
                std::memcpy(h_block_embd.data() + t * HIDDEN_SIZE, mask_embd_6656, HIDDEN_SIZE * sizeof(__half));
            }
            GLIM_HIP_CHECK(hipSetDevice(gpu_id));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_block_embd, h_block_embd.data(), active_block * HIDDEN_SIZE * sizeof(__half), hipMemcpyHostToDevice, stream));
        }

        // 4. Decode block (прогоняем active_block позиций)
        __half h_block[DFLASH_BLOCK_SIZE * 6656];
        decode_block(h_block_embd.data(), h_block, active_block);

        // 5. Selector gate = selector_hidden @ h_block [16, 256]
        __half gate[DFLASH_BLOCK_SIZE * 256];
        compute_gate_from_dev(active_block, gate);

        h_draft_tokens.clear();
        if (!topk_fn || h_sel_prev.empty() || h_sel_next.empty()) {
            // Автономный smoke-тест без основной модели: используем сам selector_next как unary-оценку
            int pred_id = anchor_id;
            for (int t = 1; t < active_block; ++t) {
                const __half* g_t = gate + t * DFLASH_SELECTOR_RANK;
                const __half* p_vec = h_sel_prev.data() + static_cast<size_t>(pred_id) * DFLASH_SELECTOR_RANK;
                float cond[DFLASH_SELECTOR_RANK];
                for (int r = 0; r < DFLASH_SELECTOR_RANK; ++r) cond[r] = __half2float(p_vec[r]) * __half2float(g_t[r]);
                int best_v = 1;
                float best_s = -1e30f;
                for (int v = 0; v < VOCAB_SIZE; v += 64) {
                    const __half* n_vec = h_sel_next.data() + static_cast<size_t>(v) * DFLASH_SELECTOR_RANK;
                    float dot = 0.0f;
                    for (int r = 0; r < DFLASH_SELECTOR_RANK; ++r) dot += __half2float(n_vec[r]) * cond[r];
                    if (dot > best_s) { best_s = dot; best_v = v; }
                }
                h_draft_tokens.push_back(best_v);
                pred_id = best_v;
            }
            return h_draft_tokens;
        }

        // 6. GPU Top-16 по первым 8 позициям (1 проход 8-way GEMM при полном окне 16 в драфтере)
        int eval_block = std::min(active_block, 6);  // v3.4.2: Инвариант №3 — обученное окно DFlash-2 (max 5 draft tokens при --max-draft 5)
        constexpr int TOP_K = DFLASH_SELECTOR_TOP_K; // 16
        std::vector<std::vector<int>> cand_ids(active_block, std::vector<int>(TOP_K, 0));
        std::vector<std::vector<float>> cand_unary(active_block, std::vector<float>(TOP_K, -1e30f));
        if (eval_block > 1) {
            std::vector<std::vector<int>> sub_ids(eval_block - 1, std::vector<int>(16, 0));
            std::vector<std::vector<float>> sub_vals(eval_block - 1, std::vector<float>(16, 0.0f));
            if (topk_dev_fn) topk_dev_fn(d_block_norm + HIDDEN_SIZE, eval_block - 1, sub_ids, sub_vals);
            else topk_fn(h_block + HIDDEN_SIZE, eval_block - 1, sub_ids, sub_vals);
            for (int t = 1; t < eval_block; ++t) {
                cand_ids[t] = std::move(sub_ids[t - 1]);
                cand_unary[t] = std::move(sub_vals[t - 1]);
                // v2.3.0: dflash_softcap_post = false (before_correction) по умолчанию —
                // compute_batch_topk16_from_hidden* уже применили LOGIT_SCALE + tanh-softcap
                // к логитам ДО Top-16, поэтому cand_unary содержит готовый масштаб и
                // решётка лишь прибавляет dot(prev, next) без повторного softcap.
                // (При softcap_post = true cand_unary содержит только LOGIT_SCALE, и
                // tanh-softcap применяется ПОСЛЕ dot в решётке — GPU kernel и CPU fallback.)
            }
        }
        active_block = eval_block;

        // v1.7.1: GPU0 Selector Lattice Walk kernel (eliminates gate D2H sync and DDR4 walk)
        if (topk_fn != nullptr && selector_prev != nullptr && selector_next != nullptr && active_block > 1) {
            // 1. Async gate computation on GPU0 (no sync, no D2H copy)
            compute_gate_async(active_block);

            // 2. Кандидаты и unary scores для ядра.
            std::vector<int> h_cand_flat((active_block - 1) * 16);
            std::vector<float> h_unary_flat((active_block - 1) * 16);
            for (int t = 1; t < active_block; ++t) {
                for (int j = 0; j < 16; ++j) {
                    h_cand_flat[(t - 1) * 16 + j] = cand_ids[t][j];
                    h_unary_flat[(t - 1) * 16 + j] = cand_unary[t][j];
                }
            }

            // v3.4.0 BUGFIX: восстановлена безусловная синхронизация кандидатов в Coherent
            // Host-Mapped буферы. В v3.3.0 std::memcpy здесь был удалён под предлогом, что
            // device-Top-16 движка всегда пишет слитый top-16 прямо в эти буферы, — но в живом
            // прогоне это не выполнялось для части topk_fn-путей, и dflash_lattice_walk_kernel
            // читал УСТАРЕВШИЕ кандидаты из h_topk_ids[0] (падение tok/step на 4K/64K).
            // Копия всего 4*16*4 = 256 байт (~0.1 мкс) и гарантирует 100% актуальность
            // кандидатов при любом topk_fn.
            const int* k_cand_ids = d_cand_ids;
            const float* k_cand_unary = d_cand_unary;
            if (cand_ids_hostmap != nullptr && cand_unary_hostmap != nullptr) {
                // Безусловная запись свежих кандидатов в Coherent Host-Mapped буферы
                std::memcpy(const_cast<int*>(cand_ids_hostmap), h_cand_flat.data(), h_cand_flat.size() * sizeof(int));
                std::memcpy(const_cast<float*>(cand_unary_hostmap), h_unary_flat.data(), h_unary_flat.size() * sizeof(float));
                // Zero-copy: решётка читает кандидатов напрямую из host-mapped памяти
                k_cand_ids = cand_ids_hostmap;
                k_cand_unary = cand_unary_hostmap;
            } else {
                // Fallback (test_dflash и т.п.): классический H2D в device-буферы
                GLIM_HIP_CHECK(hipMemcpyAsync(d_cand_ids, h_cand_flat.data(), h_cand_flat.size() * sizeof(int), hipMemcpyHostToDevice, stream));
                GLIM_HIP_CHECK(hipMemcpyAsync(d_cand_unary, h_unary_flat.data(), h_unary_flat.size() * sizeof(float), hipMemcpyHostToDevice, stream));
            }

            // 3. Launch lattice walk kernel on GPU0
            hipLaunchKernelGGL(dflash_lattice_walk_kernel, dim3(1), dim3(256), 0, stream,
                               d_gate, selector_prev, selector_next, k_cand_ids, k_cand_unary,
                               anchor_id, active_block, p_min, d_walk_tokens, d_walk_count,
                               softcap_post);

            // 4. Read back only token count and tokens (minimal D2H)
            int h_cnt = 0;
            int h_toks[16] = {0};
            GLIM_HIP_CHECK(hipMemcpyAsync(&h_cnt, d_walk_count, sizeof(int), hipMemcpyDeviceToHost, stream));
            GLIM_HIP_CHECK(hipMemcpyAsync(h_toks, d_walk_tokens, 16 * sizeof(int), hipMemcpyDeviceToHost, stream));
            GLIM_HIP_CHECK(hipStreamSynchronize(stream));

            h_draft_tokens.assign(h_toks, h_toks + h_cnt);
            return h_draft_tokens;
        }

        // Fallback: CPU lattice walk (when topk_fn or selectors not available)
        int pred_tok_id = anchor_id;
        for (int t = 1; t < active_block; ++t) {
            const __half* g_t = gate + t * DFLASH_SELECTOR_RANK;
            const __half* prev_vec = h_sel_prev.data() + static_cast<size_t>(pred_tok_id) * DFLASH_SELECTOR_RANK;

            float cond[DFLASH_SELECTOR_RANK];
            for (int r = 0; r < DFLASH_SELECTOR_RANK; ++r) {
                cond[r] = __half2float(prev_vec[r]) * __half2float(g_t[r]);
            }

            float scores[TOP_K];
            int best_k = 0;
            float max_s = -1e30f;
            for (int j = 0; j < TOP_K; ++j) {
                int cid = cand_ids[t][j];
                const __half* next_vec = h_sel_next.data() + static_cast<size_t>(cid) * DFLASH_SELECTOR_RANK;
                float dot = 0.0f;
                for (int r = 0; r < DFLASH_SELECTOR_RANK; ++r) {
                    dot += __half2float(next_vec[r]) * cond[r];
                }
                scores[j] = dot + cand_unary[t][j];
                // v2.3.0: softcap_post = after_correction — softcap применяется
                // ПОСЛЕ прибавления dot(prev, next); при false (before_correction)
                // cand_unary уже содержит LOGIT_SCALE + tanh-softcap.
                if (softcap_post) {
                    scores[j] = LOGIT_SOFTCAP * std::tanh(scores[j] / LOGIT_SOFTCAP);
                }
                if (scores[j] > max_s) { max_s = scores[j]; best_k = j; }
            }

            // Порог уверенности p_min (как в speculative.cpp:1800)
            if (p_min > 0.0f) {
                float sum_exp = 0.0f;
                for (int j = 0; j < TOP_K; ++j) sum_exp += std::exp(scores[j] - max_s);
                if (1.0f / sum_exp < p_min) break;
            }

            pred_tok_id = cand_ids[t][best_k];
            h_draft_tokens.push_back(pred_tok_id);
        }

        return h_draft_tokens;
    }
};

} // namespace glimmer
