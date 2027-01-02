#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include "model_spec.hpp"

namespace glimmer {

// v1.7.1: Классическая 100%-точная редукция __shfl_down для wave64
// (DPP row_shr искажала dot-product на ROCm 6.0 / gfx906 — возврат к стандартной реализации)
__device__ __forceinline__ float wave64_sum_dpp(float val) {
    for (int o = 32; o > 0; o >>= 1) val += __shfl_down(val, o, 64);
    return val;
}

__global__ void gemv_q4_w64_kernel(
    const BlockQ4W64* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;   // 0..3
    int lane_id = tid & 63;   // 0..63
    int row = blockIdx.x * 4 + wave_id;
    if (row >= rows) return;

    int num_blocks = cols >> 6;
    const BlockQ4W64* row_ptr = weights + static_cast<size_t>(row) * num_blocks;

    int sub_blk  = lane_id >> 3; // 0..7
    int sub_lane = lane_id & 7;  // 0..7
    int byte_off = sub_lane * 4;

    float acc = 0.0f;
    int b = sub_blk;
    for (; b + 7 < num_blocks; b += 8) {
        const BlockQ4W64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(blk->d_fp16));
        uint32_t packed = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);

        int col0 = (b << 6) + byte_off;
        int col1 = col0 + 32;
        // Векторное half2-чтение входного вектора x (4 подряд идущих half на группу).
        float2 xa = __half22float2(*reinterpret_cast<const __half2*>(x + col0));
        float2 xb = __half22float2(*reinterpret_cast<const __half2*>(x + col0 + 2));
        float2 xc = __half22float2(*reinterpret_cast<const __half2*>(x + col1));
        float2 xd = __half22float2(*reinterpret_cast<const __half2*>(x + col1 + 2));
        const float xlo[4] = {xa.x, xa.y, xb.x, xb.y};
        const float xhi[4] = {xc.x, xc.y, xd.x, xd.y};
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint8_t byte_v = (packed >> (k * 8)) & 0xFF;
            float w_lo = static_cast<float>((byte_v & 0x0F) - 8);
            float w_hi = static_cast<float>(((byte_v >> 4) & 0x0F) - 8);
            s += w_lo * xlo[k] + w_hi * xhi[k];
        }
        acc += d * s;
    }

    if (b < num_blocks) {
        const BlockQ4W64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(blk->d_fp16));
        uint32_t packed = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);

        int col0 = (b << 6) + byte_off;
        int col1 = col0 + 32;
        // Векторное half2-чтение входного вектора x (4 подряд идущих half на группу).
        float2 xa = __half22float2(*reinterpret_cast<const __half2*>(x + col0));
        float2 xb = __half22float2(*reinterpret_cast<const __half2*>(x + col0 + 2));
        float2 xc = __half22float2(*reinterpret_cast<const __half2*>(x + col1));
        float2 xd = __half22float2(*reinterpret_cast<const __half2*>(x + col1 + 2));
        const float xlo[4] = {xa.x, xa.y, xb.x, xb.y};
        const float xhi[4] = {xc.x, xc.y, xd.x, xd.y};
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint8_t byte_v = (packed >> (k * 8)) & 0xFF;
            float w_lo = static_cast<float>((byte_v & 0x0F) - 8);
            float w_hi = static_cast<float>(((byte_v >> 4) & 0x0F) - 8);
            s += w_lo * xlo[k] + w_hi * xhi[k];
        }
        acc += d * s;
    }

    for (int offset = 32; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 64);
    }
    if (lane_id == 0) y[row] = __float2half(acc);
}

__global__ void gemm_q4_w64_kernel(
    const BlockQ4W64* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    int batch_size
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int row = blockIdx.x * 4 + wave_id;
    if (row >= rows) return;

    int num_blocks = cols >> 6;
    const BlockQ4W64* row_ptr = weights + static_cast<size_t>(row) * num_blocks;

    int sub_blk  = lane_id >> 3;
    int sub_lane = lane_id & 7;
    int byte_off = sub_lane * 4;

    for (int m_base = 0; m_base < batch_size; m_base += 8) {
        int m_cnt = min(8, batch_size - m_base);
        float acc[8] = {0.0f};

        for (int b = sub_blk; b < num_blocks; b += 8) {
            const BlockQ4W64* blk = row_ptr + b;
            float d = __half2float(__ushort_as_half(blk->d_fp16));
            uint32_t packed = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
            int col0 = (b << 6) + byte_off, col1 = col0 + 32;

            float w_lo[4], w_hi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t bv = (packed >> (k * 8)) & 0xFF;
                w_lo[k] = static_cast<float>((bv & 0x0F) - 8);
                w_hi[k] = static_cast<float>(((bv >> 4) & 0x0F) - 8);
            }

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < m_cnt) {
                    const __half* xm = x + static_cast<size_t>(m_base + m) * cols;
                    float2 a = __half22float2(*reinterpret_cast<const __half2*>(xm + col0));
                    float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(xm + col0 + 2));
                    float2 c = __half22float2(*reinterpret_cast<const __half2*>(xm + col1));
                    float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(xm + col1 + 2));
                    acc[m] += d * (w_lo[0]*a.x + w_lo[1]*a.y + w_lo[2]*b2.x + w_lo[3]*b2.y +
                                   w_hi[0]*c.x + w_hi[1]*c.y + w_hi[2]*d2.x + w_hi[3]*d2.y);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < m_cnt) {
                for (int o = 32; o > 0; o >>= 1) acc[m] += __shfl_down(acc[m], o, 64);
                if (lane_id == 0) y[static_cast<size_t>(m_base + m) * rows + row] = __float2half(acc[m]);
            }
        }
    }
}

__global__ void rmsnorm_f16_kernel(
    const __half* __restrict__ x, const float* __restrict__ weight,
    __half* __restrict__ out, int hidden_size, float eps
) {
    size_t off = static_cast<size_t>(blockIdx.x) * hidden_size;
    x += off;
    out += off;
    __shared__ float s_sum[4];
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    float local_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float v = __half2float(x[i]);
        local_sq += v * v;
    }
    for (int offset = 32; offset > 0; offset >>= 1) local_sq += __shfl_down(local_sq, offset, 64);
    if (lane_id == 0) s_sum[wave_id] = local_sq;
    __syncthreads();
    if (tid == 0) s_sum[0] = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / hidden_size + eps);
    __syncthreads();
    float inv_rms = s_sum[0];
    for (int i = tid; i < hidden_size; i += blockDim.x) out[i] = __float2half(__half2float(x[i]) * inv_rms * weight[i]);
}

__global__ void fused_post_res_pre_norm_f16_kernel(
    const __half* __restrict__ branch_out, const float* __restrict__ post_weight,
    __half* __restrict__ residual, const float* __restrict__ next_pre_weight,
    __half* __restrict__ next_norm_out, int hidden_size, float eps,
    float branch_scale) {   // v1.30: Gemma 4 layer_output_scale (1.0f для Muse/Qwen — bit-identical)
    size_t off = static_cast<size_t>(blockIdx.x) * hidden_size;
    branch_out += off;
    residual += off;
    if (next_norm_out) next_norm_out += off;
    __shared__ float s_sum[4];
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;

    // v1.05: post_weight == nullptr (без post-attention norm, напр. Qwen) ->
    // обычное сложение r = residual + branch_out, без RMSNorm branch_out и post_weight.
    float inv_rms1 = 0.0f;
    if (post_weight != nullptr) {
        float sq1 = 0.0f;
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float v = __half2float(branch_out[i]);
            sq1 += v * v;
        }
        for (int offset = 32; offset > 0; offset >>= 1) sq1 += __shfl_down(sq1, offset, 64);
        if (lane_id == 0) s_sum[wave_id] = sq1;
        __syncthreads();
        if (tid == 0) s_sum[0] = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / hidden_size + eps);
        __syncthreads();
        inv_rms1 = s_sum[0];
    }

    float sq2 = 0.0f;
    if (post_weight != nullptr) {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float r = __half2float(residual[i]) + __half2float(branch_out[i]) * branch_scale * inv_rms1 * post_weight[i];
            residual[i] = __float2half(r);
            sq2 += r * r;
        }
    } else {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float r = __half2float(residual[i]) + __half2float(branch_out[i]) * branch_scale;
            residual[i] = __float2half(r);
            sq2 += r * r;
        }
    }
    for (int offset = 32; offset > 0; offset >>= 1) sq2 += __shfl_down(sq2, offset, 64);
    if (lane_id == 0) s_sum[wave_id] = sq2;
    __syncthreads();
    if (tid == 0) s_sum[0] = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / hidden_size + eps);
    __syncthreads();
    float inv_rms2 = s_sum[0];

    if (next_norm_out != nullptr && next_pre_weight != nullptr) {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            next_norm_out[i] = __float2half(__half2float(residual[i]) * inv_rms2 * next_pre_weight[i]);
        }
    }
}

__global__ void qk_norm_rope_kv_cache_kernel(
    __half* __restrict__ q, __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int num_q_heads, int num_kv_heads, int pos, int cache_slot, float rope_theta, float eps
) {
    int head_idx = blockIdx.x, lane = threadIdx.x;
    bool is_q = (head_idx < num_q_heads);
    int local_h = is_q ? head_idx : (head_idx - num_q_heads);
    if (!is_q && local_h >= num_kv_heads) return;

    __half* vec = is_q ? (q + local_h * 128) : (k + local_h * 128);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;

    int i0 = lane * 2;
    int i1 = i0 + 1;
    float v0 = __half2float(vec[i0]), v1 = __half2float(vec[i1]);
    float sq = v0 * v0 + v1 * v1;
    for (int offset = 32; offset > 0; offset >>= 1) sq += __shfl_down(sq, offset, 64);
    float inv_rms = __shfl(rsqrtf(sq / 128.0f + eps), 0, 64);

    float n0 = v0 * inv_rms * norm_w[i0], n1 = v1 * inv_rms * norm_w[i1];
    float angle = static_cast<float>(pos) / powf(rope_theta, static_cast<float>(lane) / 64.0f);
    float c = cosf(angle), s = sinf(angle);

    __half h0 = __float2half(n0 * c - n1 * s), h1 = __float2half(n1 * c + n0 * s);
    vec[i0] = h0; vec[i1] = h1;

    if (!is_q) {
        size_t kv_off = (static_cast<size_t>(cache_slot) * num_kv_heads + local_h) * 128;
        k_cache[kv_off + i0] = h0; k_cache[kv_off + i1] = h1;
        const __half* v_src = v + local_h * 128;
        v_cache[kv_off + i0] = v_src[i0]; v_cache[kv_off + i1] = v_src[i1];
    }
}

__global__ void gated_attn_decode_f16_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const __half* __restrict__ attn_gate,
    __half* __restrict__ out, int num_q_heads, int num_kv_heads, int seq_len, int max_slots
) {
    int q_head = blockIdx.x;
    if (q_head >= num_q_heads) return;
    int lane = threadIdx.x, kv_head = q_head / (num_q_heads / num_kv_heads);

    const __half* q_ptr = q + q_head * 128;
    float q0 = __half2float(q_ptr[lane]), q1 = __half2float(q_ptr[lane + 64]), scale = rsqrtf(128.0f);
    float max_score = -1e30f, sum_exp = 0.0f, acc0 = 0.0f, acc1 = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        size_t kv_off = (static_cast<size_t>(t & (max_slots - 1)) * num_kv_heads + kv_head) * 128;
        float dot = (q0 * __half2float(k_cache[kv_off + lane]) + q1 * __half2float(k_cache[kv_off + lane + 64])) * scale;
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_down(dot, offset, 64);
        float score = __shfl(dot, 0, 64);

        float new_max = fmaxf(max_score, score);
        float exp_diff = exp2f((max_score - new_max) * 1.44269504f), p = exp2f((score - new_max) * 1.44269504f);
        sum_exp = sum_exp * exp_diff + p;
        acc0 = acc0 * exp_diff + p * __half2float(v_cache[kv_off + lane]);
        acc1 = acc1 * exp_diff + p * __half2float(v_cache[kv_off + lane + 64]);
        max_score = new_max;
    }

    float inv_sum = 1.0f / sum_exp;
    const __half* g_ptr = attn_gate + q_head * 128;
    float g0 = __half2float(g_ptr[lane]), g1 = __half2float(g_ptr[lane + 64]);
    __half* o_ptr = out + q_head * 128;
    o_ptr[lane] = __float2half((acc0 * inv_sum) * (1.0f / (1.0f + expf(-g0))));
    o_ptr[lane + 64] = __float2half((acc1 * inv_sum) * (1.0f / (1.0f + expf(-g1))));
}

__global__ void swiglu_f16_kernel(const __half* __restrict__ gate, const __half* __restrict__ up, __half* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = __half2float(gate[idx]);
        out[idx] = __float2half((g / (1.0f + expf(-g))) * __half2float(up[idx]));
    }
}

__global__ void apply_logit_scale_softcap_kernel(__half* __restrict__ logits, int vocab_size, float scale, float softcap) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vocab_size) {
        float x = __half2float(logits[idx]) * scale;
        logits[idx] = __float2half(softcap * tanhf(x / softcap));
    }
}

// v2.1.5: scale-only (без softcap) для dflash_softcap_post = after_correction:
// LOGIT_SCALE применяется к логитам до Top-16, а tanh-softcap — ПОСЛЕ прибавления
// dot(prev, next) внутри решётки (dflash_lattice_walk_kernel и CPU fallback).
__global__ void apply_logit_scale_kernel(__half* __restrict__ logits, int vocab_size, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vocab_size) {
        logits[idx] = __float2half(__half2float(logits[idx]) * scale);
    }
}



__global__ void fused_qkvg_q4_w64_kernel(
    const BlockQ4W64* __restrict__ w_q, const BlockQ4W64* __restrict__ w_k,
    const BlockQ4W64* __restrict__ w_v, const BlockQ4W64* __restrict__ w_g,
    const __half* __restrict__ x,
    __half* __restrict__ y_q, __half* __restrict__ y_k,
    __half* __restrict__ y_v, __half* __restrict__ y_g,
    int rows_q, int rows_kv, int rows_g, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    int gid = blockIdx.x * 4 + wave_id;
    int total_rows = rows_q + 2 * rows_kv + rows_g;
    if (gid >= total_rows) return;

    const BlockQ4W64* w_mat = nullptr;
    __half* y_mat = nullptr;
    int local_row = 0, mat_rows = 0;
    if (gid < rows_q) { w_mat = w_q; y_mat = y_q; local_row = gid; mat_rows = rows_q; }
    else if (gid < rows_q + rows_kv) { w_mat = w_k; y_mat = y_k; local_row = gid - rows_q; mat_rows = rows_kv; }
    else if (gid < rows_q + 2 * rows_kv) { w_mat = w_v; y_mat = y_v; local_row = gid - rows_q - rows_kv; mat_rows = rows_kv; }
    else { w_mat = w_g; y_mat = y_g; local_row = gid - rows_q - 2 * rows_kv; mat_rows = rows_g; }

    int num_blocks = cols >> 6;
    const BlockQ4W64* row_ptr = w_mat + static_cast<size_t>(local_row) * num_blocks;
    int sub_blk = lane_id >> 3, sub_lane = lane_id & 7, byte_off = sub_lane * 4;

    for (int m_base = 0; m_base < batch_size; m_base += 8) {
        int m_cnt = min(8, batch_size - m_base);
        float acc[8] = {0.0f};

        for (int b = sub_blk; b < num_blocks; b += 8) {
            const BlockQ4W64* blk = row_ptr + b;
            float d = __half2float(__ushort_as_half(blk->d_fp16));
            uint32_t packed = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
            int col0 = (b << 6) + byte_off, col1 = col0 + 32;
            float w_lo[4], w_hi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t bv = (packed >> (k * 8)) & 0xFF;
                w_lo[k] = static_cast<float>((bv & 0x0F) - 8);
                w_hi[k] = static_cast<float>(((bv >> 4) & 0x0F) - 8);
            }
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < m_cnt) {
                    const __half* xm = x + static_cast<size_t>(m_base + m) * cols;
                    float2 a = __half22float2(*reinterpret_cast<const __half2*>(xm + col0));
                    float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(xm + col0 + 2));
                    float2 c = __half22float2(*reinterpret_cast<const __half2*>(xm + col1));
                    float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(xm + col1 + 2));
                    acc[m] += d * (w_lo[0]*a.x + w_lo[1]*a.y + w_lo[2]*b2.x + w_lo[3]*b2.y +
                                   w_hi[0]*c.x + w_hi[1]*c.y + w_hi[2]*d2.x + w_hi[3]*d2.y);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < m_cnt) {
                for (int o = 32; o > 0; o >>= 1) acc[m] += __shfl_down(acc[m], o, 64);
                if (lane_id == 0) y_mat[static_cast<size_t>(m_base + m) * mat_rows + local_row] = __float2half(acc[m]);
            }
        }
    }
}

__global__ void fused_gate_up_swiglu_q4_w64_kernel(
    const BlockQ4W64* __restrict__ w_gate, const BlockQ4W64* __restrict__ w_up,
    const __half* __restrict__ x, __half* __restrict__ y_act,
    int rows, int cols, int batch_size, int act_mode
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    int row = blockIdx.x * 4 + wave_id;
    if (row >= rows) return;

    int num_blocks = cols >> 6;
    const BlockQ4W64* g_ptr = w_gate + static_cast<size_t>(row) * num_blocks;
    const BlockQ4W64* u_ptr = w_up   + static_cast<size_t>(row) * num_blocks;
    int sub_blk = lane_id >> 3, sub_lane = lane_id & 7, byte_off = sub_lane * 4;

    // v1.10: chunk 8 -> 4 токена (g[4]/u[4] вместо g[8]/u[8]) — снимает pre-existing spill
    // (v0.95: VGPRs Spill=4, ScratchSize=20 от пикового давления g[8]+u[8]+wg/wu[4]).
    // Битовая идентичность: block/byte-назначение (sub_blk/sub_lane) не зависит от m_base,
    // порядок накопления g[m]/u[m] на токен не меняется — меняется только шаг цикла.
    for (int m_base = 0; m_base < batch_size; m_base += 4) {
        int m_cnt = min(4, batch_size - m_base);
        float g[4] = {0.0f}, u[4] = {0.0f};

        for (int b = sub_blk; b < num_blocks; b += 8) {
            int col0 = (b << 6) + byte_off, col1 = col0 + 32;
            const BlockQ4W64* blkg = g_ptr + b;
            float dg = __half2float(__ushort_as_half(blkg->d_fp16));
            
            uint32_t pg = *reinterpret_cast<const uint32_t*>(blkg->qs + byte_off);

            const BlockQ4W64* blku = u_ptr + b;
            float du = __half2float(__ushort_as_half(blku->d_fp16));
            
            uint32_t pu = *reinterpret_cast<const uint32_t*>(blku->qs + byte_off);

            float wg_lo[4], wg_hi[4], wu_lo[4], wu_hi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t bg = (pg >> (k * 8)) & 0xFF;
                uint8_t bu = (pu >> (k * 8)) & 0xFF;
                wg_lo[k] = static_cast<float>((bg & 0x0F) - 8); wg_hi[k] = static_cast<float>(((bg >> 4) & 0x0F) - 8);
                wu_lo[k] = static_cast<float>((bu & 0x0F) - 8); wu_hi[k] = static_cast<float>(((bu >> 4) & 0x0F) - 8);
            }

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < m_cnt) {
                    const __half* xm = x + static_cast<size_t>(m_base + m) * cols;
                    float2 a = __half22float2(*reinterpret_cast<const __half2*>(xm + col0));
                    float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(xm + col0 + 2));
                    float2 c = __half22float2(*reinterpret_cast<const __half2*>(xm + col1));
                    float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(xm + col1 + 2));
                    g[m] += dg * (wg_lo[0]*a.x + wg_lo[1]*a.y + wg_lo[2]*b2.x + wg_lo[3]*b2.y + wg_hi[0]*c.x + wg_hi[1]*c.y + wg_hi[2]*d2.x + wg_hi[3]*d2.y);
                    u[m] += du * (wu_lo[0]*a.x + wu_lo[1]*a.y + wu_lo[2]*b2.x + wu_lo[3]*b2.y + wu_hi[0]*c.x + wu_hi[1]*c.y + wu_hi[2]*d2.x + wu_hi[3]*d2.y);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < m_cnt) {
                for (int o = 32; o > 0; o >>= 1) { g[m] += __shfl_down(g[m], o, 64); u[m] += __shfl_down(u[m], o, 64); }
                if (lane_id == 0) {
                    // v1.10: act_mode 0 = SwiGLU (Muse/Qwen, побитово идентично v0.95);
                    // 1 = GeGLU gelu_tanh (Gemma 3, ARCH_FFN_GEGLU) — формула идентична geglu_mul_f16_kernel.
                    float val;
                    if (act_mode == 0) {
                        val = (g[m] / (1.0f + expf(-g[m]))) * u[m];
                    } else {
                        float gm = g[m];
                        float inner = 0.7978845608f * (gm + 0.044715f * gm * gm * gm);
                        val = 0.5f * gm * (1.0f + tanhf(inner)) * u[m];
                    }
                    y_act[static_cast<size_t>(m_base + m) * rows + row] = __float2half(val);
                }
            }
        }
    }
}



// ============================================================================
// Онлайн-квантование FP16 вектора [batch_size, cols] -> BlockQ8W64 (1 wave64 = 1 блок из 64)
// ============================================================================
__global__ void quantize_f16_to_q8_w64_kernel(
    const __half* __restrict__ x,
    BlockQ8W64* __restrict__ out,
    int cols
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int num_blocks = cols >> 6;
    int g_blk = blockIdx.x * 4 + wave_id;
    int b = blockIdx.y;
    if (g_blk >= num_blocks) return;

    const __half* src = x + (static_cast<size_t>(b) * num_blocks + g_blk) * 64;
    float v = __half2float(src[lane]);
    float amax = fabsf(v);
    for (int o = 32; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, 64));
    }

    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    uint32_t uq = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));

    // Собираем 4 соседних int8 в один int32_t по группам из 4 потоков
    uint32_t q0 = __shfl(uq, (lane & ~3) + 0, 64);
    uint32_t q1 = __shfl(uq, (lane & ~3) + 1, 64);
    uint32_t q2 = __shfl(uq, (lane & ~3) + 2, 64);
    uint32_t q3 = __shfl(uq, (lane & ~3) + 3, 64);

    BlockQ8W64* dst = out + static_cast<size_t>(b) * num_blocks + g_blk;
    if (lane == 0) {
        dst->d_fp16 = __half_as_ushort(__float2half(d));
        dst->pad = 0;
    }
    if ((lane & 3) == 0) {
        int g = lane >> 2;  // 0..15
        dst->qs[((g & 7) << 1) | (g >> 3)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
}

// ============================================================================
// Аппаратный sdot4 (v_dot4_i32_i8) GEMM: Q4_W64 x Q8_W64 (8-way batch)
// ============================================================================
__global__ void gemm_q4_q8_sdot4_kernel(
    const BlockQ4W64* __restrict__ weights,
    const BlockQ8W64* __restrict__ x_q8,
    __half* __restrict__ y,
    int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    int row = blockIdx.x * 4 + wave_id;
    if (row >= rows) return;

    int num_blocks = cols >> 6;
    const BlockQ4W64* row_ptr = weights + static_cast<size_t>(row) * num_blocks;
    int sub_blk = lane_id >> 3, sub_lane = lane_id & 7, byte_off = sub_lane * 4;

    for (int m_base = 0; m_base < batch_size; m_base += 8) {
        int m_cnt = min(8, batch_size - m_base);
        float acc[8] = {0.0f};

        for (int b = sub_blk; b < num_blocks; b += 8) {
            const BlockQ4W64* blk = row_ptr + b;
            float dw = __half2float(__ushort_as_half(blk->d_fp16));
            uint32_t packed = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);

            // Беззаёмная распаковка 8 нибблов в два signed int8x4
            int32_t w_lo = static_cast<int32_t>(((packed & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t w_hi = static_cast<int32_t>((((packed >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < m_cnt) {
                    const BlockQ8W64* xblk = x_q8 + static_cast<size_t>(m_base + m) * num_blocks + b;
                    float dx = __half2float(__ushort_as_half(xblk->d_fp16));
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo, xblk->qs[sub_lane], 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi, xblk->qs[sub_lane + 8], isum, false);
                    acc[m] += (dw * dx) * static_cast<float>(isum);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < m_cnt) {
                for (int o = 32; o > 0; o >>= 1) acc[m] += __shfl_down(acc[m], o, 64);
                if (lane_id == 0) y[static_cast<size_t>(m_base + m) * rows + row] = __float2half(acc[m]);
            }
        }
    }
}

__global__ void fused_qkvg_q4_q8_sdot4_kernel(
    const BlockQ4W64* __restrict__ w_q, const BlockQ4W64* __restrict__ w_k,
    const BlockQ4W64* __restrict__ w_v, const BlockQ4W64* __restrict__ w_g,
    const BlockQ8W64* __restrict__ x_q8,
    __half* __restrict__ y_q, __half* __restrict__ y_k,
    __half* __restrict__ y_v, __half* __restrict__ y_g,
    int rows_q, int rows_kv, int rows_g, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    int gid = blockIdx.x * 4 + wave_id;
    int total_rows = rows_q + 2 * rows_kv + rows_g;
    if (gid >= total_rows) return;

    const BlockQ4W64* w_mat = nullptr;
    __half* y_mat = nullptr;
    int local_row = 0, mat_rows = 0;
    if (gid < rows_q) { w_mat = w_q; y_mat = y_q; local_row = gid; mat_rows = rows_q; }
    else if (gid < rows_q + rows_kv) { w_mat = w_k; y_mat = y_k; local_row = gid - rows_q; mat_rows = rows_kv; }
    else if (gid < rows_q + 2 * rows_kv) { w_mat = w_v; y_mat = y_v; local_row = gid - rows_q - rows_kv; mat_rows = rows_kv; }
    else { w_mat = w_g; y_mat = y_g; local_row = gid - rows_q - 2 * rows_kv; mat_rows = rows_g; }

    int num_blocks = cols >> 6;
    const BlockQ4W64* row_ptr = w_mat + static_cast<size_t>(local_row) * num_blocks;
    int sub_blk = lane_id >> 3, sub_lane = lane_id & 7, byte_off = sub_lane * 4;

    for (int m_base = 0; m_base < batch_size; m_base += 8) {
        int m_cnt = min(8, batch_size - m_base);
        float acc[8] = {0.0f};

        for (int b = sub_blk; b < num_blocks; b += 8) {
            const BlockQ4W64* blk = row_ptr + b;
            float dw = __half2float(__ushort_as_half(blk->d_fp16));
            uint32_t packed = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);

            int32_t w_lo = static_cast<int32_t>(((packed & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t w_hi = static_cast<int32_t>((((packed >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < m_cnt) {
                    const BlockQ8W64* xblk = x_q8 + static_cast<size_t>(m_base + m) * num_blocks + b;
                    float dx = __half2float(__ushort_as_half(xblk->d_fp16));
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo, xblk->qs[sub_lane], 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi, xblk->qs[sub_lane + 8], isum, false);
                    acc[m] += (dw * dx) * static_cast<float>(isum);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < m_cnt) {
                for (int o = 32; o > 0; o >>= 1) acc[m] += __shfl_down(acc[m], o, 64);
                if (lane_id == 0) y_mat[static_cast<size_t>(m_base + m) * mat_rows + local_row] = __float2half(acc[m]);
            }
        }
    }
}

__global__ void fused_gate_up_swiglu_q4_q8_sdot4_kernel(
    const BlockQ4W64* __restrict__ w_gate, const BlockQ4W64* __restrict__ w_up,
    const BlockQ8W64* __restrict__ x_q8, __half* __restrict__ y_act,
    int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    int row = blockIdx.x * 4 + wave_id;
    if (row >= rows) return;

    int num_blocks = cols >> 6;
    const BlockQ4W64* g_ptr = w_gate + static_cast<size_t>(row) * num_blocks;
    const BlockQ4W64* u_ptr = w_up   + static_cast<size_t>(row) * num_blocks;
    int sub_blk = lane_id >> 3, sub_lane = lane_id & 7, byte_off = sub_lane * 4;

    for (int m_base = 0; m_base < batch_size; m_base += 8) {
        int m_cnt = min(8, batch_size - m_base);
        float g[8] = {0.0f}, u[8] = {0.0f};

        for (int b = sub_blk; b < num_blocks; b += 8) {
            const BlockQ4W64* blkg = g_ptr + b;
            float dg = __half2float(__ushort_as_half(blkg->d_fp16));
            
            uint32_t pg = *reinterpret_cast<const uint32_t*>(blkg->qs + byte_off);
            int32_t wg_lo = static_cast<int32_t>(((pg & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t wg_hi = static_cast<int32_t>((((pg >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            const BlockQ4W64* blku = u_ptr + b;
            float du = __half2float(__ushort_as_half(blku->d_fp16));
            
            uint32_t pu = *reinterpret_cast<const uint32_t*>(blku->qs + byte_off);
            int32_t wu_lo = static_cast<int32_t>(((pu & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t wu_hi = static_cast<int32_t>((((pu >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < m_cnt) {
                    const BlockQ8W64* xblk = x_q8 + static_cast<size_t>(m_base + m) * num_blocks + b;
                    float dx = __half2float(__ushort_as_half(xblk->d_fp16));
                    int32_t xlo = xblk->qs[sub_lane], xhi = xblk->qs[sub_lane + 8];
                    int32_t ig = __builtin_amdgcn_sdot4(wg_lo, xlo, 0, false);
                    ig = __builtin_amdgcn_sdot4(wg_hi, xhi, ig, false);
                    int32_t iu = __builtin_amdgcn_sdot4(wu_lo, xlo, 0, false);
                    iu = __builtin_amdgcn_sdot4(wu_hi, xhi, iu, false);
                    g[m] += (dg * dx) * static_cast<float>(ig);
                    u[m] += (du * dx) * static_cast<float>(iu);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < m_cnt) {
                for (int o = 32; o > 0; o >>= 1) { g[m] += __shfl_down(g[m], o, 64); u[m] += __shfl_down(u[m], o, 64); }
                if (lane_id == 0) y_act[static_cast<size_t>(m_base + m) * rows + row] = __float2half((g[m] / (1.0f + expf(-g[m]))) * u[m]);
            }
        }
    }
}


__device__ __forceinline__ void load_q4_4blk_lds(const BlockQ4W64* W, uint32_t s_qs[32][32], float s_d[32][4], int row_base, int rows, int num_blocks, int b_base, int b_cnt, int tid) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int i = p * 256 + tid, wr = i >> 5, rem = i & 31, bk = rem >> 3, wk = rem & 7;
        if (bk < b_cnt && row_base + wr < rows) {
            const BlockQ4W64* blk = W + static_cast<size_t>(row_base + wr) * num_blocks + b_base + bk;
            if (wk == 0) s_d[wr][bk] = __half2float(__ushort_as_half(blk->d_fp16));
            s_qs[wr][rem] = *reinterpret_cast<const uint32_t*>(blk->qs + wk * 4);
        } else {
            if (wk == 0) s_d[wr][bk] = 0.0f;
            s_qs[wr][rem] = 0x88888888u;
        }
    }
}

__device__ __forceinline__ void load_q8_4blk_lds(const BlockQ8W64* X, int32_t s_qs[8][64], float s_d[8][4], int batch_size, int num_blocks, int b_base, int b_cnt, int tid) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = p * 256 + tid, xm = i >> 6, rem = i & 63, bk = rem >> 4, xk = rem & 15;
        if (bk < b_cnt && xm < batch_size) {
            const BlockQ8W64* xb = X + static_cast<size_t>(xm) * num_blocks + b_base + bk;
            if (xk == 0) s_d[xm][bk] = __half2float(__ushort_as_half(xb->d_fp16));
            s_qs[xm][rem] = xb->qs[xk];
        } else {
            if (xk == 0) s_d[xm][bk] = 0.0f;
            s_qs[xm][rem] = 0;
        }
    }
}

__device__ __forceinline__ float dot_4blk_lds(const uint32_t s_w[32][32], const float sw_d[32][4], const int32_t s_x[8][64], const float sx_d[8][4], int wr, int ml) {
    float acc = 0.0f;
    #pragma unroll
    for (int bk = 0; bk < 4; ++bk) {
        int32_t isum = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t pk = s_w[wr][bk * 8 + k];
            int32_t wlo = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t whi = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            isum = __builtin_amdgcn_sdot4(wlo, s_x[ml][bk * 16 + k], isum, false);
            isum = __builtin_amdgcn_sdot4(whi, s_x[ml][bk * 16 + k + 8], isum, false);
        }
        acc += (sw_d[wr][bk] * sx_d[ml][bk]) * static_cast<float>(isum);
    }
    return acc;
}

__global__ void gemm_q4_q8_tiled32x8_kernel(const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X, __half* __restrict__ Y, int rows, int cols, int batch_size) {
    __shared__ uint32_t s_w[32][32]; __shared__ float sw_d[32][4]; __shared__ int32_t s_x[8][64]; __shared__ float sx_d[8][4];
    int tid = threadIdx.x, lane = tid & 63, wr = (tid >> 6) * 8 + (lane >> 3), ml = lane & 7, rb = blockIdx.x * 32, nb = cols >> 6;
    float sum = 0.0f;
    for (int bb = 0; bb < nb; bb += 4) {
        int bc = min(4, nb - bb);
        load_q4_4blk_lds(W, s_w, sw_d, rb, rows, nb, bb, bc, tid);
        load_q8_4blk_lds(X, s_x, sx_d, batch_size, nb, bb, bc, tid);
        __syncthreads();
        sum += dot_4blk_lds(s_w, sw_d, s_x, sx_d, wr, ml);
        __syncthreads();
    }
    if (rb + wr < rows && ml < batch_size) Y[static_cast<size_t>(ml) * rows + rb + wr] = __float2half(sum);
}

__global__ void fused_gate_up_swiglu_tiled32x8_kernel(const BlockQ4W64* __restrict__ wg, const BlockQ4W64* __restrict__ wu, const BlockQ8W64* __restrict__ X, __half* __restrict__ Y, int rows, int cols, int batch_size) {
    __shared__ uint32_t sg[32][32], su[32][32]; __shared__ float sgd[32][4], sud[32][4]; __shared__ int32_t sx[8][64]; __shared__ float sxd[8][4];
    int tid = threadIdx.x, lane = tid & 63, wr = (tid >> 6) * 8 + (lane >> 3), ml = lane & 7, rb = blockIdx.x * 32, nb = cols >> 6;
    float sumg = 0.0f, sumu = 0.0f;
    for (int bb = 0; bb < nb; bb += 4) {
        int bc = min(4, nb - bb);
        load_q4_4blk_lds(wg, sg, sgd, rb, rows, nb, bb, bc, tid);
        load_q4_4blk_lds(wu, su, sud, rb, rows, nb, bb, bc, tid);
        load_q8_4blk_lds(X, sx, sxd, batch_size, nb, bb, bc, tid);
        __syncthreads();
        sumg += dot_4blk_lds(sg, sgd, sx, sxd, wr, ml);
        sumu += dot_4blk_lds(su, sud, sx, sxd, wr, ml);
        __syncthreads();
    }
    if (rb + wr < rows && ml < batch_size) Y[static_cast<size_t>(ml) * rows + rb + wr] = __float2half((sumg / (1.0f + expf(-sumg))) * sumu);
}

__global__ void fused_qkvg_tiled32x8_kernel(const BlockQ4W64* __restrict__ wq, const BlockQ4W64* __restrict__ wk, const BlockQ4W64* __restrict__ wv, const BlockQ4W64* __restrict__ wg, const BlockQ8W64* __restrict__ X, __half* __restrict__ yq, __half* __restrict__ yk, __half* __restrict__ yv, __half* __restrict__ yg, int rq, int rkv, int rg, int cols, int batch_size) {
    __shared__ uint32_t sw[32][32]; __shared__ float swd[32][4]; __shared__ int32_t sx[8][64]; __shared__ float sxd[8][4];
    int tid = threadIdx.x, lane = tid & 63, wr = (tid >> 6) * 8 + (lane >> 3), ml = lane & 7, rb = blockIdx.x * 32, nb = cols >> 6, tot = rq + 2 * rkv + rg;
    float sum = 0.0f;
    for (int bb = 0; bb < nb; bb += 4) {
        int bc = min(4, nb - bb);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = p * 256 + tid, r = i >> 5, rem = i & 31, bk = rem >> 3, w = rem & 7, gid = rb + r;
            if (bk < bc && gid < tot) {
                const BlockQ4W64* wm = (gid < rq) ? wq : ((gid < rq + rkv) ? wk : ((gid < rq + 2 * rkv) ? wv : wg));
                int lr = (gid < rq) ? gid : ((gid < rq + rkv) ? gid - rq : ((gid < rq + 2 * rkv) ? gid - rq - rkv : gid - rq - 2 * rkv));
                const BlockQ4W64* blk = wm + static_cast<size_t>(lr) * nb + bb + bk;
                if (w == 0) swd[r][bk] = __half2float(__ushort_as_half(blk->d_fp16));
                sw[r][rem] = *reinterpret_cast<const uint32_t*>(blk->qs + w * 4);
            } else { if (w == 0) swd[r][bk] = 0.0f; sw[r][rem] = 0x88888888u; }
        }
        load_q8_4blk_lds(X, sx, sxd, batch_size, nb, bb, bc, tid);
        __syncthreads();
        sum += dot_4blk_lds(sw, swd, sx, sxd, wr, ml);
        __syncthreads();
    }
    int gid = rb + wr;
    if (gid < tot && ml < batch_size) {
        if (gid < rq) yq[static_cast<size_t>(ml) * rq + gid] = __float2half(sum);
        else if (gid < rq + rkv) yk[static_cast<size_t>(ml) * rkv + gid - rq] = __float2half(sum);
        else if (gid < rq + 2 * rkv) yv[static_cast<size_t>(ml) * rkv + gid - rq - rkv] = __float2half(sum);
        else yg[static_cast<size_t>(ml) * rg + gid - rq - 2 * rkv] = __float2half(sum);
    }
}


__global__ void swiglu_mul_f16_kernel(const __half* __restrict__ g, const __half* __restrict__ u, __half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = __half2float(g[i]);
        float uv = __half2float(u[i]);
        out[i] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

// v1.05: GeGLU (ARCH_FFN_GEGLU, Gemma 3/4): gelu_tanh(g) * u вместо SwiGLU.
// gelu_tanh(g) = 0.5*g*(1+tanh(0.7978845608*(g+0.044715*g^3))). VGPR как у swiglu.
__global__ void geglu_mul_f16_kernel(const __half* __restrict__ g, const __half* __restrict__ u, __half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = __half2float(g[i]);
        float uv = __half2float(u[i]);
        float inner = 0.7978845608f * (gv + 0.044715f * gv * gv * gv);
        out[i] = __float2half(0.5f * gv * (1.0f + tanhf(inner)) * uv);
    }
}

// v3.2.0: Scales-in-Page — stride одной физической страницы в объединённом
// буфере [K | scales]: на каждую KV-голову 16 слотов * 128 B (K int8) +
// 16 слотов * sizeof(__half2) (scales) = 2048 + 64 = 2112 байт. K и scales
// одной страницы лежат в смежной 2112-байтной записи (две соседние страницы
// ~ 4 КБ TLB) вместо scales в конце всего пула (десятки МБ от d_k_pool).
// Адрес K:    k_cache + (phys_page * n_kv_heads + kv_h) * 2112 + slot * 128
// Адрес scale: k_cache + (phys_page * n_kv_heads + kv_h) * 2112 + 2048 + slot * 4
// v1.15: stride вычисляется в рантайме как page_head_stride = 16*head_dim + 16*sizeof(__half2)
// (2112 для head_dim=128, 4160 для 256, 8256 для 512) — константа больше не нужна.

// v1.15: шаблон по числу 128-элементных подблоков (NSUB = head_dim/128: 1/2/4).
// Шаблон позволяет компилятору аллоцировать r_save/mk_head ровно под NSUB —
// для NSUB==1 (Muse-Glimmer, head_dim=128) регистровый бюджет идентичен v1.10
// (ScratchSize=0), для 256/512 — ровно NSUB подблоков без лишнего запасения.
template <int NSUB>
__global__ void qk_norm_rope_kv_batch_kernel(
    __half* __restrict__ q, __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
    int n_q_heads, int n_kv_heads, int base_pos, int write_slot_base, int max_slots, float theta, float eps,
    const int* __restrict__ block_table,  // v3.1.0: PagedKV block table (nullptr = legacy ring buffer)
    int page_mask,                         // v3.1.1: (1 << log2(num_logical_pages)) - 1; 0 = legacy
    int head_dim,                          // v1.15: 128/256/512 (Gemma 4)
    int page_head_stride,                  // v1.15: 16*head_dim + 16*sizeof(__half2)
    int rotary_dim,                        // v1.20: Proportional RoPE — вращать только суб-блоки с sub < rotary_dim
    const float* rope_freqs,               // v1.30: Gemma 4 Global-слои — делители частот RoPE (nullptr = выкл)
    bool apply_v_norm                      // v1.30: Gemma 4 — RMSNorm(V) без веса перед квантованием
) {
    int head = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    bool is_q = (head < n_q_heads);
    int h_local = is_q ? head : (head - n_q_heads);
    __half* vec = is_q ? (q + (static_cast<size_t>(b) * n_q_heads + h_local) * head_dim)
                       : (k + (static_cast<size_t>(b) * n_kv_heads + h_local) * head_dim);
    const float* nw = is_q ? q_norm : k_norm;
    const __half* vb = v + (static_cast<size_t>(b) * n_kv_heads + h_local) * head_dim;
    // v1.15: Pass 1 — sum-of-squares over full head_dim (RMSNorm) + V max-abs (quant scale).
    // For NSUB == 1 the loop runs once: ss = v0^2+v1^1... identical to v1.10
    // (0.0f + x == x; fmaxf(0.0f, |vv|) == |vv| since |vv| >= 0).
    float ss = 0.0f, mv_head = 0.0f, ssv = 0.0f;   // v1.30: ssv — сумма квадратов V (V-Norm, Gemma 4)
    #pragma unroll
    for (int si = 0; si < NSUB; ++si) {
        int sub = si * 128;
        float v0 = __half2float(vec[sub + lane * 2]), v1 = __half2float(vec[sub + lane * 2 + 1]);
        ss += v0 * v0 + v1 * v1;
        if (!is_q) {
            float vv0 = __half2float(vb[sub + lane * 2]), vv1 = __half2float(vb[sub + lane * 2 + 1]);
            mv_head = fmaxf(mv_head, fmaxf(fabsf(vv0), fabsf(vv1)));
            if (apply_v_norm) ssv += vv0 * vv0 + vv1 * vv1;   // v1.30: V-Norm
        }
    }
    for (int o = 32; o > 0; o >>= 1) { ss += __shfl_down(ss, o, 64); mv_head = fmaxf(mv_head, __shfl_down(mv_head, o, 64)); ssv += __shfl_down(ssv, o, 64); }
    float rms = rsqrtf(__shfl(ss, 0, 64) / static_cast<float>(head_dim) + eps);
    // v1.30: V-Norm (Gemma 4) — RMSNorm(V) без веса; v_rms == 1.0f иначе (bit-identical Muse/Qwen).
    float v_rms = apply_v_norm ? rsqrtf(__shfl(ssv, 0, 64) / static_cast<float>(head_dim) + eps) : 1.0f;
    float svv = __shfl(mv_head, 0, 64) * v_rms / 127.0f;
    float isv = (svv > 0.0f) ? (1.0f / svv) : 0.0f;
    // v1.15: Pass 2 — normalize + RoPE per sub-block; save post-RoPE K values in registers
    // and track the full-head max-abs (the quant scale must match v1.10's post-RoPE max).
    // r_save holds exactly NSUB sub-blocks x 2 floats. For NSUB == 1 only r_save[0] is used
    // and the values/reduction order are identical to v1.10.
    // v1.20: Proportional RoPE — суб-блоки с sub >= rotary_dim НЕ вращаются
    // (сохраняются нормализованные значения после QK-Norm). Для NSUB == 1 и
    // rotary_dim >= 128 (Muse-Glimmer) условие sub < rotary_dim всегда истинно —
    // путь вычислений побитово идентичен v1.15.
    float r_save[NSUB][2];
    float mk_head = 0.0f;
    int rope_pos = base_pos + b;
    #pragma unroll
    for (int si = 0; si < NSUB; ++si) {
        int sub = si * 128;
        float v0 = __half2float(vec[sub + lane * 2]), v1 = __half2float(vec[sub + lane * 2 + 1]);
        v0 *= rms * nw[sub + lane * 2]; v1 *= rms * nw[sub + lane * 2 + 1];
        float r0, r1;
        if (sub < rotary_dim) {
            // v3.3.0: Hybrid float/double RoPE — frequency denominator is head_dim (128 for Muse).
            float ang;
            if (rope_pos < 32768) {
                // v1.30: Gemma 4 rope_freqs — делитель inv_freq для Global-слоёв (nullptr = стандартный theta).
                float inv_freq = powf(theta, -static_cast<float>(sub + lane * 2) / static_cast<float>(head_dim));
                // v1.40: защита от 0/NaN/Inf в rope_freqs.weight (Gemma 4) — inv_freq/0 = Inf -> cosf(Inf) = NaN.
                if (rope_freqs != nullptr) {
                    float rf = rope_freqs[(sub + lane * 2) >> 1];
                    inv_freq = (isfinite(rf) && rf > 0.0f) ? (inv_freq / rf) : 0.0f;
                }
                ang = static_cast<float>(rope_pos) * inv_freq;
            } else {
                double inv_freq = pow(static_cast<double>(theta), -static_cast<double>(sub + lane * 2) / static_cast<double>(head_dim));
                // v1.40: защита от 0/NaN/Inf в rope_freqs.weight (Gemma 4).
                if (rope_freqs != nullptr) {
                    double rf = static_cast<double>(rope_freqs[(sub + lane * 2) >> 1]);
                    inv_freq = (isfinite(rf) && rf > 0.0) ? (inv_freq / rf) : 0.0;
                }
                double ang_d = remainder(static_cast<double>(rope_pos) * inv_freq, 6.283185307179586);
                ang = static_cast<float>(ang_d);
            }
            float cs = cosf(ang), sn = sinf(ang);
            r0 = v0 * cs - v1 * sn; r1 = v0 * sn + v1 * cs;
        } else {
            // v1.20: p-RoPE — координаты за пределами rotary_dim проходят без вращения.
            r0 = v0; r1 = v1;
        }
        vec[sub + lane * 2] = __float2half(r0); vec[sub + lane * 2 + 1] = __float2half(r1);
        r_save[si][0] = r0; r_save[si][1] = r1;
        if (!is_q) mk_head = fmaxf(mk_head, fmaxf(fabsf(r0), fabsf(r1)));
    }
    if (!is_q) {
        for (int o = 32; o > 0; o >>= 1) mk_head = fmaxf(mk_head, __shfl_down(mk_head, o, 64));
        float skv = __shfl(mk_head, 0, 64) / 127.0f;
        float isk = (skv > 0.0f) ? (1.0f / skv) : 0.0f;
        // v1.15: Pass 3 — quantize post-RoPE K + raw V into the paged/legacy cache.
        // Offsets use head_dim and page_head_stride (v1.10 hardcoded 128 / PAGE_HEAD_STRIDE=2112).
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            int sub = si * 128;
            size_t k_off, sc_off, v_off;
            if (block_table) {
                int pos = base_pos + b;
                int logical_page = page_mask ? ((pos >> 4) & page_mask) : (pos >> 4);
                int phys_page = block_table[logical_page];
                size_t hp = static_cast<size_t>(phys_page) * n_kv_heads + h_local;
                size_t slot = pos & 15;
                k_off = hp * page_head_stride + slot * head_dim + sub;
                sc_off = hp * page_head_stride + 16 * head_dim + slot * sizeof(__half2);
                v_off = hp * 16 * head_dim + slot * head_dim + sub;
            } else {
                int slot = (write_slot_base + b) % max_slots;
                size_t hidx = static_cast<size_t>(slot) * n_kv_heads + h_local;
                k_off = hidx * head_dim + sub;
                sc_off = static_cast<size_t>(max_slots) * n_kv_heads * head_dim + hidx * sizeof(__half2);
                v_off = hidx * head_dim + sub;
            }
            float vv0 = __half2float(vb[sub + lane * 2]), vv1 = __half2float(vb[sub + lane * 2 + 1]);
            char2* kc2 = reinterpret_cast<char2*>(k_cache + k_off);
            char2* vc2 = reinterpret_cast<char2*>(v_cache + v_off);
            kc2[lane] = make_char2(static_cast<int8_t>(rintf(r_save[si][0] * isk)), static_cast<int8_t>(rintf(r_save[si][1] * isk)));
            vc2[lane] = make_char2(static_cast<int8_t>(rintf(vv0 * v_rms * isv)), static_cast<int8_t>(rintf(vv1 * v_rms * isv)));
            if (lane == 0 && si == 0) reinterpret_cast<__half2*>(k_cache + sc_off)[0] = __floats2half2_rn(skv, svv);
        }
    }
}
// v1.15: хост-диспетчер шаблонного qk_norm_rope_kv_batch_kernel по head_dim.
// Для NSUB==1 (head_dim=128, Muse-Glimmer) лонч идентичен v1.10 (ScratchSize=0);
// для 256/512 выбирается инстанциация с ровно NSUB подблоками.
void glimmer_launch_qk_norm_rope_kv_batch(
        dim3 grid, dim3 block, size_t shmem, hipStream_t stream,
        __half* q, __half* k, const __half* v,
        const float* q_norm, const float* k_norm,
        int8_t* k_cache, int8_t* v_cache,
        int n_q_heads, int n_kv_heads, int base_pos, int write_slot_base, int max_slots,
        float theta, float eps, const int* block_table, int page_mask,
        int head_dim, int page_head_stride, int rotary_dim,
        const float* rope_freqs, bool apply_v_norm) {   // v1.30
    switch (head_dim) {
        case 128: hipLaunchKernelGGL((qk_norm_rope_kv_batch_kernel<1>), grid, block, shmem, stream, q, k, v, q_norm, k_norm, k_cache, v_cache, n_q_heads, n_kv_heads, base_pos, write_slot_base, max_slots, theta, eps, block_table, page_mask, head_dim, page_head_stride, rotary_dim, rope_freqs, apply_v_norm); break;
        case 256: hipLaunchKernelGGL((qk_norm_rope_kv_batch_kernel<2>), grid, block, shmem, stream, q, k, v, q_norm, k_norm, k_cache, v_cache, n_q_heads, n_kv_heads, base_pos, write_slot_base, max_slots, theta, eps, block_table, page_mask, head_dim, page_head_stride, rotary_dim, rope_freqs, apply_v_norm); break;
        case 512: hipLaunchKernelGGL((qk_norm_rope_kv_batch_kernel<4>), grid, block, shmem, stream, q, k, v, q_norm, k_norm, k_cache, v_cache, n_q_heads, n_kv_heads, base_pos, write_slot_base, max_slots, theta, eps, block_table, page_mask, head_dim, page_head_stride, rotary_dim, rope_freqs, apply_v_norm); break;
        default: fprintf(stderr, "[glimmer] qk_norm_rope_kv_batch: unsupported head_dim=%d\n", head_dim); break;
    }
}
// ============================================================================
// v1.45: шаблонизирован по NSUB (head_dim/128) для корректной работы с 256/512.
// gridDim.x = n_q_heads (по блоку на Q-голову), blockDim.x = 512 (8 волн по 64).
// Все 64 потока волны активны через char2 (2 int8 на поток, 64*2 = 128 = HEAD_DIM),
// 0 лишнего LDS. Совместим с TP=2 (n_q_heads=16) и PP=2 (NUM_HEADS=32).
// ============================================================================
template<int NSUB>
__global__ void gated_attn_batch_f16_kernel(
    const __half* __restrict__ q, const int8_t* __restrict__ k_cache, const int8_t* __restrict__ v_cache,
    const __half* __restrict__ gate, __half* __restrict__ out, int n_q_heads, int n_kv_heads, int attn_len_base, int max_slots,
    const int* __restrict__ block_table,  // v3.1.0: PagedKV block table (nullptr = legacy ring buffer)
    int page_mask,                         // v3.1.1: (1 << log2(num_logical_pages)) - 1; 0 = legacy
    int head_dim,                          // v1.15: 128/256/512 (Gemma 4)
    int page_head_stride                   // v1.15: 16*head_dim + 16*sizeof(__half2)
) {
    int qh = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int kvh = qh / (n_q_heads / n_kv_heads);
    // v1.15: Q/out indexed by head_dim/2 half2-elements per head (was hardcoded 64 = 128/2).
    size_t q_off2 = (static_cast<size_t>(b) * n_q_heads + qh) * (head_dim >> 1);
    // v1.45: a0/a1 — массивы по NSUB суб-блокам (ранее скаляры, что ломало 256/512).
    float scale = rsqrtf(static_cast<float>(head_dim)), max_s = -1e30f, sum_e = 0.0f;
    float a0[NSUB] = {0.0f}, a1[NSUB] = {0.0f};
    int seq_len = attn_len_base + b + 1;
    const char2* kb = reinterpret_cast<const char2*>(k_cache);
    const char2* vb = reinterpret_cast<const char2*>(v_cache);
    // v3.2.0: указатель scales нужен только legacy-пути (block_table == nullptr);
    // в paged-пути scales читаются вплотную внутри страницы (Scales-in-Page).
    const __half2* sc = block_table ? nullptr
        : reinterpret_cast<const __half2*>(reinterpret_cast<const int8_t*>(k_cache)
              + static_cast<size_t>(max_slots) * n_kv_heads * head_dim);
    // v3.1.3: регистровый кэш phys_page — при шаге t += 8 и размере страницы 16
    // токенов logical_page меняется лишь каждые 2 итерации, т.е. половина чтений
    // block_table[logical_page] из глобальной памяти заменяется регистровым хитом.
    int cached_lp = -1;
    int cached_phys = 0;
    for (int t = wave_id; t < seq_len; t += 8) {
        // v3.2.0: Scales-in-Page — paged-путь читает K и scales из смежной
        // записи на (страница, голова); v1.15: head_dim/page_head_stride вместо 128/2112.
        float dot = 0.0f;
        // v1.45: per-sub V-аккумуляторы (ранее суммировались в один float2, теряя 128..head_dim-1).
        float v0[NSUB], v1[NSUB];
        // v1.15: sub-block loop over head_dim (1 iteration for 128, 2 for 256, 4 for 512).
        // For head_dim == 128 the body is identical to v1.10 (sub=0 offsets, single dot term).
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            int sub = si * 128;
            float2 s2;
            char2 kc, vc;
            if (block_table) {
                int logical_page = page_mask ? ((t >> 4) & page_mask) : (t >> 4);
                if (logical_page != cached_lp) {
                    cached_lp = logical_page;
                    cached_phys = block_table[logical_page];
                }
                size_t hp = static_cast<size_t>(cached_phys) * n_kv_heads + kvh;
                size_t slot = t & 15;
                const int8_t* kp = reinterpret_cast<const int8_t*>(k_cache) + hp * page_head_stride;
                s2 = __half22float2(*reinterpret_cast<const __half2*>(kp + 16 * head_dim + slot * sizeof(__half2)));
                kc = *reinterpret_cast<const char2*>(kp + slot * head_dim + sub + lane * 2);
                vc = vb[(hp * 16 + slot) * (head_dim >> 1) + (sub >> 1) + lane];
            } else {
                size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kvh;
                s2 = __half22float2(sc[hidx]);
                kc = kb[hidx * (head_dim >> 1) + (sub >> 1) + lane];
                vc = vb[hidx * (head_dim >> 1) + (sub >> 1) + lane];
            }
            // Q element for this sub-block: q_off2 + (sub>>1) + lane (half2 index).
            float2 qf = __half22float2(reinterpret_cast<const __half2*>(q)[q_off2 + (sub >> 1) + lane]);
            dot += (qf.x * kc.x + qf.y * kc.y) * s2.x;
            v0[si] = vc.x * s2.y;
            v1[si] = vc.y * s2.y;
        }
        dot *= scale;
        for (int o = 32; o > 0; o >>= 1) dot += __shfl_down(dot, o, 64);
        float s = __shfl(dot, 0, 64), nm = fmaxf(max_s, s), ed = exp2f((max_s - nm) * 1.44269504f), p = exp2f((s - nm) * 1.44269504f);
        sum_e = sum_e * ed + p;
        // v1.45: online-softmax update для каждого суб-блока.
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            a0[si] = a0[si] * ed + p * v0[si];
            a1[si] = a1[si] * ed + p * v1[si];
        }
        max_s = nm;
    }
    // v1.45: s_out — [8][NSUB*64] для всех суб-блоков (ранее [8][64], терялись 128..head_dim-1).
    __shared__ float s_max[8], s_sum[8]; __shared__ float2 s_out[8][NSUB * 64];
    if (lane == 0) { s_max[wave_id] = max_s; s_sum[wave_id] = sum_e; }
    // v1.45: запись всех NSUB суб-блоков в LDS.
    #pragma unroll
    for (int si = 0; si < NSUB; ++si) s_out[wave_id][si * 64 + lane] = make_float2(a0[si], a1[si]);
    __syncthreads();
    if (wave_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_max[w]);
        // v1.45: финальная редукция для каждого суб-блока.
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            float ts = 0.0f, f0 = 0.0f, f1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (s_sum[w] > 0.0f) { float c = exp2f((s_max[w] - m_all) * 1.44269504f); ts += s_sum[w] * c; f0 += s_out[w][si * 64 + lane].x * c; f1 += s_out[w][si * 64 + lane].y * c; }
            float inv = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
            // v1.10: gate == nullptr (Qwen 3 / Qwen 2.5 — без attn gate) -> пропуск sigmoid(gate).
            // v1.15: out indexed by head_dim/2 (half2) per head.
            // v1.45: gate/out индексы смещены на si*64 (суб-блок).
            if (gate) {
                float2 gf = __half22float2(reinterpret_cast<const __half2*>(gate)[q_off2 + si * 64 + lane]);
                reinterpret_cast<__half2*>(out)[q_off2 + si * 64 + lane] = __floats2half2_rn((f0 * inv) / (1.0f + expf(-gf.x)), (f1 * inv) / (1.0f + expf(-gf.y)));
            } else {
                reinterpret_cast<__half2*>(out)[q_off2 + si * 64 + lane] = __floats2half2_rn(f0 * inv, f1 * inv);
            }
        }
    }
}

// v1.45: хост-диспетчер шаблонного gated_attn_batch_f16_kernel по head_dim.
void glimmer_launch_gated_attn_batch_f16(
        dim3 grid, dim3 block, size_t shmem, hipStream_t stream,
        const __half* q, const int8_t* k_cache, const int8_t* v_cache,
        const __half* gate, __half* out, int n_q_heads, int n_kv_heads, int attn_len_base, int max_slots,
        const int* block_table, int page_mask, int head_dim, int page_head_stride) {
    switch (head_dim) {
        case 128: hipLaunchKernelGGL((gated_attn_batch_f16_kernel<1>), grid, block, shmem, stream, q, k_cache, v_cache, gate, out, n_q_heads, n_kv_heads, attn_len_base, max_slots, block_table, page_mask, head_dim, page_head_stride); break;
        case 256: hipLaunchKernelGGL((gated_attn_batch_f16_kernel<2>), grid, block, shmem, stream, q, k_cache, v_cache, gate, out, n_q_heads, n_kv_heads, attn_len_base, max_slots, block_table, page_mask, head_dim, page_head_stride); break;
        case 512: hipLaunchKernelGGL((gated_attn_batch_f16_kernel<4>), grid, block, shmem, stream, q, k_cache, v_cache, gate, out, n_q_heads, n_kv_heads, attn_len_base, max_slots, block_table, page_mask, head_dim, page_head_stride); break;
        default: fprintf(stderr, "[glimmer] gated_attn_batch_f16: unsupported head_dim=%d\n", head_dim); break;
    }
}

// ============================================================================
// Этап 1: Split-K sdot4 Gated Attention (Stage 1)
// Grid:  dim3(n_kv_heads * (gqa / 4), batch_size, num_splits) -> dim3(4, batch, num_splits)
// Block: dim3(512) -> 8 волн wave64; в каждой волне active lanes = 0..31 (32 * 4 = 128 = HEAD_DIM)
// ============================================================================
__global__ void gated_attn_splitk_sdot4_stage1_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ partial_max,   // [batch, n_q_heads, num_splits]
    float* __restrict__ partial_sum,   // [batch, n_q_heads, num_splits]
    float* __restrict__ partial_acc,   // [batch, n_q_heads, num_splits, 128]
    int n_q_heads,
    int n_kv_heads,
    int attn_len_base,
    int max_slots,
    int num_splits
) {
    int gqa = n_q_heads / n_kv_heads;          // 16
    int subgroups_per_kv = gqa / 4;            // 4
    int kv_h = blockIdx.x / subgroups_per_kv;  // 0
    int sub_g = blockIdx.x % subgroups_per_kv; // 0..3
    int q_h_base = kv_h * gqa + sub_g * 4;     // 0, 4, 8, 12

    int b = blockIdx.y;
    int split_id = blockIdx.z;
    int tid = threadIdx.x;
    int wave_id = tid >> 6; // 0..7
    int lane = tid & 63;    // 0..63

    int seq_len = attn_len_base + b + 1;
    int chunk_size = (seq_len + num_splits - 1) / num_splits;
    int t_start = split_id * chunk_size;
    int t_end = min(seq_len, t_start + chunk_size);

    if (t_start >= t_end) {
        if (wave_id < 4 && lane < 32) {
            int q_h = q_h_base + wave_id;
            size_t meta_off = (static_cast<size_t>(b) * n_q_heads + q_h) * num_splits + split_id;
            if (lane == 0) {
                partial_max[meta_off] = -1e30f;
                partial_sum[meta_off] = 0.0f;
            }
            size_t acc_off = meta_off * 128 + lane * 4;
            partial_acc[acc_off + 0] = 0.0f;
            partial_acc[acc_off + 1] = 0.0f;
            partial_acc[acc_off + 2] = 0.0f;
            partial_acc[acc_off + 3] = 0.0f;
        }
        return;
    }

    int32_t q_pack[4] = {0, 0, 0, 0};
    float q_scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float max_s[4], sum_s[4], acc[4][4];

    // v1.9.5: Full-Wave64 — 2 слота на волну (потоки 0-31: слот t, потоки 32-63: слот t+1)
    int half_lane = lane & 31;   // 0..31 — позиция int32 внутри 128-элементной головы
    int slot_sub = lane >> 5;    // 0 для потоков 0..31, 1 для потоков 32..63

    if (half_lane < 32) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int q_h = q_h_base + g;
            size_t q_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + half_lane * 4;
            float qv[4];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = __half2float(q[q_off + i]);
                amax = fmaxf(amax, fabsf(qv[i]));
            }
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            }
            q_scale[g] = amax / 127.0f;
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

            uint32_t packed = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int qi = max(-127, min(127, __float2int_rn(qv[i] * inv_s)));
                uint8_t uq = static_cast<uint8_t>(static_cast<int8_t>(qi));
                packed |= static_cast<uint32_t>(uq) << (i * 8);
            }
            q_pack[g] = static_cast<int32_t>(packed);

            max_s[g] = -1e30f;
            sum_s[g] = 0.0f;
            acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
        }
    }

    float inv_sqrt_d = rsqrtf(128.0f);
    size_t th = static_cast<size_t>(max_slots) * n_kv_heads;
    const int32_t* kb = reinterpret_cast<const int32_t*>(k_cache);
    const int32_t* vb = reinterpret_cast<const int32_t*>(v_cache);
    const __half2* sc = reinterpret_cast<const __half2*>(
        reinterpret_cast<const int8_t*>(k_cache) + th * 128
    );

    // v1.9.5: Full-Wave64 2-slot-per-wave — 100% ALU загружена при чтении длинного KV-кэша
    for (int t_base = t_start + wave_id * 2; t_base < t_end; t_base += 16) {
        // Поток 0..31: слот t_base, поток 32..63: слот t_base + 1
        int t = t_base + slot_sub;
        bool active = (t < t_end);

        size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kv_h;
        float2 s2 = __half22float2(sc[hidx]);
        float k_scale = s2.x * inv_sqrt_d;
        float v_scale = s2.y;

        int32_t k_pack = 0;
        if (active) {
            k_pack = kb[hidx * 32 + half_lane];
        }

        float w[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            // v1.9.5-fix: неактивные потоки (!active) задают idot = 0 — определённое значение для shuffle
            int32_t idot = 0;
            if (active) {
                idot = __builtin_amdgcn_sdot4(q_pack[g], k_pack, 0, false);
            }
            // v1.9.5-fix: редукция выполняется БЕЗУСЛОВНО всеми 64 потоками волны —
            // нет дивергенции EXEC-маски внутри wave64 на граничном слоте (t_base+1 == t_end)
            for (int o = 16; o > 0; o >>= 1) {
                idot += __shfl_xor(idot, o, 32);
            }
            if (active) {
                float score = static_cast<float>(idot) * (q_scale[g] * k_scale);

                float new_max = fmaxf(max_s[g], score);
                float rescale = exp2f((max_s[g] - new_max) * 1.44269504f);
                w[g] = exp2f((score - new_max) * 1.44269504f);

                sum_s[g] = sum_s[g] * rescale + w[g];
                max_s[g] = new_max;
                acc[g][0] *= rescale;
                acc[g][1] *= rescale;
                acc[g][2] *= rescale;
                acc[g][3] *= rescale;
            } else {
                // v1.9.5-fix: неактивный поток не обновляет max_s/sum_s/acc, но задаёт w = 0
                w[g] = 0.0f;
            }
        }

        if (active) {
            int32_t v_pack = vb[hidx * 32 + half_lane];
            int8_t v0 = static_cast<int8_t>(v_pack & 0xFF);
            int8_t v1 = static_cast<int8_t>((v_pack >> 8) & 0xFF);
            int8_t v2 = static_cast<int8_t>((v_pack >> 16) & 0xFF);
            int8_t v3 = static_cast<int8_t>((v_pack >> 24) & 0xFF);

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float wv = w[g] * v_scale;
                acc[g][0] += wv * v0;
                acc[g][1] += wv * v1;
                acc[g][2] += wv * v2;
                acc[g][3] += wv * v3;
            }
        }
    }

    // v1.9.5: объединение двух половин волны (slot_sub=0 и slot_sub=1) через __shfl_xor
    // Каждая волна теперь имеет 2 независимых потока слотов; редукция по wave64 через LDS
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        // Merge max_s[g] across the two halves (lanes 0-31 and 32-63)
        float other_max = __shfl_xor(max_s[g], 32, 64);
        float m = fmaxf(max_s[g], other_max);
        
        // v2.0.0: защита от -1e30f - (-1e30f) при неактивных слотах в обеих половинах волны
        if (m > -1e29f) {
            float rescale_self = exp2f((max_s[g] - m) * 1.44269504f);
            float rescale_other = exp2f((other_max - m) * 1.44269504f);
            
            // Merge sum_s[g]
            float other_sum = __shfl_xor(sum_s[g], 32, 64);
            sum_s[g] = sum_s[g] * rescale_self + other_sum * rescale_other;
            max_s[g] = m;
            
            // Merge acc[g][*]
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float other_acc = __shfl_xor(acc[g][i], 32, 64);
                acc[g][i] = acc[g][i] * rescale_self + other_acc * rescale_other;
            }
        }
        // Если m <= -1e29f (оба слота неактивны), пропускаем merge — max_s/sum_s/acc остаются -1e30f/0/0
    }

    __shared__ float s_max[4][8], s_sum[4][8];
    __shared__ float s_acc[4][8][128];

    // Записываем в LDS: lane 0-31 пишут свои 4 элемента головы (после merge lane 32-63 имеют те же значения)
    if (lane < 32) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            s_acc[g][wave_id][lane * 4 + 0] = acc[g][0];
            s_acc[g][wave_id][lane * 4 + 1] = acc[g][1];
            s_acc[g][wave_id][lane * 4 + 2] = acc[g][2];
            s_acc[g][wave_id][lane * 4 + 3] = acc[g][3];
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            s_max[g][wave_id] = max_s[g];
            s_sum[g][wave_id] = sum_s[g];
        }
    }
    __syncthreads();

    if (wave_id < 4 && lane < 32) {
        int g = wave_id;
        int q_h = q_h_base + g;

        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m_all = fmaxf(m_all, s_max[g][w]);
        }

        float ts = 0.0f;
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_sum[g][w] > 0.0f) {
                // v1.9.5-fix: exp2f вместо expf — полное единообразие с stage2
                float c = exp2f((s_max[g][w] - m_all) * 1.44269504f);
                ts += s_sum[g][w] * c;
                f[0] += s_acc[g][w][lane * 4 + 0] * c;
                f[1] += s_acc[g][w][lane * 4 + 1] * c;
                f[2] += s_acc[g][w][lane * 4 + 2] * c;
                f[3] += s_acc[g][w][lane * 4 + 3] * c;
            }
        }

        size_t meta_off = (static_cast<size_t>(b) * n_q_heads + q_h) * num_splits + split_id;
        if (lane == 0) {
            partial_max[meta_off] = m_all;
            partial_sum[meta_off] = ts;
        }
        size_t acc_off = meta_off * 128 + lane * 4;
        partial_acc[acc_off + 0] = f[0];
        partial_acc[acc_off + 1] = f[1];
        partial_acc[acc_off + 2] = f[2];
        partial_acc[acc_off + 3] = f[3];
    }
}

// ============================================================================
// v3.0.0 (Задача A): Full-Wave64 FP32 Q × uint2 Q8_0 K/V Split-K Attention
// Архитектура из ik_llama.cpp (fattn-vec.cuh): Q не квантуется в int8 — хранится
// в FP32 регистрах. Каждая волна wave64 делится на 4 подгруппы по 16 потоков
// (sub_lane = lane & 15, slot_sub = lane >> 4 -> 0..3): 16 потоков × 8 байт
// (uint2 = 8 элементов int8) = 128 элементов HEAD_DIM. Одна волна читает и
// обрабатывает сразу 4 слота KV-кэша (t_base + 0..3) за одну итерацию
// 64-битными транзакциями global_load_dwordx2 (uint2). 8 волн в блоке
// (blockDim.x = 512) обрабатывают 32 слота KV-кэша за один шаг цикла (t_base += 32).
// Сетка: dim3(n_q_heads, batch_size, num_splits); блок: dim3(512).
// ============================================================================
// v1.15: шаблон по числу 128-элементных подблоков (NSUB = head_dim/128: 1/2/4).
// q_reg/acc аллоцируются ровно под NSUB — для NSUB==1 (Muse, head_dim=128)
// регистровый бюджет идентичен v1.10 (ScratchSize=0).
template <int NSUB>
__global__ void gated_attn_splitk_uint2_stage1_kernel(
    const __half* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    float* __restrict__ partial_max,   // [batch, n_q_heads, num_splits]
    float* __restrict__ partial_sum,   // [batch, n_q_heads, num_splits]
    float* __restrict__ partial_acc,   // [batch, n_q_heads, num_splits, head_dim]
    int n_q_heads,
    int n_kv_heads,
    int attn_len_base,
    int max_slots,
    int num_splits,
    const int* __restrict__ block_table,  // v3.1.0: PagedKV block table (nullptr = legacy ring buffer)
    int page_mask,                         // v3.1.1: (1 << log2(num_logical_pages)) - 1; 0 = legacy
    int head_dim,                          // v1.15: 128/256/512 (Gemma 4)
    int page_head_stride                   // v1.15: 16*head_dim + 16*sizeof(__half2)
) {
    int gqa = n_q_heads / n_kv_heads;
    int q_h = blockIdx.x;              // 0..n_q_heads-1 (один q-head на блок)
    int kv_h = q_h / gqa;              // GQA-маппинг
    int b = blockIdx.y;
    int split_id = blockIdx.z;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;            // 0..7
    int lane = tid & 63;               // 0..63
    int sub_lane = lane & 15;          // 0..15 — позиция внутри 128-элементного подблока
    int slot_sub = lane >> 4;          // 0..3 — слот KV внутри волны

    int seq_len = attn_len_base + b + 1;
    int chunk_size = (seq_len + num_splits - 1) / num_splits;
    int t_start = split_id * chunk_size;
    int t_end = min(seq_len, t_start + chunk_size);

    // v1.15: число 128-элементных подблоков на голову = NSUB (compile-time).
    const int n_sub = NSUB;

    // Пустой сплит: записать нейтральные partial и выйти (до __syncthreads — безопасно)
    if (t_start >= t_end) {
        if (wave_id == 0) {
            size_t meta_off = (static_cast<size_t>(b) * n_q_heads + q_h) * num_splits + split_id;
            if (lane == 0) {
                partial_max[meta_off] = -1e30f;
                partial_sum[meta_off] = 0.0f;
            }
            size_t acc_off = meta_off * head_dim + sub_lane * 8;
            #pragma unroll
            for (int sb = 0; sb < n_sub; ++sb) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) partial_acc[acc_off + sb * 128 + i] = 0.0f;
            }
        }
        return;
    }

    // v1.15: Q в FP32 — NSUB подблоков по 8 элементов на поток (q_reg[sub][8]).
    // Для NSUB == 1 (head_dim == 128): q_reg[0][8] == старый q_reg[8] (bit-identical).
    float q_reg[NSUB][8];
    {
        size_t q_base = (static_cast<size_t>(b) * n_q_heads + q_h) * head_dim + sub_lane * 8;
        #pragma unroll
        for (int sb = 0; sb < NSUB; ++sb) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_reg[sb][i] = __half2float(q[q_base + sb * 128 + i]);
            }
        }
    }

    float max_s = -1e30f, sum_s = 0.0f;
    // v1.15: acc[sub][8] — накопитель V для каждого подблока (сумма по сплиту).
    float acc[NSUB][8];
    #pragma unroll
    for (int sb = 0; sb < NSUB; ++sb) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[sb][i] = 0.0f;
    }

    float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const uint2* vb_u2 = reinterpret_cast<const uint2*>(v_cache);
    // v3.2.0: указатель scales нужен только legacy-пути (block_table == nullptr);
    // в paged-пути scales читаются вплотную внутри страницы (Scales-in-Page).
    const __half2* sc = block_table ? nullptr
        : reinterpret_cast<const __half2*>(reinterpret_cast<const int8_t*>(k_cache)
              + static_cast<size_t>(max_slots) * n_kv_heads * head_dim);

    // Цикл по слотам [t_start, t_end) с шагом 32 (8 волн × 4 слота)
    // v3.1.3: регистровый кэш phys_page — 4 последовательных слота t_base+0..3
    // волны в 75% случаев лежат на одной странице t_base >> 4 (хвост переходит
    // на следующую лишь при (t_base & 15) == 13..15): чтения block_table
    // заменяются регистровым хитом при совпадении logical_page.
    int cached_lp = -1;
    int cached_phys = 0;
    for (int t_base = t_start + wave_id * 4; t_base < t_end; t_base += 32) {
        int t = t_base + slot_sub;
        bool active = (t < t_end);

        // v3.2.0: Scales-in-Page — paged-путь читает K и scales из смежной
        // записи на (страница, голова); v1.15: head_dim/page_head_stride вместо 128/2112.
        // 32-битные смещения: paged-буфер < 2^31 байт, экономия VGPR против size_t.
        const uint2* kb_u2;
        uint32_t vidx;
        float2 s2;
        if (block_table) {
            int logical_page = page_mask ? ((t >> 4) & page_mask) : (t >> 4);
            if (logical_page != cached_lp) {
                cached_lp = logical_page;
                cached_phys = block_table[logical_page];
            }
            uint32_t hp = static_cast<uint32_t>(cached_phys) * static_cast<uint32_t>(n_kv_heads) + kv_h;
            uint32_t slot = static_cast<uint32_t>(t & 15);
            const int8_t* kp = reinterpret_cast<const int8_t*>(k_cache)
                + static_cast<size_t>(hp) * page_head_stride;
            s2 = __half22float2(*reinterpret_cast<const __half2*>(kp + 16 * head_dim + slot * sizeof(__half2)));
            kb_u2 = reinterpret_cast<const uint2*>(kp + slot * head_dim);
            vidx = (hp * 16 + slot) * static_cast<uint32_t>(n_sub) * 16;
        } else {
            size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kv_h;
            s2 = __half22float2(sc[hidx]);
            kb_u2 = reinterpret_cast<const uint2*>(k_cache) + hidx * static_cast<size_t>(n_sub) * 16;
            vidx = static_cast<uint32_t>(hidx * n_sub * 16);
        }
        float k_scale = s2.x * inv_sqrt_d;
        float v_scale = s2.y;

        // v1.15: dot-product и V-накопление по всем подблокам head_dim.
        // Для head_dim == 128: n_sub == 1, тело цикла идентично v1.10 (один
        // uint2 на подгруппу, один dot, одно накопление acc[0]).
        float dot = 0.0f;
        #pragma unroll 1
        for (int sb = 0; sb < n_sub; ++sb) {
            // Чтение 8 байт (uint2 = 8 элементов int8) за одну 64-битную транзакцию
            uint2 k_u2;
            if (active) {
                k_u2 = kb_u2[sb * 16 + sub_lane];
            } else {
                k_u2 = make_uint2(0, 0);  // определённое значение для shuffle
            }

            // Распаковка 8 байт int8 в float и накопление dot (без ветвлений внутри dot)
            float sub_dot = 0.0f;
            {
                const int8_t* k_bytes = reinterpret_cast<const int8_t*>(&k_u2);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sub_dot += q_reg[sb][i] * static_cast<float>(k_bytes[i]);
                }
            }
            dot += sub_dot;
        }

        // Безусловная редукция dot по 16 потокам подгруппы (width=16 через __shfl_xor)
        for (int o = 8; o > 0; o >>= 1) {
            dot += __shfl_xor(dot, o, 16);
        }

        float score = dot * k_scale;

        // Онлайн-softmax: обновление max_s, sum_s при active
        if (active) {
            float new_max = fmaxf(max_s, score);
            float rescale = exp2f((max_s - new_max) * 1.44269504f);
            float w = exp2f((score - new_max) * 1.44269504f);

            sum_s = sum_s * rescale + w;
            max_s = new_max;

            #pragma unroll
            for (int sb = 0; sb < n_sub; ++sb) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[sb][i] *= rescale;
            }

            // Чтение V и накопление acc по подблокам
            #pragma unroll 1
            for (int sb = 0; sb < n_sub; ++sb) {
                uint2 v_u2 = vb_u2[vidx + sb * 16 + sub_lane];
                const int8_t* v_bytes = reinterpret_cast<const int8_t*>(&v_u2);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[sb][i] += w * v_scale * static_cast<float>(v_bytes[i]);
                }
            }
        }
    }

    // Объединение 4 слотов внутри волны (slot_sub = 0..3):
    // 2 шага __shfl_xor(..., 16, 64) и __shfl_xor(..., 32, 64) с защитой от -1e30f - (-1e30f)
    #pragma unroll
    for (int shift = 16; shift <= 32; shift <<= 1) {
        float other_max = __shfl_xor(max_s, shift, 64);
        float m = fmaxf(max_s, other_max);

        if (m > -1e29f) {
            float rescale_self = exp2f((max_s - m) * 1.44269504f);
            float rescale_other = exp2f((other_max - m) * 1.44269504f);

            float other_sum = __shfl_xor(sum_s, shift, 64);
            sum_s = sum_s * rescale_self + other_sum * rescale_other;
            max_s = m;

            #pragma unroll
            for (int sb = 0; sb < n_sub; ++sb) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float other_acc = __shfl_xor(acc[sb][i], shift, 64);
                    acc[sb][i] = acc[sb][i] * rescale_self + other_acc * rescale_other;
                }
            }
        }
        // Если m <= -1e29f (оба слота неактивны), пропускаем merge
    }

    // Cross-wave редукция 8 волн в LDS (всего 4.1 КБ LDS для head_dim=128)
    __shared__ float s_max[8], s_sum[8];
    __shared__ float s_acc[8][512];  // v1.15: [8 волн][head_dim] (512 = max head_dim)

    // Записываем в LDS: wave_id == 0, sub_lane = 0..15 (по 8 элементов на подблок)
    if (wave_id == 0) {
        #pragma unroll 1
        for (int sb = 0; sb < n_sub; ++sb) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_acc[0][sb * 128 + sub_lane * 8 + i] = acc[sb][i];
            }
        }
        if (lane == 0) {
            s_max[0] = max_s;
            s_sum[0] = sum_s;
        }
    } else {
        // Остальные волны пишут свои состояния
        if (sub_lane == 0) {
            s_max[wave_id] = max_s;
            s_sum[wave_id] = sum_s;
        }
        #pragma unroll 1
        for (int sb = 0; sb < n_sub; ++sb) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_acc[wave_id][sb * 128 + sub_lane * 8 + i] = acc[sb][i];
            }
        }
    }
    __syncthreads();

    // Запись волной wave_id == 0 в partial_max, partial_sum, partial_acc
    if (wave_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m_all = fmaxf(m_all, s_max[w]);
        }

        float ts = 0.0f;
        float f[4][8];
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[sb][i] = 0.0f;
        }
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.0f) {
                float c = exp2f((s_max[w] - m_all) * 1.44269504f);
                ts += s_sum[w] * c;
                #pragma unroll 1
                for (int sb = 0; sb < n_sub; ++sb) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        f[sb][i] += s_acc[w][sb * 128 + sub_lane * 8 + i] * c;
                    }
                }
            }
        }

        size_t meta_off = (static_cast<size_t>(b) * n_q_heads + q_h) * num_splits + split_id;
        if (lane == 0) {
            partial_max[meta_off] = m_all;
            partial_sum[meta_off] = ts;
        }
        size_t acc_off = meta_off * head_dim + sub_lane * 8;
        #pragma unroll 1
        for (int sb = 0; sb < n_sub; ++sb) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                partial_acc[acc_off + sb * 128 + i] = f[sb][i];
            }
        }
    }
}

// v1.15: хост-диспетчер шаблонного gated_attn_splitk_uint2_stage1_kernel по head_dim.
// NSUB==1 (head_dim=128, Muse) лонч идентичен v1.10 (ScratchSize=0).
void glimmer_launch_gated_attn_splitk_uint2_stage1(
        dim3 grid, dim3 block, size_t shmem, hipStream_t stream,
        const __half* q, const int8_t* k_cache, const int8_t* v_cache,
        float* partial_max, float* partial_sum, float* partial_acc,
        int n_q_heads, int n_kv_heads, int attn_len_base, int max_slots, int num_splits,
        const int* block_table, int page_mask, int head_dim, int page_head_stride) {
    switch (head_dim) {
        case 128: hipLaunchKernelGGL((gated_attn_splitk_uint2_stage1_kernel<1>), grid, block, shmem, stream, q, k_cache, v_cache, partial_max, partial_sum, partial_acc, n_q_heads, n_kv_heads, attn_len_base, max_slots, num_splits, block_table, page_mask, head_dim, page_head_stride); break;
        case 256: hipLaunchKernelGGL((gated_attn_splitk_uint2_stage1_kernel<2>), grid, block, shmem, stream, q, k_cache, v_cache, partial_max, partial_sum, partial_acc, n_q_heads, n_kv_heads, attn_len_base, max_slots, num_splits, block_table, page_mask, head_dim, page_head_stride); break;
        case 512: hipLaunchKernelGGL((gated_attn_splitk_uint2_stage1_kernel<4>), grid, block, shmem, stream, q, k_cache, v_cache, partial_max, partial_sum, partial_acc, n_q_heads, n_kv_heads, attn_len_base, max_slots, num_splits, block_table, page_mask, head_dim, page_head_stride); break;
        default: fprintf(stderr, "[glimmer] splitk_uint2_stage1: unsupported head_dim=%d\n", head_dim); break;
    }
}

// ============================================================================
// Этап 2: Финальная редукция сплитов + Swish/Sigmoid Gating
// Grid:  dim3(n_q_heads, batch_size)
// Block: dim3(head_dim) -> по 1 потоку на каждый элемент головы (128/256/512)
// ============================================================================
__global__ void gated_attn_splitk_stage2_kernel(
    const float* __restrict__ partial_max,  // [batch, n_q_heads, num_splits]
    const float* __restrict__ partial_sum,  // [batch, n_q_heads, num_splits]
    const float* __restrict__ partial_acc,  // [batch, n_q_heads, num_splits, head_dim]
    const __half* __restrict__ gate,        // [batch, n_q_heads, head_dim]
    __half* __restrict__ out,               // [batch, n_q_heads, head_dim]
    int n_q_heads,
    int num_splits,
    int head_dim                            // v1.15: 128/256/512
) {
    int q_h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..head_dim-1
    if (q_h >= n_q_heads || d >= head_dim) return;

    size_t base_meta = (static_cast<size_t>(b) * n_q_heads + q_h) * num_splits;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_sum[base_meta + s] > 0.0f) {
            m_global = fmaxf(m_global, partial_max[base_meta + s]);
        }
    }

    float total_sum = 0.0f;
    float acc_val = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ps = partial_sum[base_meta + s];
        if (ps > 0.0f) {
            float scale = exp2f((partial_max[base_meta + s] - m_global) * 1.44269504f);
            total_sum += ps * scale;
            acc_val += partial_acc[(base_meta + s) * head_dim + d] * scale;
        }
    }

    float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    size_t out_off = (static_cast<size_t>(b) * n_q_heads + q_h) * head_dim + d;
    // v1.10: gate == nullptr (Qwen 3 / Qwen 2.5 — без attn gate) -> пропуск sigmoid(gate).
    if (gate) {
        float g_val = __half2float(gate[out_off]);
        float sigmoid = 1.0f / (1.0f + expf(-g_val));
        out[out_off] = __float2half(acc_val * inv_sum * sigmoid);
    } else {
        out[out_off] = __float2half(acc_val * inv_sum);
    }
}

// ============================================================================
// Pointer-варианты для HIP Graph capture: позиции читаются из device-указателей,
// а не захватываются по значению при инстанцировании графа.
// ============================================================================

// qk_norm_rope_kv_batch_kernel, но base_pos/write_slot_base читаются из *d_pos.
// Для Global-слоёв write_slot_base == base_pos (pos < max_slots), для SWA — base_pos % max_slots;
// max_slots всегда степень двойки, поэтому одна формула base_pos & (max_slots - 1) валидна для обоих.
// v1.15: head_dim/page_head_stride + суб-цикл по 128 (как qk_norm_rope_kv_batch_kernel).
// Шаблон по NSUB = head_dim/128 — r_save ровно под NSUB (NSUB==1 -> ScratchSize=0).
template <int NSUB>
__global__ void qk_norm_rope_kv_batch_ptr_kernel(
    __half* __restrict__ q, __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
    const int* __restrict__ d_pos, int n_q_heads, int n_kv_heads, int max_slots, float theta, float eps,
    int head_dim,                          // v1.15: 128/256/512 (Gemma 4)
    int page_head_stride,                  // v1.15: 16*head_dim + 16*sizeof(__half2)
    int rotary_dim,                        // v1.20: Proportional RoPE — вращать только суб-блоки с sub < rotary_dim
    const float* rope_freqs,               // v1.30: Gemma 4 Global-слои — делители частот RoPE (nullptr = выкл)
    bool apply_v_norm                      // v1.30: Gemma 4 — RMSNorm(V) без веса перед квантованием
) {
    (void)page_head_stride;  // v1.15: ptr-ядро использует legacy ring-layout (hidx*head_dim), stride не нужен
    int head = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int base_pos = *d_pos;
    int write_slot_base = base_pos & (max_slots - 1);
    bool is_q = (head < n_q_heads);
    int h_local = is_q ? head : (head - n_q_heads);
    __half* vec = is_q ? (q + (static_cast<size_t>(b) * n_q_heads + h_local) * head_dim)
                       : (k + (static_cast<size_t>(b) * n_kv_heads + h_local) * head_dim);
    const float* nw = is_q ? q_norm : k_norm;
    const __half* vb = v + (static_cast<size_t>(b) * n_kv_heads + h_local) * head_dim;
    // v1.15: Pass 1 — sum-of-squares over full head_dim + V max-abs (bit-identical for NSUB==1).
    float ss = 0.0f, mv_head = 0.0f, ssv = 0.0f;   // v1.30: ssv — сумма квадратов V (V-Norm, Gemma 4)
    #pragma unroll
    for (int si = 0; si < NSUB; ++si) {
        int sub = si * 128;
        float v0 = __half2float(vec[sub + lane * 2]), v1 = __half2float(vec[sub + lane * 2 + 1]);
        ss += v0 * v0 + v1 * v1;
        if (!is_q) {
            float vv0 = __half2float(vb[sub + lane * 2]), vv1 = __half2float(vb[sub + lane * 2 + 1]);
            mv_head = fmaxf(mv_head, fmaxf(fabsf(vv0), fabsf(vv1)));
            if (apply_v_norm) ssv += vv0 * vv0 + vv1 * vv1;   // v1.30: V-Norm
        }
    }
    for (int o = 32; o > 0; o >>= 1) { ss += __shfl_down(ss, o, 64); mv_head = fmaxf(mv_head, __shfl_down(mv_head, o, 64)); ssv += __shfl_down(ssv, o, 64); }
    float rms = rsqrtf(__shfl(ss, 0, 64) / static_cast<float>(head_dim) + eps);
    // v1.30: V-Norm (Gemma 4) — RMSNorm(V) без веса; v_rms == 1.0f иначе (bit-identical Muse/Qwen).
    float v_rms = apply_v_norm ? rsqrtf(__shfl(ssv, 0, 64) / static_cast<float>(head_dim) + eps) : 1.0f;
    float svv = __shfl(mv_head, 0, 64) * v_rms / 127.0f;
    float isv = (svv > 0.0f) ? (1.0f / svv) : 0.0f;
    // v1.15: Pass 2 — normalize + RoPE per sub-block; save post-RoPE K in registers.
    // v1.20: Proportional RoPE — суб-блоки с sub >= rotary_dim НЕ вращаются
    // (путь идентичен qk_norm_rope_kv_batch_kernel; NSUB==1 + rotary_dim>=128 -> bit-identical v1.15).
    float r_save[NSUB][2];
    float mk_head = 0.0f;
    int rope_pos = base_pos + b;
    #pragma unroll
    for (int si = 0; si < NSUB; ++si) {
        int sub = si * 128;
        float v0 = __half2float(vec[sub + lane * 2]), v1 = __half2float(vec[sub + lane * 2 + 1]);
        v0 *= rms * nw[sub + lane * 2]; v1 *= rms * nw[sub + lane * 2 + 1];
        float r0, r1;
        if (sub < rotary_dim) {
            float ang;
            if (rope_pos < 32768) {
                // v1.30: Gemma 4 rope_freqs — делитель inv_freq для Global-слоёв (nullptr = стандартный theta).
                float inv_freq = powf(theta, -static_cast<float>(sub + lane * 2) / static_cast<float>(head_dim));
                // v1.40: защита от 0/NaN/Inf в rope_freqs.weight (Gemma 4) — inv_freq/0 = Inf -> cosf(Inf) = NaN.
                if (rope_freqs != nullptr) {
                    float rf = rope_freqs[(sub + lane * 2) >> 1];
                    inv_freq = (isfinite(rf) && rf > 0.0f) ? (inv_freq / rf) : 0.0f;
                }
                ang = static_cast<float>(rope_pos) * inv_freq;
            } else {
                double inv_freq = pow(static_cast<double>(theta), -static_cast<double>(sub + lane * 2) / static_cast<double>(head_dim));
                // v1.40: защита от 0/NaN/Inf в rope_freqs.weight (Gemma 4).
                if (rope_freqs != nullptr) {
                    double rf = static_cast<double>(rope_freqs[(sub + lane * 2) >> 1]);
                    inv_freq = (isfinite(rf) && rf > 0.0) ? (inv_freq / rf) : 0.0;
                }
                double ang_d = remainder(static_cast<double>(rope_pos) * inv_freq, 6.283185307179586);
                ang = static_cast<float>(ang_d);
            }
            float cs = cosf(ang), sn = sinf(ang);
            r0 = v0 * cs - v1 * sn; r1 = v0 * sn + v1 * cs;
        } else {
            // v1.20: p-RoPE — координаты за пределами rotary_dim проходят без вращения.
            r0 = v0; r1 = v1;
        }
        vec[sub + lane * 2] = __float2half(r0); vec[sub + lane * 2 + 1] = __float2half(r1);
        r_save[si][0] = r0; r_save[si][1] = r1;
        if (!is_q) mk_head = fmaxf(mk_head, fmaxf(fabsf(r0), fabsf(r1)));
    }
    if (!is_q) {
        for (int o = 32; o > 0; o >>= 1) mk_head = fmaxf(mk_head, __shfl_down(mk_head, o, 64));
        float skv = __shfl(mk_head, 0, 64) / 127.0f;
        float isk = (skv > 0.0f) ? (1.0f / skv) : 0.0f;
        // v1.15: Pass 3 — quantize post-RoPE K + raw V (legacy ring-buffer layout).
        size_t th = static_cast<size_t>(max_slots) * n_kv_heads;
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            int sub = si * 128;
            int slot = (write_slot_base + b) % max_slots;
            size_t hidx = static_cast<size_t>(slot) * n_kv_heads + h_local;
            float vv0 = __half2float(vb[sub + lane * 2]), vv1 = __half2float(vb[sub + lane * 2 + 1]);
            char2* kc2 = reinterpret_cast<char2*>(k_cache + hidx * head_dim + sub);
            char2* vc2 = reinterpret_cast<char2*>(v_cache + hidx * head_dim + sub);
            kc2[lane] = make_char2(static_cast<int8_t>(rintf(r_save[si][0] * isk)), static_cast<int8_t>(rintf(r_save[si][1] * isk)));
            vc2[lane] = make_char2(static_cast<int8_t>(rintf(vv0 * v_rms * isv)), static_cast<int8_t>(rintf(vv1 * v_rms * isv)));
            if (lane == 0 && si == 0) reinterpret_cast<__half2*>(k_cache + th * head_dim)[hidx] = __floats2half2_rn(skv, svv);
        }
    }
}
// v1.15: хост-диспетчер шаблонного qk_norm_rope_kv_batch_ptr_kernel по head_dim.
void glimmer_launch_qk_norm_rope_kv_batch_ptr(
        dim3 grid, dim3 block, size_t shmem, hipStream_t stream,
        __half* q, __half* k, const __half* v, const float* q_norm, const float* k_norm,
        int8_t* k_cache, int8_t* v_cache, const int* d_pos, int n_q_heads, int n_kv_heads,
        int max_slots, float theta, float eps, int head_dim, int page_head_stride, int rotary_dim,
        const float* rope_freqs, bool apply_v_norm) {   // v1.30
    switch (head_dim) {
        case 128: hipLaunchKernelGGL((qk_norm_rope_kv_batch_ptr_kernel<1>), grid, block, shmem, stream, q, k, v, q_norm, k_norm, k_cache, v_cache, d_pos, n_q_heads, n_kv_heads, max_slots, theta, eps, head_dim, page_head_stride, rotary_dim, rope_freqs, apply_v_norm); break;
        case 256: hipLaunchKernelGGL((qk_norm_rope_kv_batch_ptr_kernel<2>), grid, block, shmem, stream, q, k, v, q_norm, k_norm, k_cache, v_cache, d_pos, n_q_heads, n_kv_heads, max_slots, theta, eps, head_dim, page_head_stride, rotary_dim, rope_freqs, apply_v_norm); break;
        case 512: hipLaunchKernelGGL((qk_norm_rope_kv_batch_ptr_kernel<4>), grid, block, shmem, stream, q, k, v, q_norm, k_norm, k_cache, v_cache, d_pos, n_q_heads, n_kv_heads, max_slots, theta, eps, head_dim, page_head_stride, rotary_dim, rope_freqs, apply_v_norm); break;
        default: fprintf(stderr, "[glimmer] qk_norm_rope_kv_batch_ptr: unsupported head_dim=%d\n", head_dim); break;
    }
}

// gated_attn_batch_f16_kernel, но attn_len_base вычисляется внутри из *d_pos.
// Совпадает с HybridKVCache::get_attn_len(i): global -> cur_seq_len; SWA -> min(cur_seq_len, SWA_WINDOW).
// v1.15: head_dim/page_head_stride + суб-цикл по 128 (как gated_attn_batch_f16_kernel).
// v1.45: шаблонизирован по NSUB (head_dim/128) — те же фиксы аккумуляторов, что и в основном ядре.
template<int NSUB>
__global__ void gated_attn_batch_f16_ptr_kernel(
    const __half* __restrict__ q, const int8_t* __restrict__ k_cache, const int8_t* __restrict__ v_cache,
    const __half* __restrict__ gate, __half* __restrict__ out, const int* __restrict__ d_pos,
    int n_q_heads, int n_kv_heads, int max_slots,
    int head_dim,                          // v1.15: 128/256/512 (Gemma 4)
    int page_head_stride                   // v1.15: 16*head_dim + 16*sizeof(__half2)
) {
    (void)page_head_stride;  // v1.15: ptr-ядро использует legacy ring-layout (hidx*head_dim), stride не нужен
    int qh = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int cur_pos = *d_pos;
    int attn_len_base = (max_slots == SWA_WINDOW && cur_pos >= SWA_WINDOW) ? SWA_WINDOW : cur_pos;
    int kvh = qh / (n_q_heads / n_kv_heads);
    // v1.15: Q/out indexed by head_dim/2 half2-elements per head (was hardcoded 64).
    size_t q_off2 = (static_cast<size_t>(b) * n_q_heads + qh) * (head_dim >> 1);
    // v1.45: a0/a1 — массивы по NSUB суб-блокам (ранее скаляры, что ломало 256/512).
    float scale = rsqrtf(static_cast<float>(head_dim)), max_s = -1e30f, sum_e = 0.0f;
    float a0[NSUB] = {0.0f}, a1[NSUB] = {0.0f};
    int seq_len = attn_len_base + b + 1;
    size_t th = static_cast<size_t>(max_slots) * n_kv_heads;
    const char2* kb = reinterpret_cast<const char2*>(k_cache);
    const char2* vb = reinterpret_cast<const char2*>(v_cache);
    const __half2* sc = reinterpret_cast<const __half2*>(reinterpret_cast<const int8_t*>(k_cache) + th * head_dim);
    // v1.15: sub-block loop over head_dim (1 iteration for 128, 2 for 256, 4 for 512).
    // For head_dim == 128 the body is identical to v1.10 (single dot term, single V accum).
    for (int t = wave_id; t < seq_len; t += 8) {
        size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kvh;
        float2 s2 = __half22float2(sc[hidx]);
        float dot = 0.0f;
        // v1.45: per-sub V-аккумуляторы (ранее суммировались в один float2, теряя 128..head_dim-1).
        float v0[NSUB], v1[NSUB];
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            int sub = si * 128;
            char2 kc = kb[hidx * (head_dim >> 1) + (sub >> 1) + lane];
            char2 vc = vb[hidx * (head_dim >> 1) + (sub >> 1) + lane];
            float2 qf = __half22float2(reinterpret_cast<const __half2*>(q)[q_off2 + (sub >> 1) + lane]);
            dot += (qf.x * kc.x + qf.y * kc.y) * s2.x;
            v0[si] = vc.x * s2.y;
            v1[si] = vc.y * s2.y;
        }
        dot *= scale;
        for (int o = 32; o > 0; o >>= 1) dot += __shfl_down(dot, o, 64);
        float s = __shfl(dot, 0, 64), nm = fmaxf(max_s, s), ed = exp2f((max_s - nm) * 1.44269504f), p = exp2f((s - nm) * 1.44269504f);
        sum_e = sum_e * ed + p;
        // v1.45: online-softmax update для каждого суб-блока.
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            a0[si] = a0[si] * ed + p * v0[si];
            a1[si] = a1[si] * ed + p * v1[si];
        }
        max_s = nm;
    }
    // v1.45: s_out — [8][NSUB*64] для всех суб-блоков (ранее [8][64], терялись 128..head_dim-1).
    __shared__ float s_max[8], s_sum[8]; __shared__ float2 s_out[8][NSUB * 64];
    if (lane == 0) { s_max[wave_id] = max_s; s_sum[wave_id] = sum_e; }
    // v1.45: запись всех NSUB суб-блоков в LDS.
    #pragma unroll
    for (int si = 0; si < NSUB; ++si) s_out[wave_id][si * 64 + lane] = make_float2(a0[si], a1[si]);
    __syncthreads();
    if (wave_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_max[w]);
        // v1.45: финальная редукция для каждого суб-блока.
        #pragma unroll
        for (int si = 0; si < NSUB; ++si) {
            float ts = 0.0f, f0 = 0.0f, f1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (s_sum[w] > 0.0f) { float c = exp2f((s_max[w] - m_all) * 1.44269504f); ts += s_sum[w] * c; f0 += s_out[w][si * 64 + lane].x * c; f1 += s_out[w][si * 64 + lane].y * c; }
            float inv = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
            // v1.10: gate == nullptr (Qwen 3 / Qwen 2.5 — без attn gate) -> пропуск sigmoid(gate).
            // Sibling-фикс: этот ptr-керн запускается в TP=2 decode-пути engine.hpp (use_ptr_kernels).
            // v1.45: gate/out индексы смещены на si*64 (суб-блок).
            if (gate) {
                float2 gf = __half22float2(reinterpret_cast<const __half2*>(gate)[q_off2 + si * 64 + lane]);
                reinterpret_cast<__half2*>(out)[q_off2 + si * 64 + lane] = __floats2half2_rn((f0 * inv) / (1.0f + expf(-gf.x)), (f1 * inv) / (1.0f + expf(-gf.y)));
            } else {
                reinterpret_cast<__half2*>(out)[q_off2 + si * 64 + lane] = __floats2half2_rn(f0 * inv, f1 * inv);
            }
        }
    }
}

// v1.45: хост-диспетчер шаблонного gated_attn_batch_f16_ptr_kernel по head_dim.
void glimmer_launch_gated_attn_batch_f16_ptr(
        dim3 grid, dim3 block, size_t shmem, hipStream_t stream,
        const __half* q, const int8_t* k_cache, const int8_t* v_cache,
        const __half* gate, __half* out, const int* d_pos,
        int n_q_heads, int n_kv_heads, int max_slots, int head_dim, int page_head_stride) {
    switch (head_dim) {
        case 128: hipLaunchKernelGGL((gated_attn_batch_f16_ptr_kernel<1>), grid, block, shmem, stream, q, k_cache, v_cache, gate, out, d_pos, n_q_heads, n_kv_heads, max_slots, head_dim, page_head_stride); break;
        case 256: hipLaunchKernelGGL((gated_attn_batch_f16_ptr_kernel<2>), grid, block, shmem, stream, q, k_cache, v_cache, gate, out, d_pos, n_q_heads, n_kv_heads, max_slots, head_dim, page_head_stride); break;
        case 512: hipLaunchKernelGGL((gated_attn_batch_f16_ptr_kernel<4>), grid, block, shmem, stream, q, k_cache, v_cache, gate, out, d_pos, n_q_heads, n_kv_heads, max_slots, head_dim, page_head_stride); break;
        default: fprintf(stderr, "[glimmer] gated_attn_batch_f16_ptr: unsupported head_dim=%d\n", head_dim); break;
    }
}
// ============================================================================
// 4-Row Register-Only sdot4 GEMM: 1 wave64 = 4 строки W x до 6 токенов X (0 LDS!)
// ============================================================================
__global__ void gemm_q4_q8_4row_reg_kernel(
    const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    __half* __restrict__ Y, int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 4;
    if (row_base >= rows) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[4][6] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t w_lo[4], w_hi[4]; float dw[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row_base + r < rows) {
                const BlockQ4W64* blk = W + static_cast<size_t>(row_base + r) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else { dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(m) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) if (row_base + r < rows) {
        #pragma unroll
        for (int m = 0; m < 6; ++m) if (m < batch_size) {
            for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
            if (lane == 0) Y[static_cast<size_t>(m) * rows + row_base + r] = __float2half(acc[r][m]);
        }
    }
}

__global__ void fused_qkvg_4row_reg_kernel(
    const BlockQ4W64* __restrict__ wq, const BlockQ4W64* __restrict__ wk,
    const BlockQ4W64* __restrict__ wv, const BlockQ4W64* __restrict__ wg,
    const BlockQ8W64* __restrict__ X,
    __half* __restrict__ yq, __half* __restrict__ yk, __half* __restrict__ yv, __half* __restrict__ yg,
    int rq, int rkv, int rg, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 4;
    int tot = rq + 2 * rkv + rg;
    if (row_base >= tot) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[4][6] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t w_lo[4], w_hi[4]; float dw[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int gid = row_base + r;
            if (gid < tot) {
                const BlockQ4W64* wm = (gid < rq) ? wq : ((gid < rq + rkv) ? wk : ((gid < rq + 2 * rkv) ? wv : wg));
                int lr = (gid < rq) ? gid : ((gid < rq + rkv) ? gid - rq : ((gid < rq + 2 * rkv) ? gid - rq - rkv : gid - rq - 2 * rkv));
                const BlockQ4W64* blk = wm + static_cast<size_t>(lr) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else { dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(m) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gid = row_base + r;
        if (gid < tot) {
            #pragma unroll
            for (int m = 0; m < 6; ++m) if (m < batch_size) {
                for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
                if (lane == 0) {
                    if (gid < rq) yq[static_cast<size_t>(m) * rq + gid] = __float2half(acc[r][m]);
                    else if (gid < rq + rkv) yk[static_cast<size_t>(m) * rkv + gid - rq] = __float2half(acc[r][m]);
                    else if (gid < rq + 2 * rkv) yv[static_cast<size_t>(m) * rkv + gid - rq - rkv] = __float2half(acc[r][m]);
                    else yg[static_cast<size_t>(m) * rg + gid - rq - 2 * rkv] = __float2half(acc[r][m]);
                }
            }
        }
    }
}


// Слияние RMSNorm + квантование в BlockQ8W64 (убирает промежуточный FP16 буфер в HBM2!)
__global__ void fused_rmsnorm_quantize_q8_kernel(
    const __half* __restrict__ x, const float* __restrict__ weight,
    BlockQ8W64* __restrict__ out_q8, int cols, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256 потоков
    const __half* xb = x + static_cast<size_t>(b) * cols;
    BlockQ8W64* ob = out_q8 + static_cast<size_t>(b) * (cols >> 6);

    float ss = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float v = __half2float(xb[i]);
        ss += v * v;
    }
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

    // 4 волны по 64 потока квантуют блоки по 64 элемента
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int num_blocks = cols >> 6;
    for (int blk = wave_id; blk < num_blocks; blk += 4) {
        int c = blk * 64 + lane;
        float val = __half2float(xb[c]) * rms * weight[c];
        float amax = fabsf(val);
        for (int o = 32; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down(amax, o, 64));
        amax = __shfl(amax, 0, 64);
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = static_cast<int8_t>(rintf(val * inv_d));
        if (lane == 0) ob[blk].d_fp16 = __half_as_ushort(__float2half(d));
        
        // Пакуем 4 соседних int8 в int32_t через __shfl (как в quantize_f16_to_q8_w64_kernel)
        uint32_t uq = static_cast<uint32_t>(static_cast<uint8_t>(q));
        uint32_t q0 = __shfl(uq, (lane & ~3) + 0, 64);
        uint32_t q1 = __shfl(uq, (lane & ~3) + 1, 64);
        uint32_t q2 = __shfl(uq, (lane & ~3) + 2, 64);
        uint32_t q3 = __shfl(uq, (lane & ~3) + 3, 64);
        
        if ((lane & 3) == 0) {
            int g = lane >> 2;  // 0..15
            ob[blk].qs[((g & 7) << 1) | (g >> 3)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
    }
}

__global__ void fused_post_res_pre_norm_q8_kernel(
    const __half* __restrict__ branch_out, const float* __restrict__ post_weight,
    __half* __restrict__ residual, const float* __restrict__ next_pre_weight,
    BlockQ8W64* __restrict__ out_q8, int hidden_size, float eps,
    float branch_scale) {   // v1.30: Gemma 4 layer_output_scale (1.0f для Muse/Qwen — bit-identical)
    size_t off = static_cast<size_t>(blockIdx.x) * hidden_size;
    branch_out += off;
    residual += off;
    BlockQ8W64* ob = out_q8 + static_cast<size_t>(blockIdx.x) * (hidden_size >> 6);

    __shared__ float s_sum[4];
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;

    // v1.10: post_weight == nullptr (без post-attention norm, напр. Qwen) ->
    // обычное сложение r = residual + branch_out, пропуская RMSNorm branch_out и post_weight.
    float inv_rms1 = 0.0f;
    if (post_weight != nullptr) {
        // Проход 1: RMSNorm по branch_out
        float sq1 = 0.0f;
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float v = __half2float(branch_out[i]);
            sq1 += v * v;
        }
        for (int offset = 32; offset > 0; offset >>= 1) sq1 += __shfl_down(sq1, offset, 64);
        if (lane_id == 0) s_sum[wave_id] = sq1;
        __syncthreads();
        if (tid == 0) s_sum[0] = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / hidden_size + eps);
        __syncthreads();
        inv_rms1 = s_sum[0];
    }

    // Проход 2: residual + branch_out (с post_weight-масштабом при наличии), затем RMSNorm по результату
    float sq2 = 0.0f;
    if (post_weight != nullptr) {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float r = __half2float(residual[i]) + __half2float(branch_out[i]) * branch_scale * inv_rms1 * post_weight[i];
            residual[i] = __float2half(r);
            sq2 += r * r;
        }
    } else {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float r = __half2float(residual[i]) + __half2float(branch_out[i]) * branch_scale;
            residual[i] = __float2half(r);
            sq2 += r * r;
        }
    }
    for (int offset = 32; offset > 0; offset >>= 1) sq2 += __shfl_down(sq2, offset, 64);
    if (lane_id == 0) s_sum[wave_id] = sq2;
    __syncthreads();
    if (tid == 0) s_sum[0] = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / hidden_size + eps);
    __syncthreads();
    float inv_rms2 = s_sum[0];

    // Проход 3: квантование residual * inv_rms2 * next_pre_weight в BlockQ8W64
    // 4 волны по 64 потока: wave_id = tid >> 6, lane = tid & 63, blk = wave_id; blk += 4
    int num_blocks = hidden_size >> 6;
    for (int blk = wave_id; blk < num_blocks; blk += 4) {
        int c = blk * 64 + lane_id;
        float r_val = __half2float(residual[c]);
        float val = r_val * inv_rms2 * next_pre_weight[c];

        // amax через __shfl_xor (как в quantize_f16_to_q8_w64_kernel)
        float amax = fabsf(val);
        for (int o = 32; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));

        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(val * inv_d);
        q = max(-127, min(127, q));
        uint32_t uq = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));

        // Пакуем 4 соседних int8 в int32_t (как в quantize_f16_to_q8_w64_kernel)
        uint32_t q0 = __shfl(uq, (lane_id & ~3) + 0, 64);
        uint32_t q1 = __shfl(uq, (lane_id & ~3) + 1, 64);
        uint32_t q2 = __shfl(uq, (lane_id & ~3) + 2, 64);
        uint32_t q3 = __shfl(uq, (lane_id & ~3) + 3, 64);

        BlockQ8W64* dst = ob + blk;
        if (lane_id == 0) {
            dst->d_fp16 = __half_as_ushort(__float2half(d));
            dst->pad = 0;
        }
        if ((lane_id & 3) == 0) {
            int g = lane_id >> 2;  // 0..15
            dst->qs[((g & 7) << 1) | (g >> 3)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
    }
}


// Слияние SwiGLU(gate, up) + квантование в BlockQ8W64 (1 волна = 1 блок из 64 элементов, 0 промежуточной памяти!)
__global__ void fused_swiglu_quantize_q8_kernel(
    const __half* __restrict__ gate, const __half* __restrict__ up,
    BlockQ8W64* __restrict__ out_q8, int cols, int act_mode
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int blk = blockIdx.x * 4 + wave_id;
    int b = blockIdx.y;
    int num_blocks = cols >> 6;
    if (blk >= num_blocks) return;

    size_t off = (static_cast<size_t>(b) * num_blocks + blk) * 64 + lane;
    float g = __half2float(gate[off]);
    float u = __half2float(up[off]);
    // v1.10: act_mode 0 = SwiGLU (Muse/Qwen); 1 = GeGLU gelu_tanh (Gemma 3, ARCH_FFN_GEGLU).
    float val;
    if (act_mode == 0) {
        val = (g / (1.0f + expf(-g))) * u;
    } else {
        float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
        val = 0.5f * g * (1.0f + tanhf(inner)) * u;
    }

    float amax = fabsf(val);
    for (int o = 32; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down(amax, o, 64));
    amax = __shfl(amax, 0, 64);

    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = static_cast<int8_t>(rintf(val * inv_d));

    BlockQ8W64* dst = out_q8 + static_cast<size_t>(b) * num_blocks + blk;
    if (lane == 0) dst->d_fp16 = __half_as_ushort(__float2half(d));
    
    // Пакуем 4 соседних int8 в int32_t через __shfl (как в quantize_f16_to_q8_w64_kernel)
    uint32_t uq = static_cast<uint32_t>(static_cast<uint8_t>(q));
    uint32_t q0 = __shfl(uq, (lane & ~3) + 0, 64);
    uint32_t q1 = __shfl(uq, (lane & ~3) + 1, 64);
    uint32_t q2 = __shfl(uq, (lane & ~3) + 2, 64);
    uint32_t q3 = __shfl(uq, (lane & ~3) + 3, 64);
    
    if ((lane & 3) == 0) {
        int g = lane >> 2;  // 0..15
        dst->qs[((g & 7) << 1) | (g >> 3)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
}


// ============================================================================
// 2-Row High-Occupancy sdot4 GEMM: 1 wave64 = 2 строки W x до 4 токенов X (43.16 tok/s!)
// ============================================================================
__global__ void gemm_q4_q8_2row_reg_kernel(
    const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    __half* __restrict__ Y, int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 2;
    int m_base = blockIdx.y * 4;
    if (row_base >= rows || m_base >= batch_size) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[2][4] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t w_lo[2], w_hi[2]; float dw[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row_base + r < rows) {
                const BlockQ4W64* blk = W + static_cast<size_t>(row_base + r) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else { dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) if (row_base + r < rows) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
                if (lane == 0) Y[static_cast<size_t>(gm) * rows + row_base + r] = __float2half(acc[r][m]);
            }
        }
    }
}

// ============================================================================
// v1.5.1: Fused LM Head + Top-1 Argmax (GEMM + частичный argmax в одном ядре)
// Математика 1-в-1 идентична gemm_q4_q8_2row_reg_kernel, но вместо записи
// logits в HBM2 (808 КБ) каждый блок пишет лишь свой локальный максимум.
// Эпилог: 4 волны -> s_v/s_i[4][4] -> tid 0..3 выбирают максимум по волнам.
// ============================================================================
__global__ void gemm_q4_q8_2row_argmax_kernel(
    const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    float* __restrict__ part_vals, int* __restrict__ part_ids,
    int rows, int cols, int batch_size, int id_offset
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 2;
    // grid.y == 1: m_base = 0, batch_size <= 4 покрывается m = 0..3

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[2][4] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t w_lo[2], w_hi[2]; float dw[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row_base + r < rows) {
                const BlockQ4W64* blk = W + static_cast<size_t>(row_base + r) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else { dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int gm = m;  // m_base = 0
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }

    // Редукция по волне (как в 2row_reg), затем локальный argmax по своим 2 строкам
    __shared__ float s_v[4][4];
    __shared__ int s_i[4][4];

    #pragma unroll
    for (int r = 0; r < 2; ++r) if (row_base + r < rows) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < batch_size) {
                for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float bv = -1e30f; int bi = 0;
            if (m < batch_size) {
                if (row_base + 0 < rows) { bv = acc[0][m]; bi = row_base + 0 + id_offset; }
                if (row_base + 1 < rows && acc[1][m] > bv) { bv = acc[1][m]; bi = row_base + 1 + id_offset; }
            }
            s_v[m][wave_id] = bv;
            s_i[m][wave_id] = bi;
        }
    }
    __syncthreads();

    // Потоки tid = 0..3 (по одному на каждый m < batch_size) выбирают максимум из 4 волн
    if (tid < batch_size) {
        float bv = -1e30f; int bi = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_v[tid][w] > bv) { bv = s_v[tid][w]; bi = s_i[tid][w]; }
        }
        part_vals[tid * gridDim.x + blockIdx.x] = bv;
        part_ids[tid * gridDim.x + blockIdx.x] = bi;
    }
}

// ============================================================================
// Аппаратный sdot4 GEMM: Q8_W64 x Q8_W64 (2 строки W на wave64, 4 токена X
// в регистрах, 0 LDS). Полная аналогия gemm_q4_q8_2row_reg_kernel, но W уже
// в BlockQ8W64: qs[sub_lane] = элементы 0..31, qs[sub_lane+8] = 32..63 —
// ровно тот же порядок упаковки, что и у X (quantize_f16_to_q8_w64_kernel).
// ============================================================================
__global__ void gemm_q8_q8_2row_reg_kernel(
    const BlockQ8W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    __half* __restrict__ Y, int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 2;
    int m_base = blockIdx.y * 4;
    if (row_base >= rows || m_base >= batch_size) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7;
    float acc[2][4] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t wq_lo[2], wq_hi[2]; float dw[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row_base + r < rows) {
                const BlockQ8W64* blk = W + static_cast<size_t>(row_base + r) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint2 wpair = *reinterpret_cast<const uint2*>(&blk->qs[sub_lane * 2]);
                wq_lo[r] = static_cast<int32_t>(wpair.x);
                wq_hi[r] = static_cast<int32_t>(wpair.y);
            } else { dw[r] = 0.0f; wq_lo[r] = 0; wq_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(wq_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(wq_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) if (row_base + r < rows) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
                if (lane == 0) Y[static_cast<size_t>(gm) * rows + row_base + r] = __float2half(acc[r][m]);
            }
        }
    }
}

__global__ void fused_qkvg_2row_reg_kernel(
    const BlockQ4W64* __restrict__ wq, const BlockQ4W64* __restrict__ wk,
    const BlockQ4W64* __restrict__ wv, const BlockQ4W64* __restrict__ wg,
    const BlockQ8W64* __restrict__ X,
    __half* __restrict__ yq, __half* __restrict__ yk, __half* __restrict__ yv, __half* __restrict__ yg,
    int rq, int rkv, int rg, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 2, tot = rq + 2 * rkv + rg;
    int m_base = blockIdx.y * 4;
    if (row_base >= tot || m_base >= batch_size) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[2][4] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t w_lo[2], w_hi[2]; float dw[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int gid = row_base + r;
            if (gid < tot) {
                const BlockQ4W64* wm = (gid < rq) ? wq : ((gid < rq + rkv) ? wk : ((gid < rq + 2 * rkv) ? wv : wg));
                int lr = (gid < rq) ? gid : ((gid < rq + rkv) ? gid - rq : ((gid < rq + 2 * rkv) ? gid - rq - rkv : gid - rq - 2 * rkv));
                const BlockQ4W64* blk = wm + static_cast<size_t>(lr) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else { dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int gid = row_base + r;
        if (gid < tot) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int gm = m_base + m;
                if (gm < batch_size) {
                    for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
                    if (lane == 0) {
                        if (gid < rq) yq[static_cast<size_t>(gm) * rq + gid] = __float2half(acc[r][m]);
                        else if (gid < rq + rkv) yk[static_cast<size_t>(gm) * rkv + gid - rq] = __float2half(acc[r][m]);
                        else if (gid < rq + 2 * rkv) yv[static_cast<size_t>(gm) * rkv + gid - rq - rkv] = __float2half(acc[r][m]);
                        else yg[static_cast<size_t>(gm) * rg + gid - rq - 2 * rkv] = __float2half(acc[r][m]);
                    }
                }
            }
        }
    }
}

// 2-Row Prefill-16 sdot4 GEMM + локальный VRAM lookup эмбеддингов
__global__ void embed_lookup_rmsnorm_kernel(
    const __half* __restrict__ emb0, const __half* __restrict__ emb1,
    const int* __restrict__ toks, __half* __restrict__ out,
    int vocab_per_shard, int cols, float eps
) {
    int b = blockIdx.x, tid = threadIdx.x;
    int tok = toks[b];
    const __half* src = (tok < vocab_per_shard)
        ? (emb0 + static_cast<size_t>(tok) * cols)
        : (emb1 + static_cast<size_t>(tok - vocab_per_shard) * cols);
    __half* dst = out + static_cast<size_t>(b) * cols;

    float ss = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float v = __half2float(src[i]);
        ss += v * v;
    }
    __shared__ float s_red[4];
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_down(ss, o, 64);
    if ((tid & 63) == 0) s_red[tid >> 6] = ss;
    __syncthreads();
    if (tid == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / cols + eps);
    __syncthreads();
    float rms = s_red[0];
    for (int i = tid; i < cols; i += 256) dst[i] = __float2half(__half2float(src[i]) * rms);
}

// v1.10: ARCH_EMBD_SCALE_SQRT (Gemma 3) — lookup эмбеддингов без RMSNorm:
// каждый элемент умножается на sqrt(hidden_size) (cols == hidden_size).
__global__ void embed_scale_f16_kernel(
    const __half* __restrict__ emb0, const __half* __restrict__ emb1,
    const int* __restrict__ toks, __half* __restrict__ out,
    int vocab_per_shard, int cols
) {
    int b = blockIdx.x, tid = threadIdx.x;
    int tok = toks[b];
    const __half* src = (tok < vocab_per_shard)
        ? (emb0 + static_cast<size_t>(tok) * cols)
        : (emb1 + static_cast<size_t>(tok - vocab_per_shard) * cols);
    __half* dst = out + static_cast<size_t>(b) * cols;
    float scale = sqrtf(static_cast<float>(cols));
    for (int i = tid; i < cols; i += 256)
        dst[i] = __float2half(__half2float(src[i]) * scale);
}

// v1.10: Qwen 2.5/3 — lookup эмбеддингов без нормализации/масштабирования (raw).
__global__ void embed_lookup_raw_kernel(
    const __half* __restrict__ emb0, const __half* __restrict__ emb1,
    const int* __restrict__ toks, __half* __restrict__ out,
    int vocab_per_shard, int cols
) {
    int b = blockIdx.x, tid = threadIdx.x;
    int tok = toks[b];
    const __half* src = (tok < vocab_per_shard)
        ? (emb0 + static_cast<size_t>(tok) * cols)
        : (emb1 + static_cast<size_t>(tok - vocab_per_shard) * cols);
    __half* dst = out + static_cast<size_t>(b) * cols;
    for (int i = tid; i < cols; i += 256) dst[i] = src[i];
}

// 2-Row High-Occupancy sdot4 GEMM: 1 wave64 = 2 строки W x до 4 токенов X (43.16 tok/s!)
// ============================================================================
__global__ void gemm_q4_q8_2row_pf8_kernel(
    const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    __half* __restrict__ Y, int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 2;
    int m_base = blockIdx.y * 8;
    if (row_base >= rows || m_base >= batch_size) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[2][8] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t w_lo[2], w_hi[2]; float dw[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row_base + r < rows) {
                const BlockQ4W64* blk = W + static_cast<size_t>(row_base + r) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else { dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) if (row_base + r < rows) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
                if (lane == 0) Y[static_cast<size_t>(gm) * rows + row_base + r] = __float2half(acc[r][m]);
            }
        }
    }
}

// ============================================================================
// v3.0.0 (Задача Б): Bank-Conflict-Free 32×32 LDS-тайловый MMQ (sdot4) GEMM
// Архитектура из ik_llama.cpp (mmq.cu): TILE_M = 32 (токенов X), TILE_N = 32
// (строк W), TILE_K = 256 (4 блока по 64 элемента). LDS с +1 словом паддинга
// на строку (s_w_qs[32][33], s_x_qs[32][65]) полностью устраняет bank conflicts
// за счёт сдвига банков на каждой строке. Вычислительный микротайл 2×2
// (4 аккумулятора float acc[2][2] -> < 48 VGPR, 0 spill).
// Сетка: dim3((rows + 31) / 32, (batch_size + 31) / 32); блок: dim3(256) — 4 волны.
// ============================================================================
__global__ void gemm_q4_q8_mmq_32x32_kernel(
    const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    __half* __restrict__ Y, int rows, int cols, int batch_size
) {
    int tid = threadIdx.x;  // 0..255

    int row_base = blockIdx.x * 32;   // базовая строка W
    int m_base = blockIdx.y * 32;     // базовый токен X

    int num_blocks = cols >> 6;       // количество 64-элементных блоков по K

    // LDS с padding от bank conflicts (~14 КБ на блок -> 4 блока на 64 КБ CU)
    __shared__ uint32_t s_w_qs[32][33]; // +1 padding против bank conflicts
    __shared__ float    s_w_d[32][4];
    __shared__ int32_t  s_x_qs[32][65]; // +1 padding против bank conflicts
    __shared__ float    s_x_d[32][4];

    // Кооперативная загрузка в LDS (256 потоков)
    // W: 32 × 32 = 1024 слова uint32_t -> по 4 слова на поток tid = 0..255
    // X_q8: 32 × 64 = 2048 слов int32_t -> по 8 слов на поток tid = 0..255
    for (int bb = 0; bb < num_blocks; bb += 4) {
        // Загрузка W: каждый поток грузит 4 слова (по одному на каждый bk)
        #pragma unroll
        for (int bk = 0; bk < 4; ++bk) {
            int wr = tid >> 3;        // 0..31 — строка W
            int wg = tid & 7;         // 0..7 — группа слов внутри блока
            int global_row = row_base + wr;
            int global_blk = bb + bk;

            if (global_row < rows && global_blk < num_blocks) {
                const BlockQ4W64* blk = W + static_cast<size_t>(global_row) * num_blocks + global_blk;
                // Читаем 4 слова (по 8 нибблов в каждом) из 32-байтногоqs массива
                int word_idx = wg;  // 0..7
                uint32_t packed = *reinterpret_cast<const uint32_t*>(blk->qs + word_idx * 4);
                s_w_qs[wr][bk * 8 + word_idx] = packed;
                if (wg == 0) {
                    s_w_d[wr][bk] = __half2float(__ushort_as_half(blk->d_fp16));
                }
            } else {
                // За пределами границ: писать 0x88888888u (нейтральное значение для sdot4)
                s_w_qs[wr][bk * 8 + wg] = 0x88888888u;
                if (wg == 0) s_w_d[wr][bk] = 0.0f;
            }
        }

        // Загрузка X_q8: каждый поток грузит 8 слов (по 2 на каждый bk)
        #pragma unroll
        for (int bk = 0; bk < 4; ++bk) {
            int xm = tid >> 3;        // 0..31 — токен X
            int xg = tid & 7;         // 0..7 — группа слов внутри блока
            int global_token = m_base + xm;
            int global_blk = bb + bk;

            if (global_token < batch_size && global_blk < num_blocks) {
                const BlockQ8W64* xblk = X + static_cast<size_t>(global_token) * num_blocks + global_blk;
                // Читаем 2 слова (qs[xg] и qs[xg+8]) из 16-словего массива
                int32_t xlo = xblk->qs[xg];
                int32_t xhi = xblk->qs[xg + 8];
                s_x_qs[xm][bk * 16 + xg] = xlo;
                s_x_qs[xm][bk * 16 + xg + 8] = xhi;
                if (xg == 0) {
                    s_x_d[xm][bk] = __half2float(__ushort_as_half(xblk->d_fp16));
                }
            } else {
                // За пределами границ: писать 0 и d = 0.0f
                s_x_qs[xm][bk * 16 + xg] = 0;
                s_x_qs[xm][bk * 16 + xg + 8] = 0;
                if (xg == 0) s_x_d[xm][bk] = 0.0f;
            }
        }

        __syncthreads();

        // Вычислительный микротайл 2×2 (4 аккумулятора float acc[2][2])
        // Поток tid (0..255) вычисляет строки wr0 = (tid >> 4) * 2, wr1 = wr0 + 1
        // и токены xm0 = (tid & 15) * 2, xm1 = xm0 + 1.
        int wr0 = (tid >> 4) * 2;  // 0, 2, 4, ..., 30
        int wr1 = wr0 + 1;
        int xm0 = (tid & 15) * 2;  // 0, 2, 4, ..., 30
        int xm1 = xm0 + 1;

        float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

        // Цикл по K-tile (НЕ ставь #pragma unroll на внешний цикл bk,
        // чтобы компилятор не раздул VGPR выше 64!)
        for (int bk = 0; bk < 4; ++bk) {
            // v3.1.0: целочисленные аккумуляторы isum — dw*dx выносится наружу цикла k
            // (ранее умножение выполнялось 8 раз на блок bk, хотя масштабы постоянны)
            int32_t isum00 = 0, isum01 = 0, isum10 = 0, isum11 = 0;

            // Внутренний цикл по 8 словам (unroll 1 — при unroll 2 компилятор
            // держит 2 итерации загрузок одновременно и spill-ит 6 VGPR)
            #pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                // Беззаёмная распаковка s_w_qs[wr][bk * 8 + k] в w_lo/w_hi
                uint32_t w_pk0 = s_w_qs[wr0][bk * 8 + k];
                uint32_t w_pk1 = s_w_qs[wr1][bk * 8 + k];
                int32_t w_lo0 = static_cast<int32_t>(((w_pk0 & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                int32_t w_hi0 = static_cast<int32_t>((((w_pk0 >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                int32_t w_lo1 = static_cast<int32_t>(((w_pk1 & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                int32_t w_hi1 = static_cast<int32_t>((((w_pk1 >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

                // Чтение X из LDS: s_x_qs[xm][bk * 16 + k] и s_x_qs[xm][bk * 16 + k + 8]
                int32_t x_lo0 = s_x_qs[xm0][bk * 16 + k];
                int32_t x_hi0 = s_x_qs[xm0][bk * 16 + k + 8];
                int32_t x_lo1 = s_x_qs[xm1][bk * 16 + k];
                int32_t x_hi1 = s_x_qs[xm1][bk * 16 + k + 8];

                // sdot4: 4×int8 → int32 dot-product за 1 цикл (накопление в isum без float)
                isum00 = __builtin_amdgcn_sdot4(w_lo0, x_lo0, isum00, false);
                isum00 = __builtin_amdgcn_sdot4(w_hi0, x_hi0, isum00, false);
                isum01 = __builtin_amdgcn_sdot4(w_lo0, x_lo1, isum01, false);
                isum01 = __builtin_amdgcn_sdot4(w_hi0, x_hi1, isum01, false);
                isum10 = __builtin_amdgcn_sdot4(w_lo1, x_lo0, isum10, false);
                isum10 = __builtin_amdgcn_sdot4(w_hi1, x_hi0, isum10, false);
                isum11 = __builtin_amdgcn_sdot4(w_lo1, x_lo1, isum11, false);
                isum11 = __builtin_amdgcn_sdot4(w_hi1, x_hi1, isum11, false);
            }

            // v3.1.0: умножение на масштабы dw*dx — ровно один раз на блок bk
            float dw0 = s_w_d[wr0][bk], dx0 = s_x_d[xm0][bk];
            float dw1 = s_w_d[wr1][bk], dx1 = s_x_d[xm1][bk];
            acc[0][0] += (dw0 * dx0) * static_cast<float>(isum00);
            acc[0][1] += (dw0 * dx1) * static_cast<float>(isum01);
            acc[1][0] += (dw1 * dx0) * static_cast<float>(isum10);
            acc[1][1] += (dw1 * dx1) * static_cast<float>(isum11);
        }

        __syncthreads();

        // Эпилог: запись 4 элементов FP16 в Y[(m_base + xm) * rows + row_base + wr]
        int global_wr0 = row_base + wr0, global_wr1 = row_base + wr1;
        int global_xm0 = m_base + xm0, global_xm1 = m_base + xm1;

        if (global_wr0 < rows && global_xm0 < batch_size) {
            Y[static_cast<size_t>(global_xm0) * rows + global_wr0] = __float2half(acc[0][0]);
        }
        if (global_wr0 < rows && global_xm1 < batch_size) {
            Y[static_cast<size_t>(global_xm1) * rows + global_wr0] = __float2half(acc[0][1]);
        }
        if (global_wr1 < rows && global_xm0 < batch_size) {
            Y[static_cast<size_t>(global_xm0) * rows + global_wr1] = __float2half(acc[1][0]);
        }
        if (global_wr1 < rows && global_xm1 < batch_size) {
            Y[static_cast<size_t>(global_xm1) * rows + global_wr1] = __float2half(acc[1][1]);
        }
    }
}

// v1.9.0: 16-строчное Prefill GEMM (1row_pf16) — удвоение скорости Prefill.
// Каждая волна wave64 обрабатывает 1 строку W и 16 токенов X (M=16), переиспользуя
// каждую строку весов на 16 токенов. Читает Q4-веса напрямую (без декванта в FP16,
// как в rocBLAS-пути gemm_prefill_rocblas). acc[16] = 16 VGPR-аккумуляторов на поток
// (в пределах лимита <= 64 VGPR на gfx906, 0 spill). Сетка: dim3((rows+3)/4, (batch+15)/16).
__global__ void gemm_q4_q8_1row_pf16_kernel(
    const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    __half* __restrict__ Y, int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = blockIdx.x * 4 + wave_id;   // 1 строка W на волну
    int m_base = blockIdx.y * 16;              // 16 токенов X на волну
    if (row_base >= rows || m_base >= batch_size) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[16] = {0.0f};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        // 1 раз читаем блок W (переиспользуется на все 16 токенов)
        const BlockQ4W64* blk = W + static_cast<size_t>(row_base) * num_blocks + b;
        float dw = __half2float(__ushort_as_half(blk->d_fp16));
        uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
        int32_t w_lo = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
        int32_t w_hi = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

        // Для каждого из 16 токенов: читаем BlockQ8W64 и накапливаем acc[m]
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                int32_t isum = __builtin_amdgcn_sdot4(w_lo, xlo, 0, false);
                isum = __builtin_amdgcn_sdot4(w_hi, xhi, isum, false);
                acc[m] += (dw * dx) * static_cast<float>(isum);
            }
        }
    }
    // Редукция acc[m] по wave64 и запись FP16 выхода
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        int gm = m_base + m;
        if (gm < batch_size) {
            for (int o = 32; o > 0; o >>= 1) acc[m] += __shfl_down(acc[m], o, 64);
            if (lane == 0) Y[static_cast<size_t>(gm) * rows + row_base] = __float2half(acc[m]);
        }
    }
}

// v2.0.0: 2-row 16-token Prefill GEMM (2row_pf16) — удвоение пропускной способности Prefill.
// Каждая волна wave64 обрабатывает 2 строки W и 16 токенов X (M=16), переиспользуя
// каждую строку весов на 16 токенов и каждую пару X-блоков на 2 строки W.
// Читает Q4-веса напрямую (без декванта в FP16). acc[2][16] = 32 VGPR-аккумуляторов на поток
// (в пределах лимита <= 64 VGPR на gfx906, 0 spill). Сетка: dim3((rows+7)/8, (batch+15)/16).
__global__ void gemm_q4_q8_2row_pf16_kernel(
    const BlockQ4W64* __restrict__ W, const BlockQ8W64* __restrict__ X,
    __half* __restrict__ Y, int rows, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = blockIdx.x * 8 + wave_id * 2;   // 2 строки W на волну
    int m_base = blockIdx.y * 16;                   // 16 токенов X на волну
    if (row_base >= rows || m_base >= batch_size) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[2][16] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        // Читаем 2 блока W (row_base+0 и row_base+1)
        int32_t w_lo[2], w_hi[2];
        float dw[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int gid = row_base + r;
            if (gid < rows) {
                const BlockQ4W64* blk = W + static_cast<size_t>(gid) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else {
                dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0;
            }
        }

        // Для каждого из 16 токенов: читаем 1 блок X и накапливаем acc[r][m] для обеих строк
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    // Редукция acc[r][m] по wave64 и запись FP16 выхода
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int gid = row_base + r;
        if (gid < rows) {
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                int gm = m_base + m;
                if (gm < batch_size) {
                    for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
                    if (lane == 0) Y[static_cast<size_t>(gm) * rows + gid] = __float2half(acc[r][m]);
                }
            }
        }
    }
}

__global__ void fused_qkvg_2row_pf8_kernel(
    const BlockQ4W64* __restrict__ wq, const BlockQ4W64* __restrict__ wk,
    const BlockQ4W64* __restrict__ wv, const BlockQ4W64* __restrict__ wg,
    const BlockQ8W64* __restrict__ X,
    __half* __restrict__ yq, __half* __restrict__ yk, __half* __restrict__ yv, __half* __restrict__ yg,
    int rq, int rkv, int rg, int cols, int batch_size
) {
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int row_base = (blockIdx.x * 4 + wave_id) * 2, tot = rq + 2 * rkv + rg;
    int m_base = blockIdx.y * 8;
    if (row_base >= tot || m_base >= batch_size) return;

    int num_blocks = cols >> 6, sub_blk = lane >> 3, sub_lane = lane & 7, byte_off = sub_lane * 4;
    float acc[2][8] = {{0.0f}};

    for (int b = sub_blk; b < num_blocks; b += 8) {
        int32_t w_lo[2], w_hi[2]; float dw[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int gid = row_base + r;
            if (gid < tot) {
                const BlockQ4W64* wm = (gid < rq) ? wq : ((gid < rq + rkv) ? wk : ((gid < rq + 2 * rkv) ? wv : wg));
                int lr = (gid < rq) ? gid : ((gid < rq + rkv) ? gid - rq : ((gid < rq + 2 * rkv) ? gid - rq - rkv : gid - rq - 2 * rkv));
                const BlockQ4W64* blk = wm + static_cast<size_t>(lr) * num_blocks + b;
                dw[r] = __half2float(__ushort_as_half(blk->d_fp16));
                uint32_t pk = *reinterpret_cast<const uint32_t*>(blk->qs + byte_off);
                w_lo[r] = static_cast<int32_t>(((pk & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                w_hi[r] = static_cast<int32_t>((((pk >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            } else { dw[r] = 0.0f; w_lo[r] = 0; w_hi[r] = 0; }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int gm = m_base + m;
            if (gm < batch_size) {
                const BlockQ8W64* xb = X + static_cast<size_t>(gm) * num_blocks + b;
                float dx = __half2float(__ushort_as_half(xb->d_fp16));
                uint2 xpair = *reinterpret_cast<const uint2*>(&xb->qs[sub_lane * 2]);
                int32_t xlo = static_cast<int32_t>(xpair.x), xhi = static_cast<int32_t>(xpair.y);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int32_t isum = __builtin_amdgcn_sdot4(w_lo[r], xlo, 0, false);
                    isum = __builtin_amdgcn_sdot4(w_hi[r], xhi, isum, false);
                    acc[r][m] += (dw[r] * dx) * static_cast<float>(isum);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int gid = row_base + r;
        if (gid < tot) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int gm = m_base + m;
                if (gm < batch_size) {
                    for (int o = 32; o > 0; o >>= 1) acc[r][m] += __shfl_down(acc[r][m], o, 64);
                    if (lane == 0) {
                        if (gid < rq) yq[static_cast<size_t>(gm) * rq + gid] = __float2half(acc[r][m]);
                        else if (gid < rq + rkv) yk[static_cast<size_t>(gm) * rkv + gid - rq] = __float2half(acc[r][m]);
                        else if (gid < rq + 2 * rkv) yv[static_cast<size_t>(gm) * rkv + gid - rq - rkv] = __float2half(acc[r][m]);
                        else yg[static_cast<size_t>(gm) * rg + gid - rq - 2 * rkv] = __float2half(acc[r][m]);
                    }
                }
            }
        }
    }
}


// ============================================================================
// Fast Vectorized __half2 Top-1 Argmax for Speculative Verifier (replaces softcap + Top-16)
// ============================================================================
__global__ void verifier_top1_stage1_kernel(
    const __half* __restrict__ logits, float* __restrict__ part_vals, int* __restrict__ part_ids,
    int vocab_size, int id_offset
) {
    int block_id = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int num_blocks = gridDim.x;
    int stride = num_blocks * blockDim.x;

    const __half2* row2 = reinterpret_cast<const __half2*>(logits + static_cast<size_t>(b) * vocab_size);
    int n2 = vocab_size >> 1;
    float best_v = -1e30f;
    int best_i = 0;

    for (int i = block_id * blockDim.x + tid; i < n2; i += stride) {
        float2 v2 = __half22float2(row2[i]);
        if (v2.x > best_v) { best_v = v2.x; best_i = i * 2; }
        if (v2.y > best_v) { best_v = v2.y; best_i = i * 2 + 1; }
    }

    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s];
            s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_vals[b * num_blocks + block_id] = s_v[0];
        part_ids[b * num_blocks + block_id] = s_i[0] + id_offset;
    }
}

__global__ void verifier_top1_stage2_kernel(
    const float* __restrict__ part_vals, const int* __restrict__ part_ids,
    float* __restrict__ out_val, int* __restrict__ out_id, int total_parts
) {
    int b = blockIdx.y;
    int tid = threadIdx.x;
    // v1.5.1: цикл по i с шагом blockDim.x — поддерживает total_parts > 256
    // (например, 12628 частичных максимумов от gemm_q4_q8_2row_argmax_kernel).
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < total_parts; i += blockDim.x) {
        float v = part_vals[b * total_parts + i];
        if (v > best_v) {
            best_v = v;
            best_i = part_ids[b * total_parts + i];
        }
    }

    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s];
            s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_val[b] = s_v[0];
        out_id[b] = s_i[0];
    }
}

__global__ void dequant_q4_w64_to_f16_kernel(
    const BlockQ4W64* __restrict__ W, __half* __restrict__ out_f16, int total_blocks
) {
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int blk_idx = blockIdx.x * 4 + wave_id;
    if (blk_idx >= total_blocks) return;
    const BlockQ4W64* blk = W + blk_idx;
    float d = __half2float(__ushort_as_half(blk->d_fp16));
    uint8_t byte_val = blk->qs[lane & 31];
    int q = (lane < 32) ? (byte_val & 0x0F) : (byte_val >> 4);
    out_f16[static_cast<size_t>(blk_idx) * 64 + lane] = __float2half(static_cast<float>(q - 8) * d);
}

// Копирует batch_size строк по row_elems элементов: src имеет шаг строк src_row_stride,
// dst — шаг токенов dst_token_stride и фиксированный row_offset внутри каждого токена.
// Используется для снапшота d_x_batch -> d_hidden_snap: D2D hipMemcpyAsync внутри
// захвата HIP Graph возвращает invalid argument на ROCm, а kernel-нода валидна всегда.
__global__ void copy_batch_rows_kernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                       int batch_size, int src_row_stride, int dst_token_stride,
                                       int row_offset, int row_elems) {
    int b = blockIdx.y;
    if (b >= batch_size) return;
    const __half* s = src + static_cast<size_t>(b) * src_row_stride;
    __half* d = dst + static_cast<size_t>(b) * dst_token_stride + row_offset;
    for (int i = threadIdx.x; i < row_elems; i += blockDim.x) {
        d[i] = s[i];
    }
}

} // namespace glimmer



