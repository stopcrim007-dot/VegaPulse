#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include "model_spec.hpp"

namespace glimmer {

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
    __half* __restrict__ next_norm_out, int hidden_size, float eps
) {
    size_t off = static_cast<size_t>(blockIdx.x) * hidden_size;
    branch_out += off;
    residual += off;
    if (next_norm_out) next_norm_out += off;
    __shared__ float s_sum[4];
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;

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
    float inv_rms1 = s_sum[0];

    float sq2 = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float r = __half2float(residual[i]) + __half2float(branch_out[i]) * inv_rms1 * post_weight[i];
        residual[i] = __float2half(r);
        sq2 += r * r;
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
        float exp_diff = expf(max_score - new_max), p = expf(score - new_max);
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
                if (lane_id == 0) y_act[static_cast<size_t>(m_base + m) * rows + row] = __float2half((g[m] / (1.0f + expf(-g[m]))) * u[m]);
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

__global__ void qk_norm_rope_kv_batch_kernel(
    __half* __restrict__ q, __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int n_q_heads, int n_kv_heads, int base_pos, int write_slot_base, int max_slots, float theta, float eps
) {
    int head = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    bool is_q = (head < n_q_heads);
    int h_local = is_q ? head : (head - n_q_heads);
    __half* vec = is_q ? (q + (static_cast<size_t>(b) * n_q_heads + h_local) * 128) : (k + (static_cast<size_t>(b) * n_kv_heads + h_local) * 128);
    const float* nw = is_q ? q_norm : k_norm;
    float v0 = __half2float(vec[lane * 2]), v1 = __half2float(vec[lane * 2 + 1]);
    float ss = v0 * v0 + v1 * v1;
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_down(ss, o, 64);
    float rms = rsqrtf(__shfl(ss, 0, 64) / 128.0f + eps);
    v0 *= rms * nw[lane * 2]; v1 *= rms * nw[lane * 2 + 1];
    float ang = static_cast<float>(base_pos + b) * powf(theta, -static_cast<float>(lane * 2) / 128.0f);
    float cs = cosf(ang), sn = sinf(ang);
    float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
    vec[lane * 2] = __float2half(r0); vec[lane * 2 + 1] = __float2half(r1);
    if (!is_q) {
        int slot = (write_slot_base + b) % max_slots;
        size_t hidx = static_cast<size_t>(slot) * n_kv_heads + h_local, th = static_cast<size_t>(max_slots) * n_kv_heads;
        const __half* vb = v + (static_cast<size_t>(b) * n_kv_heads + h_local) * 128;
        float vv0 = __half2float(vb[lane * 2]), vv1 = __half2float(vb[lane * 2 + 1]);
        float mk = fmaxf(fabsf(r0), fabsf(r1)), mv = fmaxf(fabsf(vv0), fabsf(vv1));
        for (int o = 32; o > 0; o >>= 1) { mk = fmaxf(mk, __shfl_down(mk, o, 64)); mv = fmaxf(mv, __shfl_down(mv, o, 64)); }
        float skv = __shfl(mk, 0, 64) / 127.0f, svv = __shfl(mv, 0, 64) / 127.0f;
        float isk = (skv > 0.0f) ? (1.0f / skv) : 0.0f, isv = (svv > 0.0f) ? (1.0f / svv) : 0.0f;
        char2* kc2 = reinterpret_cast<char2*>(reinterpret_cast<int8_t*>(k_cache) + hidx * 128);
        char2* vc2 = reinterpret_cast<char2*>(reinterpret_cast<int8_t*>(v_cache) + hidx * 128);
        kc2[lane] = make_char2(static_cast<int8_t>(rintf(r0 * isk)), static_cast<int8_t>(rintf(r1 * isk)));
        vc2[lane] = make_char2(static_cast<int8_t>(rintf(vv0 * isv)), static_cast<int8_t>(rintf(vv1 * isv)));
        if (lane == 0) reinterpret_cast<__half2*>(reinterpret_cast<int8_t*>(k_cache) + th * 128)[hidx] = __floats2half2_rn(skv, svv);
    }
}
__global__ void gated_attn_batch_f16_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const __half* __restrict__ gate, __half* __restrict__ out, int n_q_heads, int n_kv_heads, int attn_len_base, int max_slots
) {
    // Вариант A: GQA 16:1 (16 Q-голов на 1 KV-голову), 4 подгруппы по 4 Q-головы
    // gridDim.x = n_kv_heads * (gqa / 4) = 1 * 4 = 4 блока на токен батча
    int gqa = n_q_heads / n_kv_heads;              // 16
    int subgroups_per_kv = gqa / 4;                // 4
    int kv_h = blockIdx.x / subgroups_per_kv;      // 0 (одна KV-голова на шард)
    int sub_g = blockIdx.x % subgroups_per_kv;     // 0..3 (подгруппа Q-голов)
    int q_h_base = kv_h * gqa + sub_g * 4;         // 0, 4, 8, 12
    int b = blockIdx.y, tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    
    // Загрузка Q и Gate для 4 Q-голов подгруппы (lane < 32, 32 * 4 = 128 = HEAD_DIM)
    float q_reg[4][4], gate_reg[4][4];
    float max_s[4], sum_s[4], acc[4][4];
    
    if (lane < 32) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int q_h = q_h_base + g;
            size_t q_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                q_reg[g][i] = __half2float(q[q_off + i]);
                gate_reg[g][i] = __half2float(gate[q_off + i]);
            }
            max_s[g] = -1e30f;
            sum_s[g] = 0.0f;
            acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
        }
    }
    
    float scale = rsqrtf(128.0f);
    int seq_len = attn_len_base + b + 1;
    size_t th = static_cast<size_t>(max_slots) * n_kv_heads;
    const int32_t* kb = reinterpret_cast<const int32_t*>(k_cache);
    const int32_t* vb = reinterpret_cast<const int32_t*>(v_cache);
    const __half2* sc = reinterpret_cast<const __half2*>(reinterpret_cast<const int8_t*>(k_cache) + th * 128);
    
    // Цикл по слотам KV-кэша (8 волн, wave-strided)
    for (int t = wave_id; t < seq_len; t += 8) {
        size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kv_h;
        float2 s2 = __half22float2(sc[hidx]);
        float k_scale = __half2float(s2.x) * scale;
        float v_scale = __half2float(s2.y);
        
        // 32-битная загрузка K (lane < 32, 32 * 4 = 128 элементов)
        int8_t k0, k1, k2, k3;
        if (lane < 32) {
            int32_t k_pack = kb[hidx * 32 + lane];
            k0 = static_cast<int8_t>(k_pack & 0xFF);
            k1 = static_cast<int8_t>((k_pack >> 8) & 0xFF);
            k2 = static_cast<int8_t>((k_pack >> 16) & 0xFF);
            k3 = static_cast<int8_t>((k_pack >> 24) & 0xFF);
        }
        
        // Online Softmax для всех 4 Q-голов
        float w[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (lane < 32) {
                float dot = (q_reg[g][0] * k0 + q_reg[g][1] * k1 + q_reg[g][2] * k2 + q_reg[g][3] * k3) * k_scale;
                // Редукция по 32 потокам
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 32);
                float score = __shfl(dot, 0, 32);
                
                float new_max = fmaxf(max_s[g], score);
                float rescale = expf(max_s[g] - new_max);
                w[g] = expf(score - new_max);
                
                sum_s[g] = sum_s[g] * rescale + w[g];
                max_s[g] = new_max;
                acc[g][0] *= rescale;
                acc[g][1] *= rescale;
                acc[g][2] *= rescale;
                acc[g][3] *= rescale;
            }
        }
        
        // 32-битная загрузка V и накопление для всех 4 Q-голов
        if (lane < 32) {
            int32_t v_pack = vb[hidx * 32 + lane];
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
    
    // Cross-wave редукция по 8 волнам через shared memory
    __shared__ float s_max[4][8], s_sum[4][8];
    __shared__ float s_acc[4][8][128];
    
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
    
    // Первые 4 волны (wave_id = 0..3) объединяют 8 волн и записывают результат
    if (wave_id < 4 && lane < 32) {
        int g = wave_id;  // Q-голова внутри подгруппы
        int q_h = q_h_base + g;
        
        // Online Softmax редукция по 8 волнам
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_max[g][w]);
        
        float ts = 0.0f;
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_sum[g][w] > 0.0f) {
                float c = expf(s_max[g][w] - m_all);
                ts += s_sum[g][w] * c;
                f[0] += s_acc[g][w][lane * 4 + 0] * c;
                f[1] += s_acc[g][w][lane * 4 + 1] * c;
                f[2] += s_acc[g][w][lane * 4 + 2] * c;
                f[3] += s_acc[g][w][lane * 4 + 3] * c;
            }
        }
        
        float inv = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
        
        // Запись результата с gate
        size_t out_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float gate_val = gate_reg[g][i];
            float sigmoid = 1.0f / (1.0f + expf(-gate_val));
            out[out_off + i] = __float2half(f[i] * inv * sigmoid);
        }
    }
}

// ============================================================================
// Split-K Flash-Decoding для Decode (batch_size < 32)
// ============================================================================

// Stage 1: каждый блок обрабатывает свой сплит слотов KV-кэша для 4 Q-голов подгруппы
// gridDim.x = n_kv_heads * (gqa/4) = 4, gridDim.y = batch_size, gridDim.z = num_splits
// blockDim.x = 256 (4 waves по 64 потока)
__global__ void gated_attn_splitk_stage1_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const __half* __restrict__ gate, __half* __restrict__ out, float* __restrict__ split_buf,
    int n_q_heads, int n_kv_heads, int attn_len_base, int max_slots, int num_splits
) {
    int gqa = n_q_heads / n_kv_heads;              // 16
    int subgroups_per_kv = gqa / 4;                // 4
    int kv_h = blockIdx.x / subgroups_per_kv;      // 0
    int sub_g = blockIdx.x % subgroups_per_kv;     // 0..3
    int q_h_base = kv_h * gqa + sub_g * 4;         // 0, 4, 8, 12
    int b = blockIdx.y, split_id = blockIdx.z;
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    
    // Загрузка Q и Gate для 4 Q-голов подгруппы (lane < 32, 32 * 4 = 128 = HEAD_DIM)
    float q_reg[4][4], gate_reg[4][4];
    float max_s[4], sum_s[4], acc[4][4];
    
    if (lane < 32) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int q_h = q_h_base + g;
            size_t q_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                q_reg[g][i] = __half2float(q[q_off + i]);
                gate_reg[g][i] = __half2float(gate[q_off + i]);
            }
            max_s[g] = -1e30f;
            sum_s[g] = 0.0f;
            acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
        }
    }
    
    float scale = rsqrtf(128.0f);
    int seq_len = attn_len_base + b + 1;
    int chunk = (seq_len + num_splits - 1) / num_splits;
    int t_start = split_id * chunk;
    int t_end = min(seq_len, t_start + chunk);
    
    size_t th = static_cast<size_t>(max_slots) * n_kv_heads;
    const int32_t* kb = reinterpret_cast<const int32_t*>(k_cache);
    const int32_t* vb = reinterpret_cast<const int32_t*>(v_cache);
    const __half2* sc = reinterpret_cast<const __half2*>(reinterpret_cast<const int8_t*>(k_cache) + th * 128);
    
    // Цикл по слотам сплита (4 волны, wave-strided)
    for (int t = t_start + wave_id; t < t_end; t += 4) {
        size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kv_h;
        float2 s2 = __half22float2(sc[hidx]);
        float k_scale = __half2float(s2.x) * scale;
        float v_scale = __half2float(s2.y);
        
        // 32-битная загрузка K (lane < 32, 32 * 4 = 128 элементов)
        int8_t k0, k1, k2, k3;
        if (lane < 32) {
            int32_t k_pack = kb[hidx * 32 + lane];
            k0 = static_cast<int8_t>(k_pack & 0xFF);
            k1 = static_cast<int8_t>((k_pack >> 8) & 0xFF);
            k2 = static_cast<int8_t>((k_pack >> 16) & 0xFF);
            k3 = static_cast<int8_t>((k_pack >> 24) & 0xFF);
        }
        
        // Online Softmax для всех 4 Q-голов
        float w[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (lane < 32) {
                float dot = (q_reg[g][0] * k0 + q_reg[g][1] * k1 + q_reg[g][2] * k2 + q_reg[g][3] * k3) * k_scale;
                // Редукция по 32 потокам
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 32);
                float score = __shfl(dot, 0, 32);
                
                float new_max = fmaxf(max_s[g], score);
                float rescale = expf(max_s[g] - new_max);
                w[g] = expf(score - new_max);
                
                sum_s[g] = sum_s[g] * rescale + w[g];
                max_s[g] = new_max;
                acc[g][0] *= rescale;
                acc[g][1] *= rescale;
                acc[g][2] *= rescale;
                acc[g][3] *= rescale;
            }
        }
        
        // 32-битная загрузка V и накопление для всех 4 Q-голов
        if (lane < 32) {
            int32_t v_pack = vb[hidx * 32 + lane];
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
    
    // Cross-wave редукция по 4 волнам через shared memory (8 КБ LDS)
    __shared__ float s_max[4][4], s_sum[4][4];
    __shared__ float s_acc[4][4][128];
    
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
    
    // 4 волны (wave_id = 0..3) объединяют 4 волны и записывают результат
    if (wave_id < 4 && lane < 32) {
        int g = wave_id;  // Q-голова внутри подгруппы
        int q_h = q_h_base + g;
        
        // Online Softmax редукция по 4 волнам
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) m_all = fmaxf(m_all, s_max[g][w]);
        
        float ts = 0.0f;
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_sum[g][w] > 0.0f) {
                float c = expf(s_max[g][w] - m_all);
                ts += s_sum[g][w] * c;
                f[0] += s_acc[g][w][lane * 4 + 0] * c;
                f[1] += s_acc[g][w][lane * 4 + 1] * c;
                f[2] += s_acc[g][w][lane * 4 + 2] * c;
                f[3] += s_acc[g][w][lane * 4 + 3] * c;
            }
        }
        
        if (num_splits == 1) {
            // Прямая запись финального результата
            float inv = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
            size_t out_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gate_val = gate_reg[g][i];
                float sigmoid = 1.0f / (1.0f + expf(-gate_val));
                out[out_off + i] = __float2half(f[i] * inv * sigmoid);
            }
        } else {
            // Запись в split_buf для Stage 2 (reduce)
            // Индекс: ((b * n_q_heads + q_h) * num_splits + split_id) * 130
            // [0..127] = f[0..127], [128] = m_all, [129] = ts
            size_t buf_idx = ((static_cast<size_t>(b) * n_q_heads + q_h) * num_splits + split_id) * 130;
            if (lane == 0) {
                split_buf[buf_idx + 128] = m_all;
                split_buf[buf_idx + 129] = ts;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                split_buf[buf_idx + lane * 4 + i] = f[i];
            }
        }
    }
}

// Stage 2: объединяет результаты всех сплитов через Online Softmax
// gridDim.x = n_q_heads, gridDim.y = batch_size, blockDim.x = 128 (1 поток на элемент d)
__global__ void gated_attn_splitk_reduce_kernel(
    const float* __restrict__ split_buf, const __half* __restrict__ gate, __half* __restrict__ out,
    int n_q_heads, int num_splits
) {
    int q_h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    
    // Online Softmax редукция по num_splits
    float m_all = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        size_t buf_idx = ((static_cast<size_t>(b) * n_q_heads + q_h) * num_splits + s) * 130;
        m_all = fmaxf(m_all, split_buf[buf_idx + 128]);
    }
    
    float ts = 0.0f, acc_d = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        size_t buf_idx = ((static_cast<size_t>(b) * n_q_heads + q_h) * num_splits + s) * 130;
        float m_s = split_buf[buf_idx + 128];
        float sum_s = split_buf[buf_idx + 129];
        float acc_s = split_buf[buf_idx + d];
        
        if (sum_s > 0.0f) {
            float c = expf(m_s - m_all);
            ts += sum_s * c;
            acc_d += acc_s * c;
        }
    }
    
    float inv = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
    size_t out_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + d;
    float gate_val = __half2float(gate[out_off]);
    float sigmoid = 1.0f / (1.0f + expf(-gate_val));
    out[out_off] = __float2half(acc_d * inv * sigmoid);
}

// ============================================================================
// Tiled FlashAttention Prefill (count >= 32)
// ============================================================================

// Каждый блок обрабатывает тайл из 16 токенов Q × 4 Q-головы GQA-подгруппы
// gridDim.x = n_kv_heads * (gqa/4) = 4, gridDim.y = (count + 15) / 16
// blockDim.x = 256 (16 строк × 16 потоков: q_local = tid >> 4, lane16 = tid & 15)
__global__ void gated_attn_prefill_tiled_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const __half* __restrict__ gate, __half* __restrict__ out,
    int n_q_heads, int n_kv_heads, int attn_len_base, int max_slots, int count
) {
    int gqa = n_q_heads / n_kv_heads;
    int subgroups_per_kv = gqa / 4;
    int kv_h = blockIdx.x / subgroups_per_kv;
    int sub_g = blockIdx.x % subgroups_per_kv;
    int q_h_base = kv_h * gqa + sub_g * 4;
    
    int tid = threadIdx.x;
    int q_local = tid >> 4;   // 0..15 (токен в тайле)
    int lane16 = tid & 15;    // 0..15 (каждый поток отвечает за 8 смежных элементов)
    int b = blockIdx.y * 16 + q_local;
    bool active = (b < count);  // все 256 потоков доходим до __syncthreads() на некратных 16 чанках
    
    // Shared memory для тайла KV (8.25 КБ LDS)
    __shared__ int8_t s_k[32][128];
    __shared__ int8_t s_v[32][128];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
    
    // Загрузка Q и Gate для 4 Q-голов (каждый поток загружает свои 8 элементов)
    float q_reg[4][8], gate_reg[4][8];
    float max_s[4], sum_s[4], acc[4][8];
    
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int q_h = q_h_base + g;
        max_s[g] = -1e30f;
        sum_s[g] = 0.0f;
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
        acc[g][4] = acc[g][5] = acc[g][6] = acc[g][7] = 0.0f;
        if (active) {
            size_t q_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + lane16 * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_reg[g][i] = __half2float(q[q_off + i]);
                gate_reg[g][i] = __half2float(gate[q_off + i]);
            }
        }
    }
    
    float scale = rsqrtf(128.0f);
    size_t th = static_cast<size_t>(max_slots) * n_kv_heads;
    const int32_t* kb = reinterpret_cast<const int32_t*>(k_cache);
    const int32_t* vb = reinterpret_cast<const int32_t*>(v_cache);
    const __half2* sc = reinterpret_cast<const __half2*>(reinterpret_cast<const int8_t*>(k_cache) + th * 128);
    
    int max_seq_in_tile = attn_len_base + (blockIdx.y * 16 + 15) + 1;  // максимальный seq_len в тайле
    
    // Внешний цикл по тайлам KV-кэша
    for (int t_tile = 0; t_tile < max_seq_in_tile; t_tile += 32) {
        // Кооперативная загрузка 32 слотов K и V в LDS (256 потоков, по 4 int32_t на поток)
        if (t_tile + tid / 8 < max_seq_in_tile) {
            int t = t_tile + tid / 8;
            int offset = tid % 8;
            size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kv_h;
            
            // Загрузка K (4 int32_t на поток)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t k_pack = kb[hidx * 32 + offset * 4 + i];
                s_k[t % 32][offset * 16 + i * 4 + 0] = static_cast<int8_t>(k_pack & 0xFF);
                s_k[t % 32][offset * 16 + i * 4 + 1] = static_cast<int8_t>((k_pack >> 8) & 0xFF);
                s_k[t % 32][offset * 16 + i * 4 + 2] = static_cast<int8_t>((k_pack >> 16) & 0xFF);
                s_k[t % 32][offset * 16 + i * 4 + 3] = static_cast<int8_t>((k_pack >> 24) & 0xFF);
            }
            
            // Загрузка V (4 int32_t на поток)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t v_pack = vb[hidx * 32 + offset * 4 + i];
                s_v[t % 32][offset * 16 + i * 4 + 0] = static_cast<int8_t>(v_pack & 0xFF);
                s_v[t % 32][offset * 16 + i * 4 + 1] = static_cast<int8_t>((v_pack >> 8) & 0xFF);
                s_v[t % 32][offset * 16 + i * 4 + 2] = static_cast<int8_t>((v_pack >> 16) & 0xFF);
                s_v[t % 32][offset * 16 + i * 4 + 3] = static_cast<int8_t>((v_pack >> 24) & 0xFF);
            }
            
            // Загрузка масштабов
            if (offset == 0) {
                float2 s2 = __half22float2(sc[hidx]);
                s_ks[t % 32] = __half2float(s2.x) * scale;
                s_vs[t % 32] = __half2float(s2.y);
            }
        }
        __syncthreads();
        
        // Внутренний цикл по 32 слотам тайла
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int t = t_tile + j;
            if (t >= max_seq_in_tile) break;
            
            // Каузальная маска: t <= attn_len_base + b
            if (t > attn_len_base + b) continue;
            
            float k_scale = s_ks[j];
            float v_scale = s_vs[j];
            
            // Online Softmax для всех 4 Q-голов
            float w[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                // Частичный dot по своим 8 элементам
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot += q_reg[g][i] * static_cast<float>(s_k[j][lane16 * 8 + i]);
                }
                dot *= k_scale;
                
                // Редукция по 16 потокам
                for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor(dot, o, 16);
                float score = __shfl(dot, 0, 16);
                
                float new_max = fmaxf(max_s[g], score);
                float rescale = expf(max_s[g] - new_max);
                w[g] = expf(score - new_max);
                
                sum_s[g] = sum_s[g] * rescale + w[g];
                max_s[g] = new_max;
                acc[g][0] *= rescale;
                acc[g][1] *= rescale;
                acc[g][2] *= rescale;
                acc[g][3] *= rescale;
                acc[g][4] *= rescale;
                acc[g][5] *= rescale;
                acc[g][6] *= rescale;
                acc[g][7] *= rescale;
            }
            
            // Накопление V для всех 4 Q-голов
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float wv = w[g] * v_scale;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i] += wv * static_cast<float>(s_v[j][lane16 * 8 + i]);
                }
            }
        }
        __syncthreads();
    }
    
    // Запись результата с gate (только активные потоки; все доходили до последнего __syncthreads)
    if (active) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int q_h = q_h_base + g;
            size_t out_off = (static_cast<size_t>(b) * n_q_heads + q_h) * 128 + lane16 * 8;
            float inv = (sum_s[g] > 0.0f) ? (1.0f / sum_s[g]) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float gate_val = gate_reg[g][i];
                float sigmoid = 1.0f / (1.0f + expf(-gate_val));
                out[out_off + i] = __float2half(acc[g][i] * inv * sigmoid);
            }
        }
    }
}

// ============================================================================
// Pointer-варианты для HIP Graph capture: позиции читаются из device-указателей,
// а не захватываются по значению при инстанцировании графа.
// ============================================================================

// qk_norm_rope_kv_batch_kernel, но base_pos/write_slot_base читаются из *d_pos.
// Для Global-слоёв write_slot_base == base_pos (pos < max_slots), для SWA — base_pos % max_slots;
// max_slots всегда степень двойки, поэтому одна формула base_pos & (max_slots - 1) валидна для обоих.
__global__ void qk_norm_rope_kv_batch_ptr_kernel(
    __half* __restrict__ q, __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    const int* __restrict__ d_pos, int n_q_heads, int n_kv_heads, int max_slots, float theta, float eps
) {
    int head = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    int base_pos = *d_pos;
    int write_slot_base = base_pos & (max_slots - 1);
    bool is_q = (head < n_q_heads);
    int h_local = is_q ? head : (head - n_q_heads);
    __half* vec = is_q ? (q + (static_cast<size_t>(b) * n_q_heads + h_local) * 128) : (k + (static_cast<size_t>(b) * n_kv_heads + h_local) * 128);
    const float* nw = is_q ? q_norm : k_norm;
    float v0 = __half2float(vec[lane * 2]), v1 = __half2float(vec[lane * 2 + 1]);
    float ss = v0 * v0 + v1 * v1;
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_down(ss, o, 64);
    float rms = rsqrtf(__shfl(ss, 0, 64) / 128.0f + eps);
    v0 *= rms * nw[lane * 2]; v1 *= rms * nw[lane * 2 + 1];
    float ang = static_cast<float>(base_pos + b) * powf(theta, -static_cast<float>(lane * 2) / 128.0f);
    float cs = cosf(ang), sn = sinf(ang);
    float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
    vec[lane * 2] = __float2half(r0); vec[lane * 2 + 1] = __float2half(r1);
    if (!is_q) {
        int slot = (write_slot_base + b) % max_slots;
        size_t hidx = static_cast<size_t>(slot) * n_kv_heads + h_local, th = static_cast<size_t>(max_slots) * n_kv_heads;
        const __half* vb = v + (static_cast<size_t>(b) * n_kv_heads + h_local) * 128;
        float vv0 = __half2float(vb[lane * 2]), vv1 = __half2float(vb[lane * 2 + 1]);
        float mk = fmaxf(fabsf(r0), fabsf(r1)), mv = fmaxf(fabsf(vv0), fabsf(vv1));
        for (int o = 32; o > 0; o >>= 1) { mk = fmaxf(mk, __shfl_down(mk, o, 64)); mv = fmaxf(mv, __shfl_down(mv, o, 64)); }
        float skv = __shfl(mk, 0, 64) / 127.0f, svv = __shfl(mv, 0, 64) / 127.0f;
        float isk = (skv > 0.0f) ? (1.0f / skv) : 0.0f, isv = (svv > 0.0f) ? (1.0f / svv) : 0.0f;
        char2* kc2 = reinterpret_cast<char2*>(reinterpret_cast<int8_t*>(k_cache) + hidx * 128);
        char2* vc2 = reinterpret_cast<char2*>(reinterpret_cast<int8_t*>(v_cache) + hidx * 128);
        kc2[lane] = make_char2(static_cast<int8_t>(rintf(r0 * isk)), static_cast<int8_t>(rintf(r1 * isk)));
        vc2[lane] = make_char2(static_cast<int8_t>(rintf(vv0 * isv)), static_cast<int8_t>(rintf(vv1 * isv)));
        if (lane == 0) reinterpret_cast<__half2*>(reinterpret_cast<int8_t*>(k_cache) + th * 128)[hidx] = __floats2half2_rn(skv, svv);
    }
}

// gated_attn_batch_f16_kernel, но attn_len_base вычисляется внутри из *d_pos.
// Совпадает с HybridKVCache::get_attn_len(i): global -> cur_seq_len; SWA -> min(cur_seq_len, SWA_WINDOW).
__global__ void gated_attn_batch_f16_ptr_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const __half* __restrict__ gate, __half* __restrict__ out, const int* __restrict__ d_pos,
    int n_q_heads, int n_kv_heads, int max_slots
) {
    int qh = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int cur_pos = *d_pos;
    int attn_len_base = (max_slots == SWA_WINDOW && cur_pos >= SWA_WINDOW) ? SWA_WINDOW : cur_pos;
    int kvh = qh / (n_q_heads / n_kv_heads);
    size_t q_off2 = (static_cast<size_t>(b) * n_q_heads + qh) * 64;
    float2 qf = __half22float2(reinterpret_cast<const __half2*>(q)[q_off2 + lane]);
    float scale = rsqrtf(128.0f), max_s = -1e30f, sum_e = 0.0f, a0 = 0.0f, a1 = 0.0f;
    int seq_len = attn_len_base + b + 1;
    size_t th = static_cast<size_t>(max_slots) * n_kv_heads;
    const char2* kb = reinterpret_cast<const char2*>(k_cache);
    const char2* vb = reinterpret_cast<const char2*>(v_cache);
    const __half2* sc = reinterpret_cast<const __half2*>(reinterpret_cast<const int8_t*>(k_cache) + th * 128);
    for (int t = wave_id; t < seq_len; t += 8) {
        size_t hidx = static_cast<size_t>(t & (max_slots - 1)) * n_kv_heads + kvh;
        float2 s2 = __half22float2(sc[hidx]);
        char2 kc = kb[hidx * 64 + lane], vc = vb[hidx * 64 + lane];
        float dot = (qf.x * kc.x + qf.y * kc.y) * (s2.x * scale);
        for (int o = 32; o > 0; o >>= 1) dot += __shfl_down(dot, o, 64);
        float s = __shfl(dot, 0, 64), nm = fmaxf(max_s, s), ed = expf(max_s - nm), p = expf(s - nm);
        sum_e = sum_e * ed + p; a0 = a0 * ed + p * (vc.x * s2.y); a1 = a1 * ed + p * (vc.y * s2.y); max_s = nm;
    }
    __shared__ float s_max[8], s_sum[8]; __shared__ float2 s_out[8][64];
    if (lane == 0) { s_max[wave_id] = max_s; s_sum[wave_id] = sum_e; }
    s_out[wave_id][lane] = make_float2(a0, a1); __syncthreads();
    if (wave_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_max[w]);
        float ts = 0.0f, f0 = 0.0f, f1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_sum[w] > 0.0f) { float c = expf(s_max[w] - m_all); ts += s_sum[w] * c; f0 += s_out[w][lane].x * c; f1 += s_out[w][lane].y * c; }
        float inv = (ts > 0.0f) ? (1.0f / ts) : 0.0f;
        float2 gf = __half22float2(reinterpret_cast<const __half2*>(gate)[q_off2 + lane]);
        reinterpret_cast<__half2*>(out)[q_off2 + lane] = __floats2half2_rn((f0 * inv) / (1.0f + expf(-gf.x)), (f1 * inv) / (1.0f + expf(-gf.y)));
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
    BlockQ8W64* __restrict__ out_q8, int hidden_size, float eps
) {
    size_t off = static_cast<size_t>(blockIdx.x) * hidden_size;
    branch_out += off;
    residual += off;
    BlockQ8W64* ob = out_q8 + static_cast<size_t>(blockIdx.x) * (hidden_size >> 6);

    __shared__ float s_sum[4];
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;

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
    float inv_rms1 = s_sum[0];

    // Проход 2: residual + branch_out * inv_rms1 * post_weight, затем RMSNorm по результату
    float sq2 = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float r = __half2float(residual[i]) + __half2float(branch_out[i]) * inv_rms1 * post_weight[i];
        residual[i] = __float2half(r);
        sq2 += r * r;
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
    BlockQ8W64* __restrict__ out_q8, int cols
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
    float val = (g / (1.0f + expf(-g))) * u;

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



