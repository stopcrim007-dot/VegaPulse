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
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
        uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);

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
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
        uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);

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
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
            uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
            int col0 = (b << 6) + byte_off, col1 = col0 + 32;

            float w_lo[4], w_hi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t bv = (packed >> (k * 8)) & 0xFF;
                w_lo[k] = static_cast<float>((bv & 0x0F) - 8);
                w_hi[k] = static_cast<float>(((bv >> 4) & 0x0F) - 8);
            }

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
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
        for (int m = 0; m < 8; ++m) {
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
        size_t kv_off = (static_cast<size_t>(t % max_slots) * num_kv_heads + kv_head) * 128;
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
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
            uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
            int col0 = (b << 6) + byte_off, col1 = col0 + 32;
            float w_lo[4], w_hi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t bv = (packed >> (k * 8)) & 0xFF;
                w_lo[k] = static_cast<float>((bv & 0x0F) - 8);
                w_hi[k] = static_cast<float>(((bv >> 4) & 0x0F) - 8);
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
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
        for (int m = 0; m < 8; ++m) {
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
            const uint16_t* qg16 = reinterpret_cast<const uint16_t*>(blkg->qs + byte_off);
            uint32_t pg = static_cast<uint32_t>(qg16[0]) | (static_cast<uint32_t>(qg16[1]) << 16);

            const BlockQ4W64* blku = u_ptr + b;
            float du = __half2float(__ushort_as_half(blku->d_fp16));
            const uint16_t* qu16 = reinterpret_cast<const uint16_t*>(blku->qs + byte_off);
            uint32_t pu = static_cast<uint32_t>(qu16[0]) | (static_cast<uint32_t>(qu16[1]) << 16);

            float wg_lo[4], wg_hi[4], wu_lo[4], wu_hi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t bg = (pg >> (k * 8)) & 0xFF;
                uint8_t bu = (pu >> (k * 8)) & 0xFF;
                wg_lo[k] = static_cast<float>((bg & 0x0F) - 8); wg_hi[k] = static_cast<float>(((bg >> 4) & 0x0F) - 8);
                wu_lo[k] = static_cast<float>((bu & 0x0F) - 8); wu_hi[k] = static_cast<float>(((bu >> 4) & 0x0F) - 8);
            }

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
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
        for (int m = 0; m < 8; ++m) {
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
        dst->qs[lane >> 2] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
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
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
            uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);

            // Беззаёмная распаковка 8 нибблов в два signed int8x4
            int32_t w_lo = static_cast<int32_t>(((packed & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t w_hi = static_cast<int32_t>((((packed >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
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
        for (int m = 0; m < 8; ++m) {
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
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
            uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);

            int32_t w_lo = static_cast<int32_t>(((packed & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t w_hi = static_cast<int32_t>((((packed >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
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
        for (int m = 0; m < 8; ++m) {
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
            const uint16_t* qg16 = reinterpret_cast<const uint16_t*>(blkg->qs + byte_off);
            uint32_t pg = static_cast<uint32_t>(qg16[0]) | (static_cast<uint32_t>(qg16[1]) << 16);
            int32_t wg_lo = static_cast<int32_t>(((pg & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t wg_hi = static_cast<int32_t>((((pg >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            const BlockQ4W64* blku = u_ptr + b;
            float du = __half2float(__ushort_as_half(blku->d_fp16));
            const uint16_t* qu16 = reinterpret_cast<const uint16_t*>(blku->qs + byte_off);
            uint32_t pu = static_cast<uint32_t>(qu16[0]) | (static_cast<uint32_t>(qu16[1]) << 16);
            int32_t wu_lo = static_cast<int32_t>(((pu & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
            int32_t wu_hi = static_cast<int32_t>((((pu >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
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
        for (int m = 0; m < 8; ++m) {
            if (m < m_cnt) {
                for (int o = 32; o > 0; o >>= 1) { g[m] += __shfl_down(g[m], o, 64); u[m] += __shfl_down(u[m], o, 64); }
                if (lane_id == 0) y_act[static_cast<size_t>(m_base + m) * rows + row] = __float2half((g[m] / (1.0f + expf(-g[m]))) * u[m]);
            }
        }
    }
}

} // namespace glimmer
