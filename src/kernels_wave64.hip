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

    // Обрабатываем батч по 4 токена за проход: всего 4 VGPR аккумулятора (acc0..acc3), 0 LDS!
    for (int m_base = 0; m_base < batch_size; m_base += 4) {
        int m_cnt = batch_size - m_base;
        if (m_cnt > 4) m_cnt = 4;

        const __half* x0 = x + static_cast<size_t>(m_base + 0) * cols;
        const __half* x1 = (m_cnt > 1) ? (x + static_cast<size_t>(m_base + 1) * cols) : x0;
        const __half* x2 = (m_cnt > 2) ? (x + static_cast<size_t>(m_base + 2) * cols) : x0;
        const __half* x3 = (m_cnt > 3) ? (x + static_cast<size_t>(m_base + 3) * cols) : x0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int b = sub_blk; b < num_blocks; b += 8) {
            const BlockQ4W64* blk = row_ptr + b;
            float d = __half2float(__ushort_as_half(blk->d_fp16));
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
            uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);

            int col0 = (b << 6) + byte_off;
            int col1 = col0 + 32;

            float w_lo[4], w_hi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t bv = (packed >> (k * 8)) & 0xFF;
                w_lo[k] = static_cast<float>((bv & 0x0F) - 8);
                w_hi[k] = static_cast<float>(((bv >> 4) & 0x0F) - 8);
            }

            float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col0));
            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col0 + 2));
            float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col1));
            float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col1 + 2));
            acc0 += d * (w_lo[0]*a0.x + w_lo[1]*a0.y + w_lo[2]*b0.x + w_lo[3]*b0.y +
                         w_hi[0]*c0.x + w_hi[1]*c0.y + w_hi[2]*d0.x + w_hi[3]*d0.y);

            if (m_cnt > 1) {
                float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col0));
                float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col0 + 2));
                float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col1));
                float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col1 + 2));
                acc1 += d * (w_lo[0]*a1.x + w_lo[1]*a1.y + w_lo[2]*b1.x + w_lo[3]*b1.y +
                             w_hi[0]*c1.x + w_hi[1]*c1.y + w_hi[2]*d1.x + w_hi[3]*d1.y);
            }
            if (m_cnt > 2) {
                float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col0));
                float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col0 + 2));
                float2 c2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col1));
                float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col1 + 2));
                acc2 += d * (w_lo[0]*a2.x + w_lo[1]*a2.y + w_lo[2]*b2.x + w_lo[3]*b2.y +
                             w_hi[0]*c2.x + w_hi[1]*c2.y + w_hi[2]*d2.x + w_hi[3]*d2.y);
            }
            if (m_cnt > 3) {
                float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col0));
                float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col0 + 2));
                float2 c3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col1));
                float2 d3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col1 + 2));
                acc3 += d * (w_lo[0]*a3.x + w_lo[1]*a3.y + w_lo[2]*b3.x + w_lo[3]*b3.y +
                             w_hi[0]*c3.x + w_hi[1]*c3.y + w_hi[2]*d3.x + w_hi[3]*d3.y);
            }
        }

        for (int offset = 32; offset > 0; offset >>= 1) {
            acc0 += __shfl_down(acc0, offset, 64);
            if (m_cnt > 1) acc1 += __shfl_down(acc1, offset, 64);
            if (m_cnt > 2) acc2 += __shfl_down(acc2, offset, 64);
            if (m_cnt > 3) acc3 += __shfl_down(acc3, offset, 64);
        }

        if (lane_id == 0) {
            y[static_cast<size_t>(m_base + 0) * rows + row] = __float2half(acc0);
            if (m_cnt > 1) y[static_cast<size_t>(m_base + 1) * rows + row] = __float2half(acc1);
            if (m_cnt > 2) y[static_cast<size_t>(m_base + 2) * rows + row] = __float2half(acc2);
            if (m_cnt > 3) y[static_cast<size_t>(m_base + 3) * rows + row] = __float2half(acc3);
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

    for (int m_base = 0; m_base < batch_size; m_base += 4) {
        int m_cnt = min(4, batch_size - m_base);
        const __half* x0 = x + static_cast<size_t>(m_base + 0) * cols;
        const __half* x1 = (m_cnt > 1) ? (x + static_cast<size_t>(m_base + 1) * cols) : x0;
        const __half* x2 = (m_cnt > 2) ? (x + static_cast<size_t>(m_base + 2) * cols) : x0;
        const __half* x3 = (m_cnt > 3) ? (x + static_cast<size_t>(m_base + 3) * cols) : x0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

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
            float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col0));
            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col0 + 2));
            float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col1));
            float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col1 + 2));
            acc0 += d * (w_lo[0]*a0.x + w_lo[1]*a0.y + w_lo[2]*b0.x + w_lo[3]*b0.y + w_hi[0]*c0.x + w_hi[1]*c0.y + w_hi[2]*d0.x + w_hi[3]*d0.y);
            if (m_cnt > 1) {
                float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col0));
                float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col0 + 2));
                float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col1));
                float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col1 + 2));
                acc1 += d * (w_lo[0]*a1.x + w_lo[1]*a1.y + w_lo[2]*b1.x + w_lo[3]*b1.y + w_hi[0]*c1.x + w_hi[1]*c1.y + w_hi[2]*d1.x + w_hi[3]*d1.y);
            }
            if (m_cnt > 2) {
                float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col0));
                float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col0 + 2));
                float2 c2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col1));
                float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col1 + 2));
                acc2 += d * (w_lo[0]*a2.x + w_lo[1]*a2.y + w_lo[2]*b2.x + w_lo[3]*b2.y + w_hi[0]*c2.x + w_hi[1]*c2.y + w_hi[2]*d2.x + w_hi[3]*d2.y);
            }
            if (m_cnt > 3) {
                float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col0));
                float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col0 + 2));
                float2 c3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col1));
                float2 d3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col1 + 2));
                acc3 += d * (w_lo[0]*a3.x + w_lo[1]*a3.y + w_lo[2]*b3.x + w_lo[3]*b3.y + w_hi[0]*c3.x + w_hi[1]*c3.y + w_hi[2]*d3.x + w_hi[3]*d3.y);
            }
        }
        for (int o = 32; o > 0; o >>= 1) {
            acc0 += __shfl_down(acc0, o, 64);
            if (m_cnt > 1) acc1 += __shfl_down(acc1, o, 64);
            if (m_cnt > 2) acc2 += __shfl_down(acc2, o, 64);
            if (m_cnt > 3) acc3 += __shfl_down(acc3, o, 64);
        }
        if (lane_id == 0) {
            y_mat[static_cast<size_t>(m_base + 0) * mat_rows + local_row] = __float2half(acc0);
            if (m_cnt > 1) y_mat[static_cast<size_t>(m_base + 1) * mat_rows + local_row] = __float2half(acc1);
            if (m_cnt > 2) y_mat[static_cast<size_t>(m_base + 2) * mat_rows + local_row] = __float2half(acc2);
            if (m_cnt > 3) y_mat[static_cast<size_t>(m_base + 3) * mat_rows + local_row] = __float2half(acc3);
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

    for (int m_base = 0; m_base < batch_size; m_base += 4) {
        int m_cnt = min(4, batch_size - m_base);
        const __half* x0 = x + static_cast<size_t>(m_base + 0) * cols;
        const __half* x1 = (m_cnt > 1) ? (x + static_cast<size_t>(m_base + 1) * cols) : x0;
        const __half* x2 = (m_cnt > 2) ? (x + static_cast<size_t>(m_base + 2) * cols) : x0;
        const __half* x3 = (m_cnt > 3) ? (x + static_cast<size_t>(m_base + 3) * cols) : x0;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (int b = sub_blk; b < num_blocks; b += 8) {
            int col0 = (b << 6) + byte_off, col1 = col0 + 32;
            float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col0));
            float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col0 + 2));
            float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col1));
            float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(x0 + col1 + 2));
            float2 a1, b1, c1, d1, a2, b2, c2, d2, a3, b3, c3, d3;
            if (m_cnt > 1) { a1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col0)); b1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col0 + 2)); c1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col1)); d1 = __half22float2(*reinterpret_cast<const __half2*>(x1 + col1 + 2)); }
            if (m_cnt > 2) { a2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col0)); b2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col0 + 2)); c2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col1)); d2 = __half22float2(*reinterpret_cast<const __half2*>(x2 + col1 + 2)); }
            if (m_cnt > 3) { a3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col0)); b3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col0 + 2)); c3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col1)); d3 = __half22float2(*reinterpret_cast<const __half2*>(x3 + col1 + 2)); }

            for (int side = 0; side < 2; ++side) {
                const BlockQ4W64* blk = (side == 0) ? (g_ptr + b) : (u_ptr + b);
                float d = __half2float(__ushort_as_half(blk->d_fp16));
                const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs + byte_off);
                uint32_t packed = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
                float w_lo[4], w_hi[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint8_t bv = (packed >> (k * 8)) & 0xFF;
                    w_lo[k] = static_cast<float>((bv & 0x0F) - 8);
                    w_hi[k] = static_cast<float>(((bv >> 4) & 0x0F) - 8);
                }
                float s0 = d * (w_lo[0]*a0.x + w_lo[1]*a0.y + w_lo[2]*b0.x + w_lo[3]*b0.y + w_hi[0]*c0.x + w_hi[1]*c0.y + w_hi[2]*d0.x + w_hi[3]*d0.y);
                float s1 = (m_cnt > 1) ? d * (w_lo[0]*a1.x + w_lo[1]*a1.y + w_lo[2]*b1.x + w_lo[3]*b1.y + w_hi[0]*c1.x + w_hi[1]*c1.y + w_hi[2]*d1.x + w_hi[3]*d1.y) : 0.0f;
                float s2 = (m_cnt > 2) ? d * (w_lo[0]*a2.x + w_lo[1]*a2.y + w_lo[2]*b2.x + w_lo[3]*b2.y + w_hi[0]*c2.x + w_hi[1]*c2.y + w_hi[2]*d2.x + w_hi[3]*d2.y) : 0.0f;
                float s3 = (m_cnt > 3) ? d * (w_lo[0]*a3.x + w_lo[1]*a3.y + w_lo[2]*b3.x + w_lo[3]*b3.y + w_hi[0]*c3.x + w_hi[1]*c3.y + w_hi[2]*d3.x + w_hi[3]*d3.y) : 0.0f;
                if (side == 0) { g0 += s0; g1 += s1; g2 += s2; g3 += s3; }
                else           { u0 += s0; u1 += s1; u2 += s2; u3 += s3; }
            }
        }
        for (int o = 32; o > 0; o >>= 1) {
            g0 += __shfl_down(g0, o, 64); u0 += __shfl_down(u0, o, 64);
            if (m_cnt > 1) { g1 += __shfl_down(g1, o, 64); u1 += __shfl_down(u1, o, 64); }
            if (m_cnt > 2) { g2 += __shfl_down(g2, o, 64); u2 += __shfl_down(u2, o, 64); }
            if (m_cnt > 3) { g3 += __shfl_down(g3, o, 64); u3 += __shfl_down(u3, o, 64); }
        }
        if (lane_id == 0) {
            y_act[static_cast<size_t>(m_base + 0) * rows + row] = __float2half((g0 / (1.0f + expf(-g0))) * u0);
            if (m_cnt > 1) y_act[static_cast<size_t>(m_base + 1) * rows + row] = __float2half((g1 / (1.0f + expf(-g1))) * u1);
            if (m_cnt > 2) y_act[static_cast<size_t>(m_base + 2) * rows + row] = __float2half((g2 / (1.0f + expf(-g2))) * u2);
            if (m_cnt > 3) y_act[static_cast<size_t>(m_base + 3) * rows + row] = __float2half((g3 / (1.0f + expf(-g3))) * u3);
        }
    }
}

} // namespace glimmer
