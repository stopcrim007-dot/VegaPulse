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

    float acc[16];
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    int byte_idx = lane_id & 31;
    for (int b = 0; b < num_blocks; ++b) {
        const BlockQ4W64* blk = row_ptr + b;
        float d = __half2float(__ushort_as_half(blk->d_fp16));
        uint8_t packed = blk->qs[byte_idx];
        int q_val = (lane_id < 32) ? ((packed & 0x0F) - 8) : (((packed >> 4) & 0x0F) - 8);
        float w_val = d * static_cast<float>(q_val);

        int col_idx = (b << 6) + lane_id;
        for (int m = 0; m < batch_size; ++m) {
            acc[m] += w_val * __half2float(x[m * cols + col_idx]);
        }
    }

    for (int m = 0; m < batch_size; ++m) {
        float val = acc[m];
        for (int offset = 32; offset > 0; offset >>= 1) {
            val += __shfl_down(val, offset, 64);
        }
        if (lane_id == 0) y[m * rows + row] = __float2half(val);
    }
}

__global__ void rmsnorm_f16_kernel(
    const __half* __restrict__ x, const float* __restrict__ weight,
    __half* __restrict__ out, int hidden_size, float eps
) {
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

} // namespace glimmer
