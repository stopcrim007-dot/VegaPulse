#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include "model_spec.hpp"

namespace glimmer {

__global__ void dflash_short_conv_f16_kernel(
    const __half* __restrict__ x, const __half* __restrict__ prev_tok,
    const float* __restrict__ conv_w, __half* __restrict__ out, int block_size, int dim
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= dim || t >= block_size) return;
    float x_cur = __half2float(x[t * dim + c]);
    float x_prev = (t > 0) ? __half2float(x[(t - 1) * dim + c]) : (prev_tok ? __half2float(prev_tok[c]) : 0.0f);
    out[t * dim + c] = __float2half(conv_w[c * 2] * x_prev + conv_w[c * 2 + 1] * x_cur);
}

__global__ void dflash_noncausal_attn_f16_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_blk, const __half* __restrict__ v_blk,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    __half* __restrict__ out, int cache_len, int max_slots, int block_size
) {
    int q_head = blockIdx.x, b_pos = blockIdx.y, lane = threadIdx.x;
    if (q_head >= DFLASH_HEADS || b_pos >= block_size) return;
    int kv_head = q_head / (DFLASH_HEADS / DFLASH_KV_HEADS);

    size_t q_off = (static_cast<size_t>(b_pos) * DFLASH_HEADS + q_head) * 128;
    float q0 = __half2float(q[q_off + lane]), q1 = __half2float(q[q_off + lane + 64]), scale = rsqrtf(128.0f);
    float max_score = -1e30f, sum_exp = 0.0f, acc0 = 0.0f, acc1 = 0.0f;

    for (int t = 0; t < cache_len; ++t) {
        size_t kv_off = (static_cast<size_t>(t % max_slots) * DFLASH_KV_HEADS + kv_head) * 128;
        float dot = (q0 * __half2float(k_cache[kv_off + lane]) + q1 * __half2float(k_cache[kv_off + lane + 64])) * scale;
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_down(dot, offset, 64);
        float score = __shfl(dot, 0, 64);
        float new_max = fmaxf(max_score, score), exp_diff = expf(max_score - new_max), p = expf(score - new_max);
        sum_exp = sum_exp * exp_diff + p;
        acc0 = acc0 * exp_diff + p * __half2float(v_cache[kv_off + lane]);
        acc1 = acc1 * exp_diff + p * __half2float(v_cache[kv_off + lane + 64]);
        max_score = new_max;
    }

    for (int j = 0; j < block_size; ++j) {
        size_t kv_off = (static_cast<size_t>(j) * DFLASH_KV_HEADS + kv_head) * 128;
        float dot = (q0 * __half2float(k_blk[kv_off + lane]) + q1 * __half2float(k_blk[kv_off + lane + 64])) * scale;
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_down(dot, offset, 64);
        float score = __shfl(dot, 0, 64);
        float new_max = fmaxf(max_score, score), exp_diff = expf(max_score - new_max), p = expf(score - new_max);
        sum_exp = sum_exp * exp_diff + p;
        acc0 = acc0 * exp_diff + p * __half2float(v_blk[kv_off + lane]);
        acc1 = acc1 * exp_diff + p * __half2float(v_blk[kv_off + lane + 64]);
        max_score = new_max;
    }

    float inv_sum = 1.0f / sum_exp;
    out[q_off + lane] = __float2half(acc0 * inv_sum);
    out[q_off + lane + 64] = __float2half(acc1 * inv_sum);
}

__global__ void dflash_selector_vocab_logits_kernel(
    const __half* __restrict__ h_rank256, const __half* __restrict__ sel_table,
    __half* __restrict__ logits, int vocab_size
) {
    __shared__ float s_h[256];
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) s_h[i] = __half2float(h_rank256[i]);
    __syncthreads();

    int tok_id = blockIdx.x * 4 + (tid >> 6), lane_id = tid & 63;
    if (tok_id >= vocab_size) return;

    const __half* row = sel_table + static_cast<size_t>(tok_id) * 256;
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        int idx = k * 64 + lane_id;
        acc += __half2float(row[idx]) * s_h[idx];
    }
    for (int offset = 32; offset > 0; offset >>= 1) acc += __shfl_down(acc, offset, 64);
    if (lane_id == 0) logits[tok_id] = __float2half(acc);
}

} // namespace glimmer
