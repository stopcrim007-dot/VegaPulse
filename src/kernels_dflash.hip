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

    size_t q_off2 = (static_cast<size_t>(b_pos) * DFLASH_HEADS + q_head) * 64;
    float2 qf = __half22float2(reinterpret_cast<const __half2*>(q)[q_off2 + lane]);
    float scale = rsqrtf(128.0f), max_score = -1e30f, sum_exp = 0.0f, acc0 = 0.0f, acc1 = 0.0f;

    const __half2* kc2 = reinterpret_cast<const __half2*>(k_cache);
    const __half2* vc2 = reinterpret_cast<const __half2*>(v_cache);
    int t_start = (cache_len > max_slots) ? (cache_len - max_slots) : 0;

    for (int t = t_start; t < cache_len; ++t) {
        size_t kv_off2 = (static_cast<size_t>(t % max_slots) * DFLASH_KV_HEADS + kv_head) * 64;
        float2 kf = __half22float2(kc2[kv_off2 + lane]);
        float dot = (qf.x * kf.x + qf.y * kf.y) * scale;
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_down(dot, offset, 64);
        float score = __shfl(dot, 0, 64);
        float new_max = fmaxf(max_score, score), exp_diff = expf(max_score - new_max), p = expf(score - new_max);
        float2 vf = __half22float2(vc2[kv_off2 + lane]);
        sum_exp = sum_exp * exp_diff + p;
        acc0 = acc0 * exp_diff + p * vf.x;
        acc1 = acc1 * exp_diff + p * vf.y;
        max_score = new_max;
    }

    const __half2* kb2 = reinterpret_cast<const __half2*>(k_blk);
    const __half2* vb2 = reinterpret_cast<const __half2*>(v_blk);
    for (int j = 0; j < block_size; ++j) {
        size_t kv_off2 = (static_cast<size_t>(j) * DFLASH_KV_HEADS + kv_head) * 64;
        float2 kf = __half22float2(kb2[kv_off2 + lane]);
        float dot = (qf.x * kf.x + qf.y * kf.y) * scale;
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_down(dot, offset, 64);
        float score = __shfl(dot, 0, 64);
        float new_max = fmaxf(max_score, score), exp_diff = expf(max_score - new_max), p = expf(score - new_max);
        float2 vf = __half22float2(vb2[kv_off2 + lane]);
        sum_exp = sum_exp * exp_diff + p;
        acc0 = acc0 * exp_diff + p * vf.x;
        acc1 = acc1 * exp_diff + p * vf.y;
        max_score = new_max;
    }

    float inv_sum = 1.0f / sum_exp;
    reinterpret_cast<__half2*>(out)[q_off2 + lane] = __floats2half2_rn(acc0 * inv_sum, acc1 * inv_sum);
}

// Non-causal attention ptr-вариант: cache_len читается из d_pos_info[1] (для HIP Graph capture)
__global__ void dflash_noncausal_attn_f16_ptr_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_blk, const __half* __restrict__ v_blk,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    __half* __restrict__ out, const int* __restrict__ d_pos_info, int max_slots, int block_size
) {
    int cache_len = d_pos_info[1];
    int q_head = blockIdx.x, b_pos = blockIdx.y, lane = threadIdx.x;
    if (q_head >= DFLASH_HEADS || b_pos >= block_size) return;
    int kv_head = q_head / (DFLASH_HEADS / DFLASH_KV_HEADS);

    size_t q_off2 = (static_cast<size_t>(b_pos) * DFLASH_HEADS + q_head) * 64;
    float2 qf = __half22float2(reinterpret_cast<const __half2*>(q)[q_off2 + lane]);
    float scale = rsqrtf(128.0f), max_score = -1e30f, sum_exp = 0.0f, acc0 = 0.0f, acc1 = 0.0f;

    const __half2* kc2 = reinterpret_cast<const __half2*>(k_cache);
    const __half2* vc2 = reinterpret_cast<const __half2*>(v_cache);
    int t_start = (cache_len > max_slots) ? (cache_len - max_slots) : 0;

    for (int t = t_start; t < cache_len; ++t) {
        size_t kv_off2 = (static_cast<size_t>(t % max_slots) * DFLASH_KV_HEADS + kv_head) * 64;
        float2 kf = __half22float2(kc2[kv_off2 + lane]);
        float dot = (qf.x * kf.x + qf.y * kf.y) * scale;
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_down(dot, offset, 64);
        float score = __shfl(dot, 0, 64);
        float new_max = fmaxf(max_score, score), exp_diff = expf(max_score - new_max), p = expf(score - new_max);
        float2 vf = __half22float2(vc2[kv_off2 + lane]);
        sum_exp = sum_exp * exp_diff + p;
        acc0 = acc0 * exp_diff + p * vf.x;
        acc1 = acc1 * exp_diff + p * vf.y;
        max_score = new_max;
    }

    const __half2* kb2 = reinterpret_cast<const __half2*>(k_blk);
    const __half2* vb2 = reinterpret_cast<const __half2*>(v_blk);
    for (int j = 0; j < block_size; ++j) {
        size_t kv_off2 = (static_cast<size_t>(j) * DFLASH_KV_HEADS + kv_head) * 64;
        float2 kf = __half22float2(kb2[kv_off2 + lane]);
        float dot = (qf.x * kf.x + qf.y * kf.y) * scale;
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_down(dot, offset, 64);
        float score = __shfl(dot, 0, 64);
        float new_max = fmaxf(max_score, score), exp_diff = expf(max_score - new_max), p = expf(score - new_max);
        float2 vf = __half22float2(vb2[kv_off2 + lane]);
        sum_exp = sum_exp * exp_diff + p;
        acc0 = acc0 * exp_diff + p * vf.x;
        acc1 = acc1 * exp_diff + p * vf.y;
        max_score = new_max;
    }

    float inv_sum = 1.0f / sum_exp;
    reinterpret_cast<__half2*>(out)[q_off2 + lane] = __floats2half2_rn(acc0 * inv_sum, acc1 * inv_sum);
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

// ============================================================================
// Вспомогательные ядра для DFlashDrafter (Этап 4)
// ============================================================================

// Per-head RMSNorm для Q [n_q_heads*head_dim] и K [n_k_heads*head_dim].
// Каждая голова нормируется по своим head_dim элементам со своим norm-весом.
__global__ void dflash_qk_norm_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    int n_q_heads, int n_k_heads, int head_dim, float eps
) {
    int b = blockIdx.y;
    int head = blockIdx.x;
    int lane = threadIdx.x;
    bool is_q = (head < n_q_heads);
    __half* ptr = is_q ? (q + static_cast<size_t>(b) * n_q_heads * head_dim)
                       : (k + static_cast<size_t>(b) * n_k_heads * head_dim);
    const float* norm = is_q ? q_norm : k_norm;
    int h = is_q ? head : (head - n_q_heads);
    int off = h * head_dim;

    // sum of squares по head_dim (wave64 reduction)
    float acc = 0.0f;
    for (int i = lane; i < head_dim; i += 64) {
        float v = __half2float(ptr[off + i]);
        acc += v * v;
    }
    for (int o = 32; o > 0; o >>= 1) acc += __shfl_down(acc, o, 64);
    float rms = rsqrtf(acc / head_dim + eps);
    __shared__ float s_rms;
    if (lane == 0) s_rms = rms;
    __syncthreads();
    rms = s_rms;

    for (int i = lane; i < head_dim; i += 64) {
        float v = __half2float(ptr[off + i]);
        ptr[off + i] = __float2half(v * rms * (norm ? norm[i] : 1.0f));
    }
}

// out[i] += residual[i]
__global__ void dflash_residual_add_kernel(__half* __restrict__ out, const __half* __restrict__ residual, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(__half2float(out[i]) + __half2float(residual[i]));
}

// F16 GEMV: y[rows] = W[rows, cols] @ x[cols]  (W хранится row-major, FP16)
// Используется для selector_hidden [256, 6656].
__global__ void dflash_f16_gemv_kernel(
    const __half* __restrict__ w, const __half* __restrict__ x,
    __half* __restrict__ y, int rows, int cols, int batch_size = 1
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= rows) return;
    const __half2* w2 = reinterpret_cast<const __half2*>(w + static_cast<size_t>(row) * cols);
    int cols2 = cols >> 1;

    float acc[16] = {0.0f};
    for (int c = lane; c < cols2; c += 64) {
        float2 wv = __half22float2(w2[c]);
        #pragma unroll
        for (int b = 0; b < batch_size; ++b) {
                const __half2* x2 = reinterpret_cast<const __half2*>(x + static_cast<size_t>(b) * cols);
                float2 xv = __half22float2(x2[c]);
                acc[b] += wv.x * xv.x + wv.y * xv.y;
        }
    }
    for (int b = 0; b < batch_size; ++b) {
            for (int o = 32; o > 0; o >>= 1) acc[b] += __shfl_down(acc[b], o, 64);
            if (lane == 0) y[static_cast<size_t>(b) * rows + row] = __float2half(acc[b]);
    }
}

// Dynamic grouped short-conv (k=2, groups=16) для DFlash2.
// out[t, c] = sum_{tap=0..1} (base[c, tap, side] + dyn[t, group(c), tap, side]) * x[t - tap, c]
// где group(c) = c / 16, x[-1] = 0 (left padding).
__global__ void dflash_dyn_conv_f16_kernel(
    const __half* __restrict__ x,           // [block_size, dim]
    const __half* __restrict__ prev_tok,    // [dim] (опционально, для t=0)
    const float* __restrict__ base,         // [2, dim*2] (side0 | side1), внутри [dim, 2]
    const __half* __restrict__ dyn,         // [block_size, 1664] = [block_size, groups*kernel*2]
    __half* __restrict__ out,               // [block_size, dim]
    int dim, int block_size, int side, int use_prev
) {
    int t = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= block_size || c >= dim) return;

    int group = c / 16;  // conv_group_size = 16
    float result = 0.0f;

    // В GGUF fastest-varying dim стоит первой: base[side][tap][c], dyn[t][side][tap][group]
    float x_cur = __half2float(x[t * dim + c]);
    int base_off0 = (side * 2 + 0) * dim + c;
    int dyn_off0  = t * 1664 + (side * 2 + 0) * 416 + group;
    result += (base[base_off0] + __half2float(dyn[dyn_off0])) * x_cur;

    if (t > 0) {
        float x_prev = __half2float(x[(t - 1) * dim + c]);
        int base_off1 = (side * 2 + 1) * dim + c;
        int dyn_off1  = t * 1664 + (side * 2 + 1) * 416 + group;
        result += (base[base_off1] + __half2float(dyn[dyn_off1])) * x_prev;
    }

    out[t * dim + c] = __float2half(fminf(fmaxf(result, -65000.0f), 65000.0f));
}

// RoPE для одного заголовка (позиция pos, theta)
__global__ void dflash_rope_kernel(__half* __restrict__ vec, int pos, float theta) {
    int b = blockIdx.y;
    int head = blockIdx.x;
    int num_heads = gridDim.x;
    int lane = threadIdx.x;
    if (lane >= 64) return;

    size_t off = (static_cast<size_t>(b) * num_heads + head) * 128;
    int i0 = lane * 2, i1 = i0 + 1;
    float v0 = __half2float(vec[off + i0]);
    float v1 = __half2float(vec[off + i1]);

    // v3.3.0: Hybrid float/double RoPE — быстрый float-путь для pos < 32768
    // (сохраняет скорость драфтера), точный double+remainder для pos >= 32768
    // (устраняет потерю точности фазы в FP32 на 64K-128K).
    int rope_pos = pos + b;
    float angle;
    if (rope_pos < 32768) {
        angle = static_cast<float>(rope_pos) * powf(theta, -static_cast<float>(lane * 2) / 128.0f);
    } else {
        double inv_freq = pow(static_cast<double>(theta), -static_cast<double>(lane * 2) / 128.0);
        double ang_d = remainder(static_cast<double>(rope_pos) * inv_freq, 6.283185307179586);
        angle = static_cast<float>(ang_d);
    }
    float cos_a = cosf(angle), sin_a = sinf(angle);

    vec[off + i0] = __float2half(v0 * cos_a - v1 * sin_a);
    vec[off + i1] = __float2half(v1 * cos_a + v0 * sin_a);
}

// RoPE ptr-вариант: позиция читается из d_pos_info[0] (для HIP Graph capture)
__global__ void dflash_rope_ptr_kernel(__half* __restrict__ vec, const int* __restrict__ d_pos_info, float theta) {
    int pos = d_pos_info[0];
    int b = blockIdx.y;
    int head = blockIdx.x;
    int num_heads = gridDim.x;
    int lane = threadIdx.x;
    if (lane >= 64) return;

    size_t off = (static_cast<size_t>(b) * num_heads + head) * 128;
    int i0 = lane * 2, i1 = i0 + 1;
    float v0 = __half2float(vec[off + i0]);
    float v1 = __half2float(vec[off + i1]);

    // v3.3.0: Hybrid float/double RoPE — быстрый float-путь для pos < 32768
    // (сохраняет скорость драфтера), точный double+remainder для pos >= 32768
    // (устраняет потерю точности фазы в FP32 на 64K-128K).
    int rope_pos = pos + b;
    float angle;
    if (rope_pos < 32768) {
        angle = static_cast<float>(rope_pos) * powf(theta, -static_cast<float>(lane * 2) / 128.0f);
    } else {
        double inv_freq = pow(static_cast<double>(theta), -static_cast<double>(lane * 2) / 128.0);
        double ang_d = remainder(static_cast<double>(rope_pos) * inv_freq, 6.283185307179586);
        angle = static_cast<float>(ang_d);
    }
    float cos_a = cosf(angle), sin_a = sinf(angle);

    vec[off + i0] = __float2half(v0 * cos_a - v1 * sin_a);
    vec[off + i1] = __float2half(v1 * cos_a + v0 * sin_a);
}

// v1.5.1: RoPE для 1 токена (b = 0), позиция из d_pos_info[0] — для HIP Graph
// encode_inject_dev (замена hipMemcpyAsync с динамическим pos).
__global__ void dflash_rope_single_ptr_kernel(__half* __restrict__ vec, const int* __restrict__ d_pos_info, float theta) {
    int pos = d_pos_info[0];
    int head = blockIdx.x;
    int num_heads = gridDim.x;
    int lane = threadIdx.x;
    if (lane >= 64) return;

    size_t off = static_cast<size_t>(head) * 128;  // b = 0
    int i0 = lane * 2, i1 = i0 + 1;
    float v0 = __half2float(vec[off + i0]);
    float v1 = __half2float(vec[off + i1]);

    // v3.3.0: Hybrid float/double RoPE (см. dflash_rope_kernel).
    int rope_pos = pos;
    float angle;
    if (rope_pos < 32768) {
        angle = static_cast<float>(rope_pos) * powf(theta, -static_cast<float>(lane * 2) / 128.0f);
    } else {
        double inv_freq = pow(static_cast<double>(theta), -static_cast<double>(lane * 2) / 128.0);
        double ang_d = remainder(static_cast<double>(rope_pos) * inv_freq, 6.283185307179586);
        angle = static_cast<float>(ang_d);
    }
    float cos_a = cosf(angle), sin_a = sinf(angle);

    vec[off + i0] = __float2half(v0 * cos_a - v1 * sin_a);
    vec[off + i1] = __float2half(v1 * cos_a + v0 * sin_a);
}

// v1.5.1: запись K/V в KV-кэш драфтера с чтением слота с устройства
// (slot = d_pos_info[0] & (max_slots - 1)) — замена hipMemcpyAsync с
// динамическим смещением; k_cache/v_cache уже смещены на слой (layer_stride).
__global__ void dflash_kv_write_ptr_kernel(
    const __half* __restrict__ k_in, const __half* __restrict__ v_in,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    const int* __restrict__ d_pos_info, int max_slots
) {
    int slot = d_pos_info[0] & (max_slots - 1);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = DFLASH_KV_HEADS * HEAD_DIM;
    if (idx >= total) return;
    size_t off = static_cast<size_t>(slot) * total + idx;
    k_cache[off] = k_in[idx];
    v_cache[off] = v_in[idx];
}

// Top-k из unary logits (упрощённая версия для selector)
// logits [vocab_size] -> top_k indices и values
__global__ void dflash_topk_unary_kernel(
    const __half* __restrict__ logits, int* __restrict__ indices,
    float* __restrict__ values, int vocab_size, int top_k
) {
    // Упрощённая версия: просто argmax (для теста)
    // Voll implementation: partial sort или heap
    int tid = threadIdx.x;
    if (tid == 0) {
        int best_id = 0;
        float best_val = -1e30f;
        for (int v = 0; v < vocab_size; ++v) {
            float val = __half2float(logits[v]);
            if (val > best_val) { best_val = val; best_id = v; }
        }
        indices[0] = best_id;
        values[0] = best_val;
    }
}


// ============================================================================
// Двухэтапный параллельный GPU Top-16 по шарду словаря (101024 токена)
// ============================================================================
__global__ void dflash_shard_topk16_stage1_kernel(
    const __half* __restrict__ logits,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_ids,
    int shard_vocab, int shard_offset
) {
    int b = blockIdx.y;
    int chunk = blockIdx.x;
    int num_chunks = gridDim.x;
    int tid = threadIdx.x;

    const __half* row = logits + static_cast<size_t>(b) * shard_vocab;
    int chunk_size = (shard_vocab + num_chunks - 1) / num_chunks;
    int start = chunk * chunk_size;
    int end = min(shard_vocab, start + chunk_size);

    float l_val[16];
    int l_id[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { l_val[k] = -1e30f; l_id[k] = shard_offset; }

    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        float v = __half2float(row[idx]);
        if (v > l_val[15]) {
            int pos = 15;
            while (pos > 0 && v > l_val[pos - 1]) {
                l_val[pos] = l_val[pos - 1];
                l_id[pos] = l_id[pos - 1];
                pos--;
            }
            l_val[pos] = v;
            l_id[pos] = shard_offset + idx;
        }
    }

    __shared__ float s_val[256 * 16];
    __shared__ int s_id[256 * 16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        s_val[tid * 16 + k] = l_val[k];
        s_id[tid * 16 + k] = l_id[k];
    }
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float m_val[16];
            int m_id[16];
            int i = 0, j = 0;
            for (int k = 0; k < 16; ++k) {
                float va = s_val[tid * 16 + i];
                float vb = s_val[(tid + stride) * 16 + j];
                if (va >= vb) {
                    m_val[k] = va; m_id[k] = s_id[tid * 16 + i]; i++;
                } else {
                    m_val[k] = vb; m_id[k] = s_id[(tid + stride) * 16 + j]; j++;
                }
            }
            for (int k = 0; k < 16; ++k) {
                s_val[tid * 16 + k] = m_val[k];
                s_id[tid * 16 + k] = m_id[k];
            }
        }
        __syncthreads();
    }

    if (tid < 16) {
        size_t out_off = (static_cast<size_t>(b) * num_chunks + chunk) * 16 + tid;
        partial_vals[out_off] = s_val[tid];
        partial_ids[out_off] = s_id[tid];
    }
}

__global__ void dflash_shard_topk16_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_ids,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int total_cands
) {
    int b = blockIdx.y;
    int tid = threadIdx.x;
    const float* p_val = partial_vals + static_cast<size_t>(b) * total_cands;
    const int* p_id = partial_ids + static_cast<size_t>(b) * total_cands;

    __shared__ float s_val[512];
    __shared__ int s_id[512];
    if (tid < total_cands) {
        s_val[tid] = p_val[tid];
        s_id[tid] = p_id[tid];
    } else {
        s_val[tid] = -1e30f;
        s_id[tid] = 0;
    }
    if (tid + 256 < total_cands) {
        s_val[tid + 256] = p_val[tid + 256];
        s_id[tid + 256] = p_id[tid + 256];
    } else {
        s_val[tid + 256] = -1e30f;
        s_id[tid + 256] = 0;
    }
    __syncthreads();

    // Выбираем Top-16 из 512 элементов параллельной редукцией по 16 шагам
    if (tid == 0) {
        for (int k = 0; k < 16; ++k) {
            int best_idx = k;
            float best_v = s_val[k];
            for (int j = k + 1; j < total_cands; ++j) {
                if (s_val[j] > best_v) { best_v = s_val[j]; best_idx = j; }
            }
            float tv = s_val[k]; s_val[k] = s_val[best_idx]; s_val[best_idx] = tv;
            int ti = s_id[k]; s_id[k] = s_id[best_idx]; s_id[best_idx] = ti;
            out_vals[static_cast<size_t>(b) * 16 + k] = s_val[k];
            out_ids[static_cast<size_t>(b) * 16 + k] = s_id[k];
        }
    }
}

// DFlash-2 Selector Lattice Walk kernel (v1.7.1)
// Moves lattice walk from CPU (DDR4) to GPU0 to eliminate gate D2H sync.
//
// Invariant gfx906 (CONTEXT_ANCHOR.md items 13, 17):
//   - Use standard __shfl_down(prod, o, 64) for wave64 reduction (NOT DPP row_shr).
//   - NO early return before __syncthreads() — always pass all threads through barriers.
//
// Launch: dim3(1), dim3(256) on GPU0.
// Thread r = threadIdx.x (0..255) holds component r of DFLASH_SELECTOR_RANK = 256.

__global__ void dflash_lattice_walk_kernel(
    const __half* __restrict__ d_gate,         // [eval_block, 256] on GPU0
    const __half* __restrict__ selector_prev,  // [202048, 256] on GPU0
    const __half* __restrict__ selector_next,  // [202048, 256] on GPU0
    const int* __restrict__ d_cand_ids,        // [eval_block - 1, 16] on GPU0
    const float* __restrict__ d_cand_unary,    // [eval_block - 1, 16] on GPU0
    int anchor_id,
    int eval_block,
    float p_min,
    int* __restrict__ d_out_tokens,            // [16] on GPU0
    int* __restrict__ d_out_count,             // [1] on GPU0
    bool softcap_post                          // v2.3.0: true = softcap ПОСЛЕ dot(prev,next)
                                               // (after_correction); false = before_correction,
                                               // unary-логиты уже содержат LOGIT_SCALE+tanh
) {
    const int r = threadIdx.x;  // 0..255

    // v2.0.0: 1-barrier Lattice Walk — 2D LDS для 16 кандидатов × 4 волны
    __shared__ float s_wave[16][4];  // [candidate_j][wave_id]
    __shared__ int s_state[2];       // [0] = stop flag, [1] = pred_tok_id

    int pred_tok_id = anchor_id;
    int out_cnt = 0;

    // Loop over draft positions: t = 1 to eval_block - 1
    for (int t = 1; t < eval_block; ++t) {
        // Load gate and previous selector for component r
        float g_r = __half2float(d_gate[t * 256 + r]);
        float p_r = __half2float(selector_prev[static_cast<size_t>(pred_tok_id) * 256 + r]);
        float cond_r = p_r * g_r;

        // v2.0.0: все 256 потоков вычисляют prod для всех 16 кандидатов БЕЗ __syncthreads() внутри цикла
        // Каждый поток r вычисляет prod[j] = selector_next[cid_j * 256 + r] * cond_r
        // и делает волновую редукцию __shfl_down(prod, o, 64)
        // Поток с (r & 63) == 0 пишет результат волны в s_wave[j][r >> 6]
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int cid = d_cand_ids[(t - 1) * 16 + j];
            float prod = __half2float(selector_next[static_cast<size_t>(cid) * 256 + r]) * cond_r;

            // Wave64 reduction using standard __shfl_down (NOT DPP row_shr)
            for (int o = 32; o > 0; o >>= 1) {
                prod += __shfl_down(prod, o, 64);
            }

            // Cross-wave reduction: lane 0 каждой волны пишет в LDS
            if ((r & 63) == 0) {
                s_wave[j][r >> 6] = prod;
            }
            // НЕ __syncthreads() здесь — один барьер после всего цикла
        }

        // v2.0.0: ОДИН-ЕДИНСТВЕННЫЙ __syncthreads() после цикла по j
        __syncthreads();

        // v2.3.0: удалён мёртвый блок if (r < 16) — scores/cids являются
        // thread-локальными массивами, их запись потоками r < 16 невидима
        // для thread 0, который пересчитывает все 16 кандидатов ниже.
        float scores[16];
        int cids[16];
        float max_s = -1e30f;
        int best_k = 0;

        // Broadcast scores/cids/max_s/best_k от thread 0 к всем потокам через LDS
        if (r == 0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float dot = s_wave[j][0] + s_wave[j][1] + s_wave[j][2] + s_wave[j][3];
                float sc = dot + d_cand_unary[(t - 1) * 16 + j];
                // v2.3.0: softcap_post = after_correction — softcap применяется
                // ПОСЛЕ прибавления dot(prev, next); при false (before_correction)
                // unary-логиты уже содержат LOGIT_SCALE + tanh-softcap.
                if (softcap_post) {
                    sc = LOGIT_SOFTCAP * tanhf(sc / LOGIT_SOFTCAP);
                }
                scores[j] = sc;
                cids[j] = d_cand_ids[(t - 1) * 16 + j];
                if (sc > max_s) {
                    max_s = sc;
                    best_k = j;
                }
            }

            // Thread 0 checks confidence threshold (identical to CPU version in dflash.hpp)
            bool stop = false;
            if (p_min > 0.0f) {
                float sum_exp = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    sum_exp += expf(scores[j] - max_s);
                }
                if (1.0f / sum_exp < p_min) {
                    stop = true;
                }
            }
            if (!stop) {
                pred_tok_id = cids[best_k];
                d_out_tokens[out_cnt++] = pred_tok_id;
            }
            // Broadcast stop and pred_tok_id to all threads via shared memory
            s_state[0] = stop ? 1 : 0;
            s_state[1] = pred_tok_id;
        }

        // v2.0.0: ВТОРОЙ (и последний) __syncthreads() для broadcast s_state
        __syncthreads();

        if (s_state[0]) break;
        pred_tok_id = s_state[1];
    }

    // Write output count
    if (r == 0) {
        *d_out_count = out_cnt;
    }
}

} // namespace glimmer
