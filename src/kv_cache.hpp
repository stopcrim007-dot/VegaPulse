#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <vector>
#include <cstdio>
#include "model_spec.hpp"
#include "comm_b760.hpp"

namespace glimmer {

struct LayerKVCache {
    __half* d_k = nullptr;
    __half* d_v = nullptr;
    int max_slots = 0;
    bool is_global = false;
};

class HybridKVCache {
public:
    int gpu_id = 0;
    int kv_heads_per_shard = NUM_KV_HEADS / 2; // 1 голова на карту при TP=2
    int max_global_ctx = 131072;
    int cur_seq_len = 0;
    std::vector<LayerKVCache> layers;

    void init(int dev_id, int n_layers, int global_ctx_len) {
        gpu_id = dev_id;
        max_global_ctx = global_ctx_len;
        layers.resize(n_layers);

        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        size_t total_bytes = 0;

        for (int i = 0; i < n_layers; ++i) {
            layers[i].is_global = is_global_layer(i);
            layers[i].max_slots = layers[i].is_global ? max_global_ctx : SWA_WINDOW;

            size_t slot_elems = static_cast<size_t>(layers[i].max_slots) * kv_heads_per_shard * HEAD_DIM;
            size_t total_heads = static_cast<size_t>(layers[i].max_slots) * kv_heads_per_shard;
            size_t bytes_k = total_heads * (HEAD_DIM + sizeof(__half2));
            size_t bytes_v = total_heads * HEAD_DIM;
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_k, bytes_k));
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_v, bytes_v));
            total_bytes += bytes_k + bytes_v;
        }
        printf("[kv_cache] GPU%d allocated %.2f MB for %d layers (global_ctx=%d, swa=%d)\n",
               gpu_id, total_bytes / (1024.0 * 1024.0), n_layers, max_global_ctx, SWA_WINDOW);
    }

    inline int get_attn_len(int layer_idx) const {
        if (layers[layer_idx].is_global) return cur_seq_len;
        return (cur_seq_len < SWA_WINDOW) ? cur_seq_len : SWA_WINDOW;
    }

    inline int get_write_slot(int layer_idx, int pos) const {
        return pos % layers[layer_idx].max_slots;
    }

    inline void rollback(int accepted_seq_len) {
        cur_seq_len = accepted_seq_len;
    }

    void destroy() {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        for (auto& l : layers) {
            if (l.d_k) hipFree(l.d_k);
            if (l.d_v) hipFree(l.d_v);
        }
        layers.clear();
    }
};

} // namespace glimmer
