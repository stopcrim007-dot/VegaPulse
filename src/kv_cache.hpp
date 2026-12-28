#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <vector>
#include <list>
#include <cstdio>
#include <unordered_map>
#include <cstdint>
#include "model_spec.hpp"
#include "comm_b760.hpp"

namespace glimmer {

// ============================================================================
// v3.1.0: PagedKVCache — страницный KV-кэш с блочным Prefix Cache
// ============================================================================
//
// Архитектура:
//   - Физический пул страниц: KV_PAGE_SIZE = 16 токенов на страницу
//   - d_k_pool / d_v_pool: [num_pages, kv_heads, 16, 128] int8
//   - d_scales: [num_pages, kv_heads, 16] half2 (scale для K и V)
//   - d_block_table: [max_pages_per_seq] int (logical -> physical page mapping)
//   - Менеджер свободных страниц с ref_count и LRU вытеснением
//   - Prefix Cache: FNV-1a хеш 16-токенных страниц для переиспользования
//
// ============================================================================

constexpr int KV_PAGE_SIZE = 16;  // токенов на страницу

struct PagedKVLayer {
    int8_t* d_k_pool = nullptr;      // [num_pages, kv_heads, 16, 128]
    int8_t* d_v_pool = nullptr;      // [num_pages, kv_heads, 16, 128]
    __half2* d_scales = nullptr;     // [num_pages, kv_heads, 16]
    int* d_block_table = nullptr;    // [max_pages_per_seq] logical -> physical
    int num_pages = 0;
    int max_pages_per_seq = 0;
    bool is_global = false;
};

class PagedKVCache {
public:
    int gpu_id = 0;
    int kv_heads_per_shard = NUM_KV_HEADS / 2;  // 1 голова на карту при TP=2
    int max_global_ctx = 131072;
    int cur_seq_len = 0;
    std::vector<PagedKVLayer> layers;

    // Менеджер свободных страниц (на каждый GPU)
    std::vector<int> free_pages;
    std::vector<int> ref_count;
    std::unordered_map<uint64_t, int> page_cache;  // hash -> physical page
    std::unordered_map<int, uint64_t> page_hash_of; // physical page -> hash (для чистки при вытеснении)

    // LRU-порядок страниц (front = LRU). Хранит ВСЕ страницы (и свободные, и
    // закэшированные); при вытеснении выбирается первая с ref_count == 0.
    std::list<int> lru_order;
    std::unordered_map<int, std::list<int>::iterator> lru_pos;

    // Отметить страницу как недавно использованную (перенос в хвост LRU)
    inline void touch_page(int phys) {
        auto it = lru_pos.find(phys);
        if (it != lru_pos.end()) lru_order.erase(it->second);
        lru_order.push_back(phys);
        lru_pos[phys] = std::prev(lru_order.end());
    }

    // Вытеснить LRU-страницу с ref_count == 0 (страницы с ref_count > 0 пропускаются).
    // Возвращает physical page или -1, если вытеснять нечего.
    int evict_lru_page() {
        for (auto it = lru_order.begin(); it != lru_order.end(); ++it) {
            int phys = *it;
            if (ref_count[phys] == 0) {
                auto hit = page_hash_of.find(phys);
                if (hit != page_hash_of.end()) {
                    page_cache.erase(hit->second);
                    page_hash_of.erase(hit);
                }
                lru_order.erase(it);
                lru_pos.erase(phys);
                return phys;
            }
        }
        return -1;
    }

    // Prefix-cache-aware выделение: если страница с таким хешем уже есть в
    // page_cache — переиспользуем её (cache hit, ref_count++), иначе берём
    // новую из free_pages либо вытесняем LRU-страницу при нехватке.
    // out_hit (опц.) сообщает, было ли это переиспользование.
    int get_or_allocate_page(int layer_idx, uint64_t page_hash, bool* out_hit = nullptr) {
        (void)layer_idx;
        if (out_hit) *out_hit = false;
        auto cit = page_cache.find(page_hash);
        if (cit != page_cache.end()) {
            int phys = cit->second;
            if (phys >= 0 && phys < (int)ref_count.size() && ref_count[phys] >= 0) {
                ref_count[phys]++;
                touch_page(phys);
                if (out_hit) *out_hit = true;
                return phys;
            }
        }
        int phys = -1;
        if (!free_pages.empty()) {
            phys = free_pages.back();
            free_pages.pop_back();
        } else {
            phys = evict_lru_page();
            if (phys < 0) return -1;  // пул исчерпан, вытеснять нечего
        }
        ref_count[phys]++;
        page_cache[page_hash] = phys;
        page_hash_of[phys] = page_hash;
        touch_page(phys);
        return phys;
    }

    // FNV-1a хеш для 16-токенной страницы
    static uint64_t hash_kv_page(uint64_t prev_hash, const int* tokens) {
        uint64_t h = prev_hash ^ 0xcbf29ce484222325ULL;
        for (int i = 0; i < KV_PAGE_SIZE; ++i) {
            h ^= static_cast<uint64_t>(tokens[i]);
            h *= 0x100000001b3ULL;
        }
        return h;
    }

    void init(int dev_id, int n_layers, int global_ctx_len) {
        gpu_id = dev_id;
        max_global_ctx = global_ctx_len;
        layers.resize(n_layers);

        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        size_t total_bytes = 0;

        // Вычисляем количество страниц
        int max_pages_global = (max_global_ctx + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        int max_pages_swa = (SWA_WINDOW + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;  // 128 страниц

        for (int i = 0; i < n_layers; ++i) {
            layers[i].is_global = is_global_layer(i);
            layers[i].max_pages_per_seq = layers[i].is_global ? max_pages_global : max_pages_swa;
            layers[i].num_pages = layers[i].max_pages_per_seq;  // аллоцируем ровно столько

            // Размер одной страницы: kv_heads * 16 * 128 int8
            size_t page_size = static_cast<size_t>(kv_heads_per_shard) * KV_PAGE_SIZE * HEAD_DIM;
            size_t bytes_k = static_cast<size_t>(layers[i].num_pages) * page_size;
            size_t bytes_v = bytes_k;
            size_t bytes_scales = static_cast<size_t>(layers[i].num_pages) * kv_heads_per_shard * KV_PAGE_SIZE * sizeof(__half2);

            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_k_pool, bytes_k));
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_v_pool, bytes_v));
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_scales, bytes_scales));
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_block_table, layers[i].max_pages_per_seq * sizeof(int)));

            total_bytes += bytes_k + bytes_v + bytes_scales;
        }

        // Инициализация менеджера свободных страниц + LRU-порядка
        free_pages.clear();
        ref_count.assign(layers[0].num_pages, 0);
        lru_order.clear();
        lru_pos.clear();
        page_cache.clear();
        page_hash_of.clear();
        for (int p = layers[0].num_pages - 1; p >= 0; --p) {
            free_pages.push_back(p);
            lru_order.push_back(p);
            lru_pos[p] = std::prev(lru_order.end());
        }

        printf("[paged_kv] GPU%d allocated %.2f MB for %d layers (global_ctx=%d, swa=%d, page_size=%d)\n",
               gpu_id, total_bytes / (1024.0 * 1024.0), n_layers, max_global_ctx, SWA_WINDOW, KV_PAGE_SIZE);
    }

    inline int get_attn_len(int layer_idx) const {
        if (layers[layer_idx].is_global) return cur_seq_len;
        return (cur_seq_len < SWA_WINDOW) ? cur_seq_len : SWA_WINDOW;
    }

    // Получить физическую страницу для логической позиции
    inline int get_physical_page(int layer_idx, int logical_page) const {
        return layers[layer_idx].d_block_table[logical_page];
    }

    // Выделить страницу из пула (возвращает physical page id или -1)
    int allocate_page(int layer_idx) {
        if (free_pages.empty()) return -1;
        int phys = free_pages.back();
        free_pages.pop_back();
        ref_count[phys]++;
        return phys;
    }

    // Освободить страницу. Закэшированную страницу (с валидным hash в
    // page_hash_of) НЕ возвращаем в общий пул free_pages — она остаётся
    // кэшированной и вытесняемой через LRU (иначе возможен double-allocate:
    // страница одновременно в free_pages и в page_cache).
    void free_page(int layer_idx, int phys) {
        (void)layer_idx;
        if (ref_count[phys] > 0) ref_count[phys]--;
        if (ref_count[phys] == 0) {
            if (page_hash_of.find(phys) == page_hash_of.end()) {
                free_pages.push_back(phys);
            }
        }
    }

    // Установить маппинг logical -> physical в block table
    inline void set_block_mapping(int layer_idx, int logical_page, int physical_page) {
        layers[layer_idx].d_block_table[logical_page] = physical_page;
    }

    // Копировать block table на устройство
    void upload_block_table(int layer_idx, const int* host_table, int num_pages) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        GLIM_HIP_CHECK(hipMemcpy(layers[layer_idx].d_block_table, host_table,
                                 num_pages * sizeof(int), hipMemcpyHostToDevice));
    }

    inline void rollback(int accepted_seq_len) {
        cur_seq_len = accepted_seq_len;
    }

    void destroy() {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        for (auto& l : layers) {
            if (l.d_k_pool) hipFree(l.d_k_pool);
            if (l.d_v_pool) hipFree(l.d_v_pool);
            if (l.d_scales) hipFree(l.d_scales);
            if (l.d_block_table) hipFree(l.d_block_table);
        }
        layers.clear();
        free_pages.clear();
        ref_count.clear();
        page_cache.clear();
        page_hash_of.clear();
        lru_order.clear();
        lru_pos.clear();
    }
};

// ============================================================================
// Старый HybridKVCache оставлен для совместимости (PP=2 использует его)
// ============================================================================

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
