#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <vector>
#include <list>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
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
    std::vector<int> h_block_table;  // v3.1.1: host-копия block table (для upload_block_table)
    int num_pages = 0;
    int max_pages_per_seq = 0;
    int max_slots = 0;               // v3.1.1: unified с HybridKVCache (global_ctx или SWA_WINDOW)
    int page_mask = 0;               // v3.1.1: (1 << log2(max_pages_per_seq)) - 1 для ring-safe индексации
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
            layers[i].max_slots = layers[i].is_global ? max_global_ctx : SWA_WINDOW;
            // page_mask для ring-safe индексации: (1 << log2(max_pages_per_seq)) - 1.
            // max_pages_per_seq всегда степень двойки (global: 8192 при 128K, swa: 128).
            layers[i].page_mask = layers[i].max_pages_per_seq - 1;
            layers[i].h_block_table.assign(layers[i].max_pages_per_seq, 0);

            // Размер одной страницы: kv_heads * 16 * 128 int8
            size_t page_size = static_cast<size_t>(kv_heads_per_shard) * KV_PAGE_SIZE * HEAD_DIM;
            size_t bytes_k = static_cast<size_t>(layers[i].num_pages) * page_size;
            size_t bytes_v = bytes_k;

            // v3.1.1: Единый буфер [K-пул | scales] — ядра читают scales по адресу
            // k_cache + max_slots * n_kv_heads * 128 (сразу за концом K-пула).
            // Отдельный hipMalloc для d_scales не гарантирует смежность → OOB.
            size_t bytes_scales = static_cast<size_t>(layers[i].num_pages) * kv_heads_per_shard * KV_PAGE_SIZE * sizeof(__half2);
            size_t bytes_kv_combined = bytes_k + bytes_scales;
            int8_t* kv_combined = nullptr;
            GLIM_HIP_CHECK(hipMalloc(&kv_combined, bytes_kv_combined));
            layers[i].d_k_pool = kv_combined;
            layers[i].d_scales = reinterpret_cast<__half2*>(kv_combined + bytes_k);
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_v_pool, bytes_v));
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_block_table, layers[i].max_pages_per_seq * sizeof(int)));

            total_bytes += bytes_kv_combined + bytes_v;
        }

        // Общий пул страниц на все слои: max_pages = max(max_pages_global, max_pages_swa).
        // Global-слои используют [0, max_pages_global), SWA — [0, 128).
        // Это позволяет переиспользовать физические страницы между слоями через page_cache.
        int max_pages_pool = std::max(max_pages_global, max_pages_swa);
        free_pages.clear();
        ref_count.assign(max_pages_pool, 0);
        lru_order.clear();
        lru_pos.clear();
        page_cache.clear();
        page_hash_of.clear();
        for (int p = max_pages_pool - 1; p >= 0; --p) {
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

    // v3.1.1: unified с HybridKVCache — слот записи для позиции pos.
    // В paged-режиме используется только как base для write_slot_base в ядрах
    // (legacy-путь при block_table == nullptr).
    inline int get_write_slot(int layer_idx, int pos) const {
        return pos % layers[layer_idx].max_slots;
    }

    // v3.1.1: маппинг логических страниц [start_page, ...) последовательности на
    // физические с учётом prefix cache. page_hashes[p] — FNV-1a хеш логической
    // страницы p (цепочка prev_hash). Для SWA-слоёв логические страницы кольцевые:
    // logical = p & (max_pages_per_seq - 1). Возвращает число новых маппингов
    // (требующих upload_block_table) или -1 при нехватке страниц.
    // mapped — host-множество уже выполненных маппингов (layer*1e6 + logical),
    // чтобы не аллоцировать заново на каждом forward-шаге.
    int ensure_pages_for_range(int end_pos, const std::vector<uint64_t>& page_hashes,
                               std::unordered_set<uint64_t>& mapped) {
        int uploads = 0;
        for (int i = 0; i < (int)layers.size(); ++i) {
            auto& L = layers[i];
            int cap = L.max_pages_per_seq;
            for (int p = 0; p * KV_PAGE_SIZE < end_pos; ++p) {
                int logical = L.is_global ? p : (p & (cap - 1));
                uint64_t key = (uint64_t)i * 1000000ull + (uint64_t)logical;
                if (mapped.count(key)) continue;  // уже замаплено
                uint64_t h = (p < (int)page_hashes.size()) ? page_hashes[p] : 0;
                bool hit = false;
                int phys = get_or_allocate_page(i, h, &hit);
                if (phys < 0) return -1;  // пул исчерпан
                L.h_block_table[logical] = phys;
                mapped.insert(key);
                ++uploads;
            }
        }
        return uploads;
    }

    // v3.1.1: загрузить host-таблицы всех слоёв на устройство (после ensure_pages_for_range).
    void upload_all_block_tables() {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        for (auto& L : layers) {
            GLIM_HIP_CHECK(hipMemcpyAsync(L.d_block_table, L.h_block_table.data(),
                                          L.max_pages_per_seq * sizeof(int),
                                          hipMemcpyHostToDevice, nullptr));
        }
    }

    // v3.1.1: блочный Prefix Cache — поиск уже закэшированных страниц префикса.
    // block_hashes[p] — FNV-1a цепочка 16-токенных страниц промпта.
    // Возвращает число подряд идущих полных страниц-хитов с начала цепочки.
    int lookup_and_reuse_prefix(const std::vector<uint64_t>& block_hashes) {
        int hits = 0;
        for (size_t p = 0; p < block_hashes.size(); ++p) {
            auto it = page_cache.find(block_hashes[p]);
            if (it == page_cache.end()) break;
            int phys = it->second;
            if (phys < 0 || phys >= (int)ref_count.size()) break;
            ++hits;
        }
        return hits;
    }

    // v3.1.1: зарегистрировать страницы промпта в page_cache (после prefill),
    // чтобы следующие запросы с общим префиксом переиспользовали их.
    void register_prefix_blocks(const std::vector<uint64_t>& block_hashes, int num_pages) {
        for (int i = 0; i < num_layers_safe() && i < (int)layers.size(); ++i) {
            auto& L = layers[i];
            for (int p = 0; p < num_pages; ++p) {
                int logical = L.is_global ? p : (p & (L.max_pages_per_seq - 1));
                if (logical >= (int)L.h_block_table.size()) continue;
                int phys = L.h_block_table[logical];
                if (phys <= 0) continue;
                if (p < (int)block_hashes.size()) {
                    page_cache[block_hashes[p]] = phys;
                    page_hash_of[phys] = block_hashes[p];
                }
            }
        }
    }

    inline int num_layers_safe() const { return (int)layers.size(); }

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
