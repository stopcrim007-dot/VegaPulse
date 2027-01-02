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
//   - d_k_pool: v3.2.0 [num_pages, kv_heads, 2112] — K (16*128 int8) + scales
//     (16*half2) вплотную на каждую (страницу, голову): Scales-in-Page
//   - d_v_pool: [num_pages, kv_heads, 16, 128] int8 (раскладка не изменена)
//   - d_block_table: [max_pages_per_seq] int (logical -> physical page mapping)
//   - Менеджер свободных страниц с ref_count и LRU вытеснением
//   - Prefix Cache: FNV-1a хеш 16-токенных страниц для переиспользования
//
// ============================================================================

constexpr int KV_PAGE_SIZE = 16;  // токенов на страницу

struct PagedKVLayer {
    int8_t* d_k_pool = nullptr;   // v3.2.0: [num_pages, kv_heads, page_head_stride] — K (16*head_dim int8) + scales (16*sizeof(__half2)) вплотную на (страница, голову)
    int8_t* d_v_pool = nullptr;   // [num_pages, kv_heads, 16, head_dim] int8
    __half2* d_scales = nullptr;  // v3.2.0: не используется — scales вплотную внутри страницы (Scales-in-Page)
    int* d_block_table = nullptr;    // [max_pages_per_seq] logical -> physical
    std::vector<int> h_block_table;  // v3.1.1: host-копия block table (для upload_block_table)
    int num_pages = 0;
    int max_pages_per_seq = 0;
    int max_slots = 0;               // v3.1.1: unified с HybridKVCache (global_ctx или SWA_WINDOW)
    int page_mask = 0;               // v3.1.1: (1 << log2(max_pages_per_seq)) - 1 для ring-safe индексации
    bool is_global = false;
    // v1.15: переменный размер страницы (Gemma 4: global head_dim=512, SWA=256; Muse=128).
    int head_dim = HEAD_DIM;         // эффективный head_dim слоя (128/256/512)
    int kv_heads = 0;                // KV-голов слоя на шард (eff_n_kv_heads / 2)
    int page_head_stride = 0;        // 16*head_dim + 16*sizeof(__half2) (2112 / 4160 / 8256)

    // v3.1.2: Per-layer page pool (вместо общего пула на все слои).
    // Каждый слой имеет свой пул физических страниц [0, num_pages).
    // Это критично: SWA-слои имеют только 128 страниц, Global — до 8192.
    // Общий пул выдавал ID ≥ 128 для SWA-слоёв → OOB запись за пределами K-пула.
    std::vector<int> free_pages;           // [0, num_pages-1], pop from back
    std::vector<int> ref_count;            // [num_pages], refcount для LRU
    std::unordered_map<uint64_t, int> page_cache;  // hash -> physical page (per-layer)
    std::unordered_map<int, uint64_t> page_hash_of; // physical page -> hash
    std::list<int> lru_order;              // front = LRU
    std::unordered_map<int, std::list<int>::iterator> lru_pos;
};

class PagedKVCache {
public:
    int gpu_id = 0;
    int kv_heads_per_shard = NUM_KV_HEADS / 2;  // 1 голова на карту при TP=2
    int max_global_ctx = 131072;
    int cur_seq_len = 0;
    std::vector<PagedKVLayer> layers;

    // v3.1.2: Per-instance множество уже замапленных (layer, logical) страниц.
    // Общее для prefill / decode / speculative одного инстанса — иначе decode
    // перераспределял страницы, замапленные prefill'ом (сиротение KV prefill'а).
    std::unordered_set<uint64_t> mapped_pages;

    // v3.1.2: Общие поля пула страниц удалены — всё переехало в PagedKVLayer (per-layer).

    // v3.1.2: Per-layer touch_page (перенос в хвост LRU)
    inline void touch_page(int layer_idx, int phys) {
        auto& L = layers[layer_idx];
        auto it = L.lru_pos.find(phys);
        if (it != L.lru_pos.end()) L.lru_order.erase(it->second);
        L.lru_order.push_back(phys);
        L.lru_pos[phys] = std::prev(L.lru_order.end());
    }

    // v3.1.2: Per-layer LRU eviction (ref_count == 0)
    int evict_lru_page(int layer_idx) {
        auto& L = layers[layer_idx];
        for (auto it = L.lru_order.begin(); it != L.lru_order.end(); ++it) {
            int phys = *it;
            if (L.ref_count[phys] == 0) {
                auto hit = L.page_hash_of.find(phys);
                if (hit != L.page_hash_of.end()) {
                    L.page_cache.erase(hit->second);
                    L.page_hash_of.erase(hit);
                }
                L.lru_order.erase(it);
                L.lru_pos.erase(phys);
                return phys;
            }
        }
        return -1;
    }

    // v3.1.2: Prefix-cache-aware выделение (per-layer).
    // Если страница с таким хешем уже есть в layer's page_cache — переиспользуем её
    // (cache hit, ref_count++), иначе берём новую из layer's free_pages либо
    // вытесняем LRU-страницу при нехватке.
    int get_or_allocate_page(int layer_idx, uint64_t page_hash, bool* out_hit = nullptr) {
        auto& L = layers[layer_idx];
        if (out_hit) *out_hit = false;
        auto cit = L.page_cache.find(page_hash);
        if (cit != L.page_cache.end()) {
            int phys = cit->second;
            if (phys >= 0 && phys < (int)L.ref_count.size() && L.ref_count[phys] >= 0) {
                L.ref_count[phys]++;
                touch_page(layer_idx, phys);
                if (out_hit) *out_hit = true;
                return phys;
            }
        }
        int phys = -1;
        if (!L.free_pages.empty()) {
            phys = L.free_pages.back();
            L.free_pages.pop_back();
        } else {
            phys = evict_lru_page(layer_idx);
            if (phys < 0) return -1;  // пул исчерпан, вытеснять нечего
        }
        L.ref_count[phys]++;
        L.page_cache[page_hash] = phys;
        L.page_hash_of[phys] = page_hash;
        touch_page(layer_idx, phys);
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
        // v1.10: backward-compatible wrapper — использует дефолтный Muse-Glimmer cfg.
        init(dev_id, n_layers, global_ctx_len, ModelConfig::default_muse_glimmer());
    }

    // v1.10: динамическая инициализация с явным ModelConfig (Qwen/Gemma/Muse).
    void init(int dev_id, int n_layers, int global_ctx_len, const ModelConfig& cfg) {
        gpu_id = dev_id;
        max_global_ctx = global_ctx_len;
        // v1.10: kv_heads_per_shard из cfg (Muse: 2/2=1, Qwen3-32B: 8/2=4, Gemma3-27B: 16/2=8).
        kv_heads_per_shard = static_cast<int>(cfg.n_kv_heads) / 2;
        layers.resize(n_layers);

        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        size_t total_bytes = 0;

        // Вычисляем количество страниц
        int max_pages_global = (max_global_ctx + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        int swa_window = static_cast<int>(cfg.swa_window);  // v1.10: из cfg (Muse: 2048, Qwen: 0, Gemma3: 1024)
        int max_pages_swa = (swa_window + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;

        // v1.15: переменный размер страницы — per-layer head_dim/kv_heads/stride
        // вычисляются в цикле ниже (Muse-Glimmer: 128/1/2112; Gemma 4: global 512/2/8256, SWA 256/8/4160).

        for (int i = 0; i < n_layers; ++i) {
            // v1.10: is_global из cfg.global_layer_mask (Muse: SSSG x13, Qwen: все global, Gemma3: смешанный).
            layers[i].is_global = cfg.is_global(i);
            layers[i].max_pages_per_seq = layers[i].is_global ? max_pages_global : max_pages_swa;
            layers[i].num_pages = layers[i].max_pages_per_seq;
            layers[i].max_slots = layers[i].is_global ? max_global_ctx : swa_window;
            layers[i].page_mask = layers[i].max_pages_per_seq - 1;
            layers[i].h_block_table.assign(layers[i].max_pages_per_seq, 0);

            // v1.15: per-layer head_dim / kv_heads / page_head_stride.
            layers[i].head_dim = static_cast<int>(cfg.eff_head_dim(i));
            layers[i].kv_heads = static_cast<int>(cfg.eff_n_kv_heads(i)) / 2;
            layers[i].page_head_stride = 16 * layers[i].head_dim + 16 * static_cast<int>(sizeof(__half2));

            layers[i].free_pages.clear();
            layers[i].ref_count.assign(layers[i].num_pages, 0);
            layers[i].lru_order.clear();
            layers[i].lru_pos.clear();
            layers[i].page_cache.clear();
            layers[i].page_hash_of.clear();
            for (int p = layers[i].num_pages - 1; p >= 0; --p) {
                layers[i].free_pages.push_back(p);
                layers[i].lru_order.push_back(p);
                layers[i].lru_pos[p] = std::prev(layers[i].lru_order.end());
            }

            // v3.2.0: Scales-in-Page — K и scales каждой физической страницы —
            // одна смежная запись. v1.15: stride per-layer (head_dim 128/256/512).
            // Пул каждого слоя выделяется по его собственным kv_heads/stride
            // (indexing в ядрах использует те же значения -> нет рассогласования).
            size_t bytes_kv_combined = static_cast<size_t>(layers[i].num_pages) * layers[i].kv_heads * layers[i].page_head_stride;
            int8_t* kv_combined = nullptr;
            GLIM_HIP_CHECK(hipMalloc(&kv_combined, bytes_kv_combined));
            layers[i].d_k_pool = kv_combined;
            layers[i].d_scales = nullptr;
            size_t bytes_v = static_cast<size_t>(layers[i].num_pages) * layers[i].kv_heads * KV_PAGE_SIZE * layers[i].head_dim;
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_v_pool, bytes_v));
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_block_table, layers[i].max_pages_per_seq * sizeof(int)));

            total_bytes += bytes_kv_combined + bytes_v;
        }

        printf("[paged_kv] GPU%d allocated %.2f MB for %d layers (global_ctx=%d, swa=%d, page_size=%d, kv_heads=%d)\n",
               gpu_id, total_bytes / (1024.0 * 1024.0), n_layers, max_global_ctx, swa_window, KV_PAGE_SIZE, kv_heads_per_shard);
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

    // v3.1.2: маппинг логических страниц [0, end_pos) на физические с учётом prefix cache.
    // page_hashes[j] — FNV-1a хеш чанк-страницы j (токены base_pos + j*16 .. +15),
    // т.е. индексируется ОТ base_pos (абсолютная страница p = base_pos/16 + j).
    // base_pos — абсолютная позиция начала чанка/декода.
    // Для страниц с неизвестным хешем (граничные страницы decode/speculative, где
    // ещё не набрано 16 токенов) используется уникальный sentinel на (layer,
    // logical) с установленным MSB — это НЕ даёт всем страницам схлопнуться в
    // одну физическую через page_cache[0] (баг v3.1.1 с empty_hashes).
    // Для SWA-слоёв логические страницы кольцевые: logical = p & (max_pages_per_seq - 1).
    // mapped_pages — член класса (per-instance), общий для prefill/decode/spec:
    // страница, замапленная на prefill'е, не перераспределяется на decode.
    // Возвращает число новых маппингов или -1 при нехватке страниц.
    int ensure_pages_for_range(int end_pos, int base_pos, const std::vector<uint64_t>& page_hashes) {
        int uploads = 0;
        const int base_page = base_pos / KV_PAGE_SIZE;
        for (int i = 0; i < (int)layers.size(); ++i) {
            auto& L = layers[i];
            int cap = L.max_pages_per_seq;
            for (int p = 0; p * KV_PAGE_SIZE < end_pos; ++p) {
                int logical = L.is_global ? p : (p & (cap - 1));
                uint64_t key = (uint64_t)i * 1000000ull + (uint64_t)logical;
                if (mapped_pages.count(key)) continue;  // уже замаплено
                int chunk_page = p - base_page;
                uint64_t h;
                if (chunk_page >= 0 && chunk_page < (int)page_hashes.size()) {
                    h = page_hashes[chunk_page];
                } else {
                    // Уникальный sentinel на (layer, logical): MSB установлен,
                    // коллизия с реальным FNV-1a хешем пренебрежимо мала (2^-64).
                    h = 0x8000000000000000ull ^ ((uint64_t)i << 40) ^ (uint64_t)logical;
                }
                bool hit = false;
                int phys = get_or_allocate_page(i, h, &hit);
                if (phys < 0) return -1;  // пул исчерпан
                L.h_block_table[logical] = phys;
                mapped_pages.insert(key);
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

    // v3.1.2: блочный Prefix Cache — поиск уже закэшированных страниц префикса.
    // block_hashes[p] — FNV-1a цепочка 16-токенных страниц промпта.
    // Возвращает число подряд идущих полных страниц-хитов с начала цепочки.
    int lookup_and_reuse_prefix(const std::vector<uint64_t>& block_hashes) {
        int hits = 0;
        for (size_t p = 0; p < block_hashes.size(); ++p) {
            // Проверяем hit в любом слое (для статистики)
            bool found = false;
            for (auto& L : layers) {
                auto it = L.page_cache.find(block_hashes[p]);
                if (it != L.page_cache.end()) {
                    int phys = it->second;
                    if (phys >= 0 && phys < (int)L.ref_count.size()) {
                        found = true;
                        break;
                    }
                }
            }
            if (!found) break;
            ++hits;
        }
        return hits;
    }

    // v3.1.2: зарегистрировать страницы промпта в page_cache каждого слоя (после prefill),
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
                    L.page_cache[block_hashes[p]] = phys;
                    L.page_hash_of[phys] = block_hashes[p];
                }
            }
        }
    }

    inline int num_layers_safe() const { return (int)layers.size(); }

    // v3.1.2: Выделить страницу из per-layer пула (возвращает physical page id или -1)
    int allocate_page(int layer_idx) {
        auto& L = layers[layer_idx];
        if (L.free_pages.empty()) return -1;
        int phys = L.free_pages.back();
        L.free_pages.pop_back();
        L.ref_count[phys]++;
        return phys;
    }

    // v3.1.2: Освободить страницу (per-layer). Закэшированную страницу (с валидным
    // hash в page_hash_of) НЕ возвращаем в free_pages — она остаётся кэшированной
    // и вытесняемой через LRU (иначе возможен double-allocate).
    void free_page(int layer_idx, int phys) {
        auto& L = layers[layer_idx];
        if (L.ref_count[phys] > 0) L.ref_count[phys]--;
        if (L.ref_count[phys] == 0) {
            if (L.page_hash_of.find(phys) == L.page_hash_of.end()) {
                L.free_pages.push_back(phys);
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

    // v3.1.4: Откат к принятой длине после speculative decode.
    //
    // Правила (фикс регрессии 9bb2017 — зацикливание `OrOrOr...` на ~112-м токене):
    // 1. SWA-слои НЕ трогаем вообще: их block_table — кольцо на 128 логических
    //    страниц, и ключ (layer, lp) остаётся нужным для кольцевой записи, даже
    //    если абсолютная страница p за границей accepted_seq_len.
    // 2. Для Global-слоёв удаляем из mapped_pages только страницы, в которых
    //    не осталось НИ ОДНОГО принятого токена: p > (accepted_seq_len-1)/16.
    //    Граничная неполная страница p == (accepted_seq_len-1)/16 СОДЕРЖИТ
    //    принятые токены и обязана остаться замапленной — иначе следующий
    //    ensure_pages_for_range перевыделяет её и затирает KV принятых токенов.
    // 3. Освобождённые sentinel-страницы (временные, без prefix-cache ценности)
    //    возвращаются в free_pages — без этого ref_count только рос и LRU-евикт
    //    был мёртв (утечка страниц при многочасовой работе HTTP-сервера).
    void rollback(int accepted_seq_len) {
        cur_seq_len = accepted_seq_len;

        if (accepted_seq_len <= 0) {
            // Полный откат: все маппинги недействительны.
            mapped_pages.clear();
            for (int i = 0; i < (int)layers.size(); ++i) {
                auto& L = layers[i];
                // Уменьшаем ref_count всех страниц и возвращаем в free_pages
                // только те, что НЕ зарегистрированы в page_hash_of (uncached).
                for (int phys = 0; phys < L.num_pages; ++phys) {
                    if (L.ref_count[phys] > 0) {
                        L.ref_count[phys] = 0;
                        if (L.page_hash_of.find(phys) == L.page_hash_of.end()) {
                            L.free_pages.push_back(phys);
                        }
                    }
                }
                // Чистим LRU-структуры для страниц вне page_hash_of.
                for (auto it = L.lru_order.begin(); it != L.lru_order.end(); ) {
                    int phys = *it;
                    if (L.page_hash_of.find(phys) == L.page_hash_of.end()) {
                        L.lru_pos.erase(phys);
                        it = L.lru_order.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            return;
        }

        // Первая страница БЕЗ единого принятого токена (строго больше границей):
        // accepted=16 → first_dropped=1; accepted=17 → first_dropped=1;
        // accepted=112 → first_dropped=7 (страница 6 с токенами 96..111 цела).
        int first_dropped = (accepted_seq_len - 1) / KV_PAGE_SIZE + 1;

        for (int i = 0; i < (int)layers.size(); ++i) {
            auto& L = layers[i];
            // Правило 1: SWA-кольцо не трогаем — ключи (layer, lp) нужны для
            // кольцевой записи при pos >= SWA_WINDOW.
            if (!L.is_global) continue;

            int cap = L.max_pages_per_seq;
            for (int lp = first_dropped; lp < cap; ++lp) {
                uint64_t key = (uint64_t)i * 1000000ull + (uint64_t)lp;
                if (!mapped_pages.count(key)) continue;
                mapped_pages.erase(key);

                int phys = L.h_block_table[lp];
                if (phys < 0 || phys >= L.num_pages) continue;

                // Sentinel-страница: хеш = 0x8000... ^ (i<<40) ^ lp (MSB + точное
                // совпадение с конструкцией из ensure_pages_for_range). Такие
                // страницы несут prefix-cache ценности лишь временно — возвращаем в пул.
                uint64_t sentinel = 0x8000000000000000ull
                                    ^ ((uint64_t)i << 40) ^ (uint64_t)lp;
                auto hit = L.page_hash_of.find(phys);
                bool is_sentinel = (hit != L.page_hash_of.end() && hit->second == sentinel);

                if (is_sentinel) {
                    if (L.ref_count[phys] > 0) L.ref_count[phys]--;
                    if (L.ref_count[phys] == 0) {
                        // Страница свободна и не закэширована контентно — в пул.
                        L.page_cache.erase(hit->second);
                        L.page_hash_of.erase(hit);
                        auto lit = L.lru_pos.find(phys);
                        if (lit != L.lru_pos.end()) {
                            L.lru_order.erase(lit->second);
                            L.lru_pos.erase(lit);
                        }
                        L.free_pages.push_back(phys);
                    }
                }
                // Не-sentinel (кэшированная контентная) страница остаётся в
                // page_cache под LRU-управлением — но больше не в mapped_pages,
                // поэтому следующий ensure_pages_for_range пересоздаст маппинг
                // через get_or_allocate_page (cache hit → тот же phys, ref_count++).
            }
        }
    }

    void destroy() {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        for (auto& l : layers) {
            if (l.d_k_pool) hipFree(l.d_k_pool);  // v3.1.2: d_scales внутри d_k_pool, не освобождать отдельно
            if (l.d_v_pool) hipFree(l.d_v_pool);
            if (l.d_block_table) hipFree(l.d_block_table);
            l.free_pages.clear();
            l.ref_count.clear();
            l.page_cache.clear();
            l.page_hash_of.clear();
            l.lru_order.clear();
            l.lru_pos.clear();
        }
        layers.clear();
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
