#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <vector>
#include <string>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "model_spec.hpp"
#include "engine.hpp"  // LayerDevicePtrs, GLIM_HIP_CHECK

namespace glimmer {

// ============================================================================
// PP=2 engine: GPU0 = token_embd + layers 0..25, GPU1 = layers 26..51 + head.
// Exactly ONE handoff per forward pass: d_x [batch, 6656] via pinned host.
// No PCIe allreduce. All projections use hardware sdot4 (Q4_W64 x Q8_W64).
// ============================================================================

__global__ void swiglu_mul_f16_kernel(const __half*, const __half*, __half*, int);
__global__ void qk_norm_rope_kv_batch_kernel(__half*, __half*, const __half*, const float*, const float*, int8_t*, int8_t*, int, int, int, int, int, float, float, const int*, int);
__global__ void gated_attn_batch_f16_kernel(const __half*, const int8_t*, const int8_t*, const __half*, __half*, int, int, int, int, const int*, int);

__global__ void quantize_f16_to_q8_w64_kernel(const __half*, BlockQ8W64*, int);
__global__ void gemm_q4_q8_2row_reg_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_2row_reg_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);

__global__ void gemm_q4_q8_2row_reg_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_2row_reg_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void fused_swiglu_quantize_q8_kernel(const __half*, const __half*, BlockQ8W64*, int);

__global__ void gemm_q4_q8_sdot4_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void gemm_q4_q8_mmq_32x32_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_tiled32x8_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void gemm_q4_q8_tiled32x8_kernel(const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_gate_up_swiglu_tiled32x8_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ8W64*, __half*, int, int, int);
__global__ void fused_qkvg_q4_q8_sdot4_kernel(const BlockQ4W64*, const BlockQ4W64*, const BlockQ4W64*,
    const BlockQ4W64*, const BlockQ8W64*, __half*, __half*, __half*, __half*, int, int, int, int, int);
__global__ void fused_gate_up_swiglu_q4_q8_sdot4_kernel(const BlockQ4W64*, const BlockQ4W64*,
    const BlockQ8W64*, __half*, int, int, int);
__global__ void rmsnorm_f16_kernel(const __half*, const float*, __half*, int, float);
__global__ void fused_post_res_pre_norm_f16_kernel(const __half*, const float*, __half*, const float*, __half*, int, float);
__global__ void qk_norm_rope_kv_cache_kernel(__half*, __half*, const __half*, const float*, const float*,
    __half*, __half*, int, int, int, int, float, float);
__global__ void gated_attn_decode_f16_kernel(const __half*, const __half*, const __half*, const __half*,
    __half*, int, int, int, int);
__global__ void apply_logit_scale_softcap_kernel(__half*, int, float, float);
__global__ void apply_logit_scale_kernel(__half*, int, float);

struct PPShardWeights {
    GlimHeader header{};
    std::vector<LayerDevicePtrs> layers;  // indexed by GLOBAL layer id (0..51), only 26 filled
    const __half* token_embd = nullptr;   // only pp_shard0, FULL [202048, 6656]
    const float* output_norm = nullptr;   // only pp_shard1
    const BlockQ4W64* output_head = nullptr;  // only pp_shard1, FULL [202048, 6656]
    std::vector<void*> all_allocs;
};

struct PPLayerKV {
    __half* d_k = nullptr;
    __half* d_v = nullptr;
    int max_slots = 0;
    bool is_global = false;
};

class PPKVCache {
public:
    int gpu_id = 0;
    int first_layer = 0;   // global id of layers[0]
    int n_layers = 0;
    int cur_seq_len = 0;
    std::vector<PPLayerKV> layers;  // local index = global - first_layer; 2 KV heads per layer

    void init(int dev_id, int first, int n, int global_ctx_len) {
        gpu_id = dev_id; first_layer = first; n_layers = n;
        layers.resize(n);
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        size_t total_bytes = 0;
        for (int i = 0; i < n; ++i) {
            int gid = first + i;
            layers[i].is_global = is_global_layer(gid);
            layers[i].max_slots = layers[i].is_global ? global_ctx_len : SWA_WINDOW;
            size_t elems = static_cast<size_t>(layers[i].max_slots) * NUM_KV_HEADS * HEAD_DIM;
            size_t total_heads = static_cast<size_t>(layers[i].max_slots) * NUM_KV_HEADS;
            size_t bk = total_heads * (HEAD_DIM + sizeof(__half2));
            size_t bv = total_heads * HEAD_DIM;
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_k, bk));
            GLIM_HIP_CHECK(hipMalloc(&layers[i].d_v, bv));
            total_bytes += bk + bv;
        }
        printf("[pp_kv] GPU%d layers %d..%d allocated %.2f MB (2 KV heads)\n",
               gpu_id, first, first + n - 1, total_bytes / (1024.0 * 1024.0));
    }
    inline int get_attn_len(int local_i) const {
        return layers[local_i].is_global ? cur_seq_len
                                         : (cur_seq_len < SWA_WINDOW ? cur_seq_len : SWA_WINDOW);
    }
    inline int get_write_slot(int local_i, int pos) const {
        return pos % layers[local_i].max_slots;
    }
    inline void rollback(int accepted_seq_len) { cur_seq_len = accepted_seq_len; }
    void destroy() {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        for (auto& l : layers) {
            if (l.d_k) hipFree(l.d_k);
            if (l.d_v) hipFree(l.d_v);
        }
        layers.clear();
    }
};

class PPEngine {
public:
    static constexpr int MAX_BATCH = 256;
    static constexpr int NUM_TARGET_LAYERS = 5;
    static constexpr int TARGET_LAYERS[NUM_TARGET_LAYERS] = {2, 14, 26, 38, 50};

    PPShardWeights shards[2];
    PPKVCache kv[2];
    __half* d_up_mlp[2] = {nullptr, nullptr};
    hipStream_t streams[2]{};

    // Batch buffers per GPU: [batch, rows]
    __half *d_x[2]{}, *d_h[2]{}, *d_q[2]{}, *d_k[2]{}, *d_v[2]{}, *d_gate[2]{};
    __half *d_attn_act[2]{}, *d_branch[2]{}, *d_fact[2]{};
    BlockQ8W64 *d_x_q8[2]{}, *d_attn_q8[2]{}, *d_fact_q8[2]{};
    __half *d_logits[2]{};
    float *d_topk_pvals_1 = nullptr, *d_topk_vals_1 = nullptr;
    int *d_topk_pids_1 = nullptr, *d_topk_ids_1 = nullptr;  // GPU1 only: [MAX_BATCH, VOCAB_SIZE]
    // v4.0.0: Zero-CPU Top-16 Coherent — Top-16 кандидаты GPU1 пишутся напрямую
    // в Host-Mapped Coherent буферы (hipHostMallocMapped | hipHostMallocCoherent);
    // dflash_lattice_walk_kernel на GPU0 читает их zero-copy по PCIe (без D2H/H2D
    // на каждом шаге драфтера). Паттерн из GlimmerEngine::h_topk_ids[2] (v1.8.5).
    int* h_topk_ids_1 = nullptr;    // [16 * 16] ID кандидатов
    float* h_topk_vals_1 = nullptr; // [16 * 16] unary scores кандидатов
    __half *d_hidden_snap[2]{};  // [MAX_BATCH, NUM_TARGET_LAYERS, HIDDEN_SIZE]
    std::vector<__half> h_logits_all;    // [VOCAB_SIZE]
    std::vector<__half> h_logits_batch;  // [batch, VOCAB_SIZE]
    std::vector<__half> h_hidden_snap;   // [batch, NUM_TARGET_LAYERS, HIDDEN_SIZE]
    // v4.0.0 (Этап 3): предвыделенный staging для merge_hidden_snaps /
    // host-staging fallback merge_hidden_snaps_dev0 (ранее std::vector
    // выделялся на каждом шаге драфтера).
    std::vector<__half> tmp_snap_buf;
    bool capture_hidden = false;
    __half* h_transfer = nullptr;  // pinned host, [MAX_BATCH, HIDDEN_SIZE]

    // v2.2.0: одноплатные HIP Graph для PP=2 + DFlash-2 (batch_size == 4, pos <= 2048).
    // Внутри блока слоёв GPU0 (0..25) и GPU1 (26..51) НЕТ межкарточного PCIe-поллинга,
    // поэтому графы захватываются и исполняются на ROCm 6.0 без событий; между графами —
    // единственная копия активаций GPU0 -> GPU1 через h_transfer. Позиция передаётся
    // через device-буфер d_pos_pp (ptr-ядра qk_norm_rope_kv_batch_ptr_kernel /
    // gated_attn_batch_f16_ptr_kernel), поэтому один и тот же граф переиспользуется
    // на каждом шаге декодирования.
    int* d_pos_pp[2]{nullptr, nullptr};
    // v2.4.0 (Этап 4): кэш одноплатных HIP Graph по размеру окна верификации
    // (index = batch_size, 2..8; --max-draft 7 -> batch до 8). Позиция через d_pos_pp.
    hipGraphExec_t g_pp0_spec_exec[9] = {};
    hipGraphExec_t g_pp1_spec_exec[9] = {};
    bool use_ptr_kernels = false;

    // v2.4.0: GPU-native embedding (Этап 2) — device-буфер токенов на GPU0 для
    // embed_lookup_rmsnorm_kernel (устраняет 256xD2H get_raw_token_embd на чанк).
    int* d_toks_pp = nullptr;
    // v2.4.0: peer access GPU0<->GPU1 включён в init(); если недоступен (B760 x16+x4),
    // merge_hidden_snaps_dev0 откатывается на host-staging через h_hidden_snap.
    bool peer_ok = false;

    // v2.3.0: динамический сплит слоёв — split_layer читается из заголовка
    // pp_shard0.glim (header.num_layers); по умолчанию 26. Если веса перепакованы
    // с --split-at 23, GPU0 получит 23 слоя + драфтер, GPU1 — 29 слоёв + LM Head.
    int split_layer = 26;

    // v2.3.0: частичные argmax-буферы gemm_q4_q8_2row_argmax_kernel (только GPU1):
    // [MAX_BATCH, grid_lm], grid_lm = (VOCAB_SIZE + 7) / 8 = 25256 частей на токен.
    float* d_argmax_pvals_1 = nullptr;
    int* d_argmax_pids_1 = nullptr;

    // v2.3.0: sdot4 Split-K буферы launch_pp_gated_attn (Global-слои, seq_max > 2048):
    // partial_max/sum [MAX_BATCH, NUM_HEADS, 16], partial_acc [MAX_BATCH, NUM_HEADS, 16, 128].
    float *d_attn_split_max[2]{}, *d_attn_split_sum[2]{}, *d_attn_split_acc[2]{};

    void load_pp_shard(const std::string& path, int gpu_id) {
        GLIM_HIP_CHECK(hipSetDevice(gpu_id));
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[pp_engine] Cannot open %s\n", path.c_str()); std::exit(1); }
        auto& sw = shards[gpu_id];
        f.read(reinterpret_cast<char*>(&sw.header), sizeof(GlimHeader));
        sw.layers.resize(NUM_LAYERS);  // indexed by global layer id
        std::vector<GlimTensorInfo> infos(sw.header.num_tensors);
        f.read(reinterpret_cast<char*>(infos.data()), infos.size() * sizeof(GlimTensorInfo));
        std::vector<uint8_t> buf;
        for (const auto& info : infos) {
            buf.resize(info.size_bytes);
            f.seekg(info.offset, std::ios::beg);
            f.read(reinterpret_cast<char*>(buf.data()), info.size_bytes);

            // Патч 1.4.2b: распаковка BlockQ4W64Disk (34 байта) -> BlockQ4W64 (36 байт, выравнивание для 32-битных загрузок)
            void* d_ptr = nullptr;
            size_t upload_size = info.size_bytes;
            std::vector<BlockQ4W64> aligned_buf;
            if (info.dtype == static_cast<uint32_t>(GlimDType::Q4_W64)) {
                const BlockQ4W64Disk* disk = reinterpret_cast<const BlockQ4W64Disk*>(buf.data());
                size_t num_blocks = info.size_bytes / sizeof(BlockQ4W64Disk);
                aligned_buf.resize(num_blocks);
                for (size_t i = 0; i < num_blocks; ++i) {
                    aligned_buf[i].d_fp16 = disk[i].d_fp16;
                    aligned_buf[i].pad = 0;
                    std::memcpy(aligned_buf[i].qs, disk[i].qs, 32);
                }
                upload_size = aligned_buf.size() * sizeof(BlockQ4W64);
            }

            GLIM_HIP_CHECK(hipMalloc(&d_ptr, upload_size));
            if (info.dtype == static_cast<uint32_t>(GlimDType::Q4_W64)) {
                GLIM_HIP_CHECK(hipMemcpy(d_ptr, aligned_buf.data(), upload_size, hipMemcpyHostToDevice));
            } else {
                GLIM_HIP_CHECK(hipMemcpy(d_ptr, buf.data(), info.size_bytes, hipMemcpyHostToDevice));
            }
            sw.all_allocs.push_back(d_ptr);
            std::string name(info.name);
            if (name == "token_embd.weight") sw.token_embd = (const __half*)d_ptr;
            else if (name == "output_norm.weight") sw.output_norm = (const float*)d_ptr;
            else if (name == "output.weight") sw.output_head = (const BlockQ4W64*)d_ptr;
            else if (name.rfind("blk.", 0) == 0) {
                int dot2 = name.find('.', 4);
                int lid = std::stoi(name.substr(4, dot2 - 4));
                std::string suf = name.substr(dot2 + 1);
                auto& L = sw.layers[lid];
                if (suf == "attn_norm.weight") L.attn_norm = (const float*)d_ptr;
                else if (suf == "post_attention_norm.weight") L.post_attn_norm = (const float*)d_ptr;
                else if (suf == "ffn_norm.weight") L.ffn_norm = (const float*)d_ptr;
                else if (suf == "post_ffw_norm.weight") L.post_ffw_norm = (const float*)d_ptr;
                else if (suf == "attn_q_norm.weight") L.q_norm = (const float*)d_ptr;
                else if (suf == "attn_k_norm.weight") L.k_norm = (const float*)d_ptr;
                else if (suf == "attn_q.weight") L.attn_q = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_k.weight") L.attn_k = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_v.weight") L.attn_v = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_gate.weight") L.attn_gate = (const BlockQ4W64*)d_ptr;
                else if (suf == "attn_output.weight") L.attn_out = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_gate.weight") L.ffn_gate = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_up.weight") L.ffn_up = (const BlockQ4W64*)d_ptr;
                else if (suf == "ffn_down.weight") L.ffn_down = (const BlockQ4W64*)d_ptr;
            }
        }
        // v2.3.0: диапазон слоёв выводится динамически из заголовка pp_shard0
        // (shard0 загружается первым, его header.num_layers = split_layer).
        int split = static_cast<int>(shards[0].header.num_layers);
        printf("[pp_engine] Loaded %s onto GPU%d (%u tensors, layers %d..%d)\n",
               path.c_str(), gpu_id, sw.header.num_tensors,
               gpu_id == 0 ? 0 : split, gpu_id == 0 ? split - 1 : NUM_LAYERS - 1);
    }

    void init(const std::string& weights_dir, int global_ctx = 131072) {
        load_pp_shard(weights_dir + "/pp_shard0.glim", 0);
        load_pp_shard(weights_dir + "/pp_shard1.glim", 1);
        // v2.3.0: динамический сплит слоёв из заголовка pp_shard0.glim
        // (repack_tp_to_pp.py --split-at N; по умолчанию 26).
        split_layer = static_cast<int>(shards[0].header.num_layers);
        if (split_layer <= 0 || split_layer >= NUM_LAYERS) split_layer = 26;
        kv[0].init(0, 0, split_layer, global_ctx);
        kv[1].init(1, split_layer, NUM_LAYERS - split_layer, global_ctx);
        GLIM_HIP_CHECK(hipHostMalloc(&h_transfer, static_cast<size_t>(MAX_BATCH) * HIDDEN_SIZE * sizeof(__half),
                                     hipHostMallocMapped));
        h_logits_all.resize(VOCAB_SIZE);
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamCreate(&streams[d]));
            // v2.2.0: device-буфер текущей позиции для ptr-ядер в HIP Graph
            GLIM_HIP_CHECK(hipMalloc(&d_pos_pp[d], sizeof(int)));
            // v2.3.0: детерминированная инициализация позиции (ptr-ядра читают d_pos_pp
            // при первом же запуске до первого hipMemcpyAsync из forward_speculative).
            GLIM_HIP_CHECK(hipMemset(d_pos_pp[d], 0, sizeof(int)));
            GLIM_HIP_CHECK(hipMalloc(&d_x[d], static_cast<size_t>(MAX_BATCH) * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_h[d], static_cast<size_t>(MAX_BATCH) * HIDDEN_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_q[d], static_cast<size_t>(MAX_BATCH) * 4096 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_k[d], static_cast<size_t>(MAX_BATCH) * 256 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_v[d], static_cast<size_t>(MAX_BATCH) * 256 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_gate[d], static_cast<size_t>(MAX_BATCH) * 4096 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_act[d], static_cast<size_t>(MAX_BATCH) * 4096 * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_branch[d], static_cast<size_t>(MAX_BATCH) * HIDDEN_SIZE * sizeof(__half)));
            __half* d_up_mlp_unused = nullptr; (void)d_up_mlp_unused; GLIM_HIP_CHECK(hipMalloc(&d_fact[d], static_cast<size_t>(MAX_BATCH) * INTERMEDIATE_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_up_mlp[d], static_cast<size_t>(MAX_BATCH) * INTERMEDIATE_SIZE * sizeof(__half)));
            GLIM_HIP_CHECK(hipMalloc(&d_x_q8[d], static_cast<size_t>(MAX_BATCH) * (HIDDEN_SIZE / 64) * sizeof(BlockQ8W64)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_q8[d], static_cast<size_t>(MAX_BATCH) * (4096 / 64) * sizeof(BlockQ8W64)));
            GLIM_HIP_CHECK(hipMalloc(&d_fact_q8[d], static_cast<size_t>(MAX_BATCH) * (INTERMEDIATE_SIZE / 64) * sizeof(BlockQ8W64)));
            GLIM_HIP_CHECK(hipMalloc(&d_hidden_snap[d], static_cast<size_t>(MAX_BATCH) * NUM_TARGET_LAYERS * HIDDEN_SIZE * sizeof(__half)));
            // v2.3.0: sdot4 Split-K буферы для длинного контекста (seq_max > 2048)
            GLIM_HIP_CHECK(hipMalloc(&d_attn_split_max[d], static_cast<size_t>(MAX_BATCH) * NUM_HEADS * 16 * sizeof(float)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_split_sum[d], static_cast<size_t>(MAX_BATCH) * NUM_HEADS * 16 * sizeof(float)));
            GLIM_HIP_CHECK(hipMalloc(&d_attn_split_acc[d], static_cast<size_t>(MAX_BATCH) * NUM_HEADS * 16 * 128 * sizeof(float)));
            if (d == 1) {
                GLIM_HIP_CHECK(hipMalloc(&d_logits[d], static_cast<size_t>(MAX_BATCH) * VOCAB_SIZE * sizeof(__half)));
                GLIM_HIP_CHECK(hipMalloc(&d_topk_pvals_1, static_cast<size_t>(MAX_BATCH) * 32 * 16 * sizeof(float)));
                GLIM_HIP_CHECK(hipMalloc(&d_topk_pids_1, static_cast<size_t>(MAX_BATCH) * 32 * 16 * sizeof(int)));
                GLIM_HIP_CHECK(hipMalloc(&d_topk_vals_1, static_cast<size_t>(MAX_BATCH) * 16 * sizeof(float)));
                GLIM_HIP_CHECK(hipMalloc(&d_topk_ids_1, static_cast<size_t>(MAX_BATCH) * 16 * sizeof(int)));
                // v2.3.0: частичные argmax для встроенного Argmax в LM Head:
                // grid_lm = (VOCAB_SIZE + 7) / 8 = 25256 частей на токен.
                int grid_lm = (VOCAB_SIZE + 7) / 8;
                GLIM_HIP_CHECK(hipMalloc(&d_argmax_pvals_1, static_cast<size_t>(MAX_BATCH) * grid_lm * sizeof(float)));
                GLIM_HIP_CHECK(hipMalloc(&d_argmax_pids_1, static_cast<size_t>(MAX_BATCH) * grid_lm * sizeof(int)));
            }
        }
        // v2.4.0 (Этап 2): device-буфер токенов для GPU-native embedding на GPU0.
        GLIM_HIP_CHECK(hipSetDevice(0));
        GLIM_HIP_CHECK(hipMalloc(&d_toks_pp, MAX_BATCH * sizeof(int)));
        // v4.0.0: Zero-CPU Top-16 Coherent буферы (Этап 3) — GPU1 пишет слитый
        // Top-16 сюда, драфтер на GPU0 читает zero-copy по PCIe.
        GLIM_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_topk_ids_1), 16 * 16 * sizeof(int),
                                     hipHostMallocMapped | hipHostMallocCoherent));
        GLIM_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_topk_vals_1), 16 * 16 * sizeof(float),
                                     hipHostMallocMapped | hipHostMallocCoherent));
        // v2.4.0 (Этап 3): peer access GPU0<->GPU1 для прямого D2D-merge hidden snaps
        // (zero-CPU DFlash). Паттерн из comm_b760.hpp: AlreadyEnabled не является ошибкой.
        {
            int can_peer = 0;
            if (hipDeviceCanAccessPeer(&can_peer, 0, 1) == hipSuccess && can_peer) {
                hipError_t e0 = hipSuccess, e1 = hipSuccess;
                GLIM_HIP_CHECK(hipSetDevice(0));
                e0 = hipDeviceEnablePeerAccess(1, 0);
                GLIM_HIP_CHECK(hipSetDevice(1));
                e1 = hipDeviceEnablePeerAccess(0, 0);
                peer_ok = (e0 == hipSuccess || e0 == hipErrorPeerAccessAlreadyEnabled)
                       && (e1 == hipSuccess || e1 == hipErrorPeerAccessAlreadyEnabled);
            }
            printf("[pp_engine] peer access GPU0<->GPU1: %s\n", peer_ok ? "enabled" : "unavailable (host-staging fallback)");
        }
    }

    void get_raw_token_embd(int token_id, std::vector<__half>& out) {
        out.resize(HIDDEN_SIZE);
        GLIM_HIP_CHECK(hipSetDevice(0));
        GLIM_HIP_CHECK(hipMemcpy(out.data(), shards[0].token_embd + static_cast<size_t>(token_id) * HIDDEN_SIZE,
                                 HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToHost));
    }

    // v2.4.0 (Этап 3): device-указатель на эмбеддинг токена на GPU0 (anchor_on_dev DFlash) —
    // заменяет get_raw_token_embd + host-копию на каждом шаге спекуляции.
    const __half* get_raw_token_embd_dev0_ptr(int token_id) {
        return shards[0].token_embd + static_cast<size_t>(token_id) * HIDDEN_SIZE;
    }

    // v2.4.0 (Этап 2): GPU-native embedding lookup + RMSNorm целиком на GPU0.
    // Заменяет цикл get_raw_token_embd (256xD2H по 13 КБ) + norm_embd (CPU) + H2D.
    // vocab_per_shard = VOCAB_SIZE: tok < VOCAB_SIZE всегда истинно, emb1 не читается
    // (в оба аргумента передан shards[0].token_embd). Результат в d_x[0][b*HIDDEN..].
    inline void embed_tokens_gpu0(const int* toks, int count) {
        GLIM_HIP_CHECK(hipSetDevice(0));
        GLIM_HIP_CHECK(hipMemcpyAsync(d_toks_pp, toks, count * sizeof(int), hipMemcpyHostToDevice, streams[0]));
        hipLaunchKernelGGL(embed_lookup_rmsnorm_kernel, dim3(count), dim3(256), 0, streams[0],
                           shards[0].token_embd, shards[0].token_embd, d_toks_pp, d_x[0],
                           VOCAB_SIZE, HIDDEN_SIZE, RMS_EPS);
    }

    // Embedding RMS-norm (same as TP engine: CPU-side, eps=1e-5)
    static void norm_embd(std::vector<__half>& emb) {
        double sq = 0.0;
        for (int k = 0; k < HIDDEN_SIZE; ++k) { double v = __half2float(emb[k]); sq += v * v; }
        float inv = 1.0f / std::sqrt(static_cast<float>(sq / HIDDEN_SIZE) + RMS_EPS);
        for (int k = 0; k < HIDDEN_SIZE; ++k) emb[k] = __float2half(__half2float(emb[k]) * inv);
    }

    // v4.0.0 (Этап 1): gemm_prefill_rocblas + rocBLAS-хендлы + d_w_f16 удалены —
    // Prefill (batch >= 32) в PP=2 переведён на собственный 32×32 LDS MMQ sdot4
    // GEMM (gemm_q4_q8_mmq_32x32_kernel) поверх Q8-квантованных активаций;
    // деквант весов в FP16 (126.8 МБ VRAM на карту) больше не нужен.

    int forward_prefill_batch(const int* toks, int count, bool compute_next_tok) {
        int base_pos = kv[0].cur_seq_len;
        // v2.4.0 (Этап 2): GPU-native embedding — убраны 256x D2H get_raw_token_embd
        // и CPU norm_embd на каждый чанк; lookup+RMSNorm одним ядром на GPU0.
        embed_tokens_gpu0(toks, count);
        run_layers(0, 0, split_layer, count, base_pos);
        handoff(count);
        run_layers(1, split_layer, NUM_LAYERS - split_layer, count, base_pos);
        if (capture_hidden) merge_hidden_snaps_dev0(count);  // v2.4.0 (Этап 3): merge в VRAM GPU0
        kv[0].cur_seq_len += count;
        kv[1].cur_seq_len += count;
        if (!compute_next_tok) {
            GLIM_HIP_CHECK(hipSetDevice(1));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));
            return 0;
        }
        GLIM_HIP_CHECK(hipSetDevice(1));
        GLIM_HIP_CHECK(hipMemcpyAsync(d_x[1], d_x[1] + static_cast<size_t>(count - 1) * HIDDEN_SIZE, HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice, streams[1]));
        run_head(1);
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));
        GLIM_HIP_CHECK(hipMemcpy(h_logits_all.data(), d_logits[1], VOCAB_SIZE * sizeof(__half), hipMemcpyDeviceToHost));
        return argmax_row(h_logits_all.data());
    }

    void quantize(const __half* src, BlockQ8W64* dst, int cols, int batch, hipStream_t s) {
        hipLaunchKernelGGL(quantize_f16_to_q8_w64_kernel, dim3((cols / 64 + 3) / 4, batch), dim3(256), 0, s, src, dst, cols);
    }

    // v2.3.0: диспетчеризация Attention в PP=2 — аналог GlimmerEngine::launch_gated_attn_splitk
    // с NUM_HEADS = 32, NUM_KV_HEADS = 2 (gqa = 16, идентичен TP-шарду). На длинном
    // контексте (seq_max > 2048, batch_size < 32) Global-слои работают на Full-Wave64
    // sdot4 Split-K Flash-Decoding; иначе — 1-головый 8-волновой char2 fast-path.
    // В ptr-ветке (HIP Graph) не используется: графы захватываются при pos <= 2048.
    inline void launch_pp_gated_attn(
        int d, int batch_size, int attn_len_base, int max_slots,
        const __half* q, const int8_t* k_cache, const int8_t* v_cache, const __half* gate, __half* out,
        float* split_max, float* split_sum, float* split_acc, hipStream_t stream
    ) {
        int seq_max = attn_len_base + batch_size;
        // Кэшированная проверка GLIM_NO_SPLITK=1 (A/B-замер без перекомпиляции).
        static const bool no_splitk = []{
            const char* e = std::getenv("GLIM_NO_SPLITK");
            return e != nullptr && std::atoi(e) == 1;
        }();
        if (no_splitk || batch_size >= 32 || seq_max <= 2048) {
            hipLaunchKernelGGL(gated_attn_batch_f16_kernel,
                dim3(NUM_HEADS, batch_size), dim3(512), 0, stream,
                q, k_cache, v_cache, gate, out, NUM_HEADS, NUM_KV_HEADS, attn_len_base, max_slots, nullptr, 0);
            return;
        }
        // v4.0.0 (Этап 1): базовых блоков = NUM_HEADS * batch_size (32 Q-головы,
        // а не 16) — формула num_splits исправлена под NUM_HEADS = 32.
        int base_blocks = NUM_HEADS * batch_size;
        int num_splits = std::min(std::max((128 + base_blocks - 1) / base_blocks, 2), 16);
        num_splits = std::min(num_splits, (seq_max + 255) / 256);
        // stage1: gridDim.x = n_q_heads = 16 (один q-head на блок); blockDim.x = 512
        // (8 волн wave64, 4 подгруппы по 16 потоков, 4 слота KV на волну)
        hipLaunchKernelGGL(gated_attn_splitk_uint2_stage1_kernel,
            dim3(NUM_HEADS, batch_size, num_splits), dim3(512), 0, stream,
            q, k_cache, v_cache, split_max, split_sum, split_acc,
            NUM_HEADS, NUM_KV_HEADS, attn_len_base, max_slots, num_splits, nullptr, 0);
        // stage2: gridDim.x = n_q_heads = 32; blockDim.x = 128 (редукция сплитов + gating)
        hipLaunchKernelGGL(gated_attn_splitk_stage2_kernel,
            dim3(NUM_HEADS, batch_size), dim3(128), 0, stream,
            split_max, split_sum, split_acc, gate, out, NUM_HEADS, num_splits);
    }

    // One GPU's layer range [first_layer, first_layer+n). Batch-major buffers.
    // Snapshot (if capture) is taken at the START of layer i = residual after layer i-1,
    // exactly like GlimmerEngine::forward_token / forward_speculative.
    void run_layers(int gpu, int first_layer, int n_layers, int batch_size, int base_pos) {
        GLIM_HIP_CHECK(hipSetDevice(gpu));
        auto& K = kv[gpu];
        for (int li = 0; li < n_layers; ++li) {
            int gid = first_layer + li;
            const auto& L = shards[gpu].layers[gid];

            if (capture_hidden) {
                for (int t = 0; t < NUM_TARGET_LAYERS; ++t) {
                    if (TARGET_LAYERS[t] != gid) continue;
                    // v2.4.0 (Этап 2): одна kernel-нода вместо batch_size отдельных
                    // hipMemcpyAsync (D2D memcpy внутри graph capture возвращает invalid
                    // argument на ROCm — kernel-нода валидна всегда; как в GlimmerEngine).
                    hipLaunchKernelGGL(copy_batch_rows_kernel, dim3(1, batch_size), dim3(256), 0, streams[gpu],
                                       d_x[gpu], d_hidden_snap[gpu], batch_size, HIDDEN_SIZE,
                                       NUM_TARGET_LAYERS * HIDDEN_SIZE, t * HIDDEN_SIZE, HIDDEN_SIZE);
                }
            }

            int attn_len_base = K.get_attn_len(li);           // length BEFORE this batch
            int write_slot_base = K.get_write_slot(li, base_pos);
            int max_slots = K.layers[li].max_slots;

            // v2.3.0: сквозной INT8 — при batch 2..4 d_x_q8[gpu] квантуется один раз
            // в начале блока слоёв (li == 0); на всех последующих слоях он уже готов
            // с конца предыдущего слоя (fused_post_res_pre_norm_q8_kernel:
            // post_ffw_norm + residual + attn_norm(i+1) + Q8 в одном ядре).
            // Это убирает +104 лишних запуска rmsnorm+quantize на каждом шаге PP=2.
            // v2.4.0 (Этап 4): расширен до batch 2..8 (--max-draft 7 -> окно верификации до 8).
            const bool fused_int8 = (batch_size >= 2 && batch_size <= 8);
            if (!fused_int8 || li == 0) {
                hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[gpu],
                                   d_x[gpu], L.attn_norm, d_h[gpu], HIDDEN_SIZE, RMS_EPS);
                quantize(d_h[gpu], d_x_q8[gpu], HIDDEN_SIZE, batch_size, streams[gpu]);
            }
            if (batch_size >= 32) {
                // v4.0.0 (Этап 1): 32×32 LDS MMQ sdot4 GEMM вместо rocBLAS + FP16-декванта.
                // d_x_q8[gpu] уже квантован в начале слоя (ветка !fused_int8:
                // rmsnorm_f16_kernel + quantize_f16_to_q8_w64_kernel).
                const dim3 mmq_q((4096 + 31) / 32, (batch_size + 31) / 32);
                const dim3 mmq_kv((256 + 31) / 32, (batch_size + 31) / 32);
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, mmq_q, dim3(256), 0, streams[gpu],
                                   L.attn_q, d_x_q8[gpu], d_q[gpu], 4096, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, mmq_kv, dim3(256), 0, streams[gpu],
                                   L.attn_k, d_x_q8[gpu], d_k[gpu], 256, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, mmq_kv, dim3(256), 0, streams[gpu],
                                   L.attn_v, d_x_q8[gpu], d_v[gpu], 256, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, mmq_q, dim3(256), 0, streams[gpu],
                                   L.attn_gate, d_x_q8[gpu], d_gate[gpu], 4096, HIDDEN_SIZE, batch_size);
            } else if (batch_size >= 2 && batch_size <= 4) {
                hipLaunchKernelGGL(fused_qkvg_2row_reg_kernel, dim3((4096 + 2 * 256 + 4096 + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_x_q8[gpu],
                                   d_q[gpu], d_k[gpu], d_v[gpu], d_gate[gpu],
                                   4096, 256, 4096, HIDDEN_SIZE, batch_size);
            } else if (batch_size >= 5 && batch_size <= 8) {
                // v2.4.0 (Этап 4): pf8 для окна 5..8 (--max-draft 7); сетка как в GlimmerEngine
                hipLaunchKernelGGL(fused_qkvg_2row_pf8_kernel, dim3((4096 + 2 * 256 + 4096 + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[gpu],
                                   L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_x_q8[gpu],
                                   d_q[gpu], d_k[gpu], d_v[gpu], d_gate[gpu],
                                   4096, 256, 4096, HIDDEN_SIZE, batch_size);
            } else {
                hipLaunchKernelGGL(fused_qkvg_q4_q8_sdot4_kernel, dim3((4096 + 2 * 256 + 4096 + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.attn_q, L.attn_k, L.attn_v, L.attn_gate, d_x_q8[gpu],
                                   d_q[gpu], d_k[gpu], d_v[gpu], d_gate[gpu],
                                   4096, 256, 4096, HIDDEN_SIZE, batch_size);
            }

            // v2.2.0: ptr-ядра читают позицию из device-буфера d_pos_pp[gpu] —
            // обязательны для захвата в HIP Graph (position-independent launch).
            if (use_ptr_kernels) {
                hipLaunchKernelGGL(qk_norm_rope_kv_batch_ptr_kernel, dim3(NUM_HEADS + NUM_KV_HEADS, batch_size), dim3(64), 0, streams[gpu],
                                   d_q[gpu], d_k[gpu], d_v[gpu], L.q_norm, L.k_norm, reinterpret_cast<int8_t*>(K.layers[li].d_k), reinterpret_cast<int8_t*>(K.layers[li].d_v),
                                   d_pos_pp[gpu], NUM_HEADS, NUM_KV_HEADS, max_slots, ROPE_THETA, RMS_EPS);
                hipLaunchKernelGGL(gated_attn_batch_f16_ptr_kernel, dim3(NUM_HEADS, batch_size), dim3(512), 0, streams[gpu],
                                   d_q[gpu], reinterpret_cast<const int8_t*>(K.layers[li].d_k), reinterpret_cast<const int8_t*>(K.layers[li].d_v), d_gate[gpu], d_attn_act[gpu],
                                   d_pos_pp[gpu], NUM_HEADS, NUM_KV_HEADS, max_slots);
            } else {
                hipLaunchKernelGGL(qk_norm_rope_kv_batch_kernel, dim3(NUM_HEADS + NUM_KV_HEADS, batch_size), dim3(64), 0, streams[gpu],
                                   d_q[gpu], d_k[gpu], d_v[gpu], L.q_norm, L.k_norm, reinterpret_cast<int8_t*>(K.layers[li].d_k), reinterpret_cast<int8_t*>(K.layers[li].d_v),
                                   NUM_HEADS, NUM_KV_HEADS, base_pos, write_slot_base, max_slots, ROPE_THETA, RMS_EPS, nullptr, 0);
                // v2.3.0: на длинном контексте (seq_max > 2048) Global-слои PP=2
                // переключаются на Full-Wave64 sdot4 Split-K Flash-Decoding.
                launch_pp_gated_attn(gpu, batch_size, attn_len_base, max_slots,
                                     d_q[gpu], reinterpret_cast<const int8_t*>(K.layers[li].d_k), reinterpret_cast<const int8_t*>(K.layers[li].d_v), d_gate[gpu], d_attn_act[gpu],
                                     d_attn_split_max[gpu], d_attn_split_sum[gpu], d_attn_split_acc[gpu],
                                     streams[gpu]);
            }

            quantize(d_attn_act[gpu], d_attn_q8[gpu], 4096, batch_size, streams[gpu]);
            if (batch_size >= 32) {
                // v4.0.0 (Этап 1): MMQ поверх d_attn_q8 (квантован строкой выше)
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((HIDDEN_SIZE + 31) / 32, (batch_size + 31) / 32), dim3(256), 0, streams[gpu],
                                   L.attn_out, d_attn_q8[gpu], d_branch[gpu], HIDDEN_SIZE, 4096, batch_size);
            } else if (batch_size >= 2 && batch_size <= 4) {
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.attn_out, d_attn_q8[gpu], d_branch[gpu], HIDDEN_SIZE, 4096, batch_size);
            } else if (batch_size >= 5 && batch_size <= 8) {
                // v2.4.0 (Этап 4): pf8 attn_out для окна 5..8
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[gpu],
                                   L.attn_out, d_attn_q8[gpu], d_branch[gpu], HIDDEN_SIZE, 4096, batch_size);
            } else {
                hipLaunchKernelGGL(gemm_q4_q8_sdot4_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.attn_out, d_attn_q8[gpu], d_branch[gpu], HIDDEN_SIZE, 4096, batch_size);
            }
            if (fused_int8) {
                // v2.3.0: post_attn_norm + residual + ffn_norm + Q8 одним ядром —
                // d_x_q8[gpu] готов для FFN без отдельного quantize-запуска.
                hipLaunchKernelGGL(fused_post_res_pre_norm_q8_kernel, dim3(batch_size), dim3(256), 0, streams[gpu],
                                   d_branch[gpu], L.post_attn_norm, d_x[gpu], L.ffn_norm, d_x_q8[gpu],
                                   HIDDEN_SIZE, RMS_EPS);
            } else {
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[gpu],
                                   d_branch[gpu], L.post_attn_norm, d_x[gpu], L.ffn_norm, d_h[gpu], HIDDEN_SIZE, RMS_EPS);
                quantize(d_h[gpu], d_x_q8[gpu], HIDDEN_SIZE, batch_size, streams[gpu]);
            }
            // v2.4.0 (Этап 4): FFN-диспетчеризация по размеру окна — каждая ветка
            // самодостаточна (включая подготовку d_fact_q8 для ffn_down). Для 5..8 —
            // pf8-цепочка из GlimmerEngine: gate/up 2row_pf8 + fused_swiglu_quantize_q8
            // (SwiGLU+Q8 одним ядром — БЕЗ отдельного quantize, SwiGLU не двойится).
            if (batch_size >= 32) {
                // v4.0.0 (Этап 1): MMQ gate/up поверх d_x_q8 + fused SwiGLU+Q8
                // (d_fact_q8 готов для ffn_down без отдельного quantize — как в
                // ветке 5..8, но тайлы 32×32 для крупных чанков Prefill).
                const dim3 mmq_ffn((INTERMEDIATE_SIZE + 31) / 32, (batch_size + 31) / 32);
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, mmq_ffn, dim3(256), 0, streams[gpu],
                                   L.ffn_gate, d_x_q8[gpu], d_fact[gpu], INTERMEDIATE_SIZE, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, mmq_ffn, dim3(256), 0, streams[gpu],
                                   L.ffn_up, d_x_q8[gpu], d_up_mlp[gpu], INTERMEDIATE_SIZE, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(fused_swiglu_quantize_q8_kernel, dim3((INTERMEDIATE_SIZE / 64 + 3) / 4, batch_size), dim3(256), 0, streams[gpu],
                                   d_fact[gpu], d_up_mlp[gpu], d_fact_q8[gpu], INTERMEDIATE_SIZE);
                hipLaunchKernelGGL(gemm_q4_q8_mmq_32x32_kernel, dim3((HIDDEN_SIZE + 31) / 32, (batch_size + 31) / 32), dim3(256), 0, streams[gpu],
                                   L.ffn_down, d_fact_q8[gpu], d_branch[gpu], HIDDEN_SIZE, INTERMEDIATE_SIZE, batch_size);
            } else if (batch_size >= 2 && batch_size <= 4) {
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((INTERMEDIATE_SIZE + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.ffn_gate, d_x_q8[gpu], d_fact[gpu], INTERMEDIATE_SIZE, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((INTERMEDIATE_SIZE + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.ffn_up, d_x_q8[gpu], d_up_mlp[gpu], INTERMEDIATE_SIZE, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(swiglu_mul_f16_kernel, dim3((batch_size * INTERMEDIATE_SIZE + 255) / 256), dim3(256), 0, streams[gpu],
                                   d_fact[gpu], d_up_mlp[gpu], d_fact[gpu], batch_size * INTERMEDIATE_SIZE);
                quantize(d_fact[gpu], d_fact_q8[gpu], INTERMEDIATE_SIZE, batch_size, streams[gpu]);
                hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.ffn_down, d_fact_q8[gpu], d_branch[gpu], HIDDEN_SIZE, INTERMEDIATE_SIZE, batch_size);
            } else if (batch_size >= 5 && batch_size <= 8) {
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((INTERMEDIATE_SIZE + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[gpu],
                                   L.ffn_gate, d_x_q8[gpu], d_fact[gpu], INTERMEDIATE_SIZE, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((INTERMEDIATE_SIZE + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[gpu],
                                   L.ffn_up, d_x_q8[gpu], d_up_mlp[gpu], INTERMEDIATE_SIZE, HIDDEN_SIZE, batch_size);
                hipLaunchKernelGGL(fused_swiglu_quantize_q8_kernel, dim3((INTERMEDIATE_SIZE / 64 + 3) / 4, batch_size), dim3(256), 0, streams[gpu],
                                   d_fact[gpu], d_up_mlp[gpu], d_fact_q8[gpu], INTERMEDIATE_SIZE);
                hipLaunchKernelGGL(gemm_q4_q8_2row_pf8_kernel, dim3((HIDDEN_SIZE + 7) / 8, (batch_size + 7) / 8), dim3(256), 0, streams[gpu],
                                   L.ffn_down, d_fact_q8[gpu], d_branch[gpu], HIDDEN_SIZE, INTERMEDIATE_SIZE, batch_size);
            } else {
                hipLaunchKernelGGL(fused_gate_up_swiglu_q4_q8_sdot4_kernel, dim3((INTERMEDIATE_SIZE + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.ffn_gate, L.ffn_up, d_x_q8[gpu], d_fact[gpu], INTERMEDIATE_SIZE, HIDDEN_SIZE, batch_size);
                quantize(d_fact[gpu], d_fact_q8[gpu], INTERMEDIATE_SIZE, batch_size, streams[gpu]);
                hipLaunchKernelGGL(gemm_q4_q8_sdot4_kernel, dim3((HIDDEN_SIZE + 3) / 4), dim3(256), 0, streams[gpu],
                                   L.ffn_down, d_fact_q8[gpu], d_branch[gpu], HIDDEN_SIZE, INTERMEDIATE_SIZE, batch_size);
            }
            if (fused_int8 && li + 1 < n_layers) {
                // v2.3.0: post_ffw_norm + residual + attn_norm(следующего слоя) + Q8
                // одним ядром — сквозной INT8 через границу слоёв внутри блока GPU.
                hipLaunchKernelGGL(fused_post_res_pre_norm_q8_kernel, dim3(batch_size), dim3(256), 0, streams[gpu],
                                   d_branch[gpu], L.post_ffw_norm, d_x[gpu],
                                   shards[gpu].layers[gid + 1].attn_norm, d_x_q8[gpu],
                                   HIDDEN_SIZE, RMS_EPS);
            } else {
                hipLaunchKernelGGL(fused_post_res_pre_norm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[gpu],
                                   d_branch[gpu], L.post_ffw_norm, d_x[gpu], nullptr, nullptr, HIDDEN_SIZE, RMS_EPS);
            }
        }
    }

    // Single handoff GPU0 -> pinned host -> GPU1 (the ONLY inter-GPU transfer per pass)
    void handoff(int batch_size) {
        GLIM_HIP_CHECK(hipSetDevice(0));
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[0]));
        GLIM_HIP_CHECK(hipMemcpy(h_transfer, d_x[0], static_cast<size_t>(batch_size) * HIDDEN_SIZE * sizeof(__half),
                                 hipMemcpyDeviceToHost));
        GLIM_HIP_CHECK(hipSetDevice(1));
        GLIM_HIP_CHECK(hipMemcpyAsync(d_x[1], h_transfer, static_cast<size_t>(batch_size) * HIDDEN_SIZE * sizeof(__half),
                                       hipMemcpyHostToDevice, streams[1]));
    }

    // v2.4.0 (Этап 4): захват двух одноплатных HIP Graph для верификации batch_size 2..8
    // (--max-draft 7 -> окно до 8 токенов). Внутри блока слоёв нет межкарточного
    // PCIe-поллинга, поэтому графы чистые (только kernel-ноды этого GPU).
    // Позиция берётся из d_pos_pp[gpu] через ptr-ядра — граф переиспользуется
    // на каждом шаге. Кэш по batch_size; захват ленивый при первом шаге данного окна.
    void capture_spec_graphs(int batch_size) {
        for (int gpu = 0; gpu < 2; ++gpu) {
            GLIM_HIP_CHECK(hipSetDevice(gpu));
            hipGraph_t graph = nullptr;
            GLIM_HIP_CHECK(hipStreamBeginCapture(streams[gpu], hipStreamCaptureModeThreadLocal));
            bool saved_ptr = use_ptr_kernels;
            bool saved_cap = capture_hidden;
            use_ptr_kernels = true;
            capture_hidden = true;  // snapshot-ноды hidden taps {2,14} / {26,38,50}
            run_layers(gpu, gpu == 0 ? 0 : split_layer, gpu == 0 ? split_layer : NUM_LAYERS - split_layer, batch_size, 0);
            use_ptr_kernels = saved_ptr;
            capture_hidden = saved_cap;
            GLIM_HIP_CHECK(hipStreamEndCapture(streams[gpu], &graph));
            hipGraphExec_t exec = nullptr;
            GLIM_HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            hipGraphDestroy(graph);
            if (gpu == 0) g_pp0_spec_exec[batch_size] = exec; else g_pp1_spec_exec[batch_size] = exec;
        }
        printf("[pp_graph] Captured single-GPU spec HIP Graphs (batch=%d, ptr kernels, pos<=2048)\n", batch_size);
    }

    // Merge per-GPU hidden snaps into host batch-major layout [batch, 5, HIDDEN]
    void merge_hidden_snaps(int batch_size) {
        h_hidden_snap.resize(static_cast<size_t>(batch_size) * NUM_TARGET_LAYERS * HIDDEN_SIZE);
        // v4.0.0 (Этап 3): предвыделенный буфер вместо std::vector на каждом шаге.
        tmp_snap_buf.resize(static_cast<size_t>(batch_size) * NUM_TARGET_LAYERS * HIDDEN_SIZE);
        for (int d = 0; d < 2; ++d) {
            GLIM_HIP_CHECK(hipSetDevice(d));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[d]));
            // GPU0 holds target layers 2,14 (t=0,1); GPU1 holds 26,38,50 (t=2,3,4).
            // d_hidden_snap[d] is already in the same (b*5+t)*HIDDEN layout, but
            // only its own slots are valid; copy slot-by-slot to be safe.
            GLIM_HIP_CHECK(hipMemcpy(tmp_snap_buf.data(), d_hidden_snap[d], tmp_snap_buf.size() * sizeof(__half), hipMemcpyDeviceToHost));
            for (int b = 0; b < batch_size; ++b) {
                for (int t = 0; t < NUM_TARGET_LAYERS; ++t) {
                    bool mine = (d == 0) ? (TARGET_LAYERS[t] < split_layer) : (TARGET_LAYERS[t] >= split_layer);
                    if (!mine) continue;
                    size_t off = (static_cast<size_t>(b) * NUM_TARGET_LAYERS + t) * HIDDEN_SIZE;
                    std::memcpy(h_hidden_snap.data() + off, tmp_snap_buf.data() + off, HIDDEN_SIZE * sizeof(__half));
                }
            }
        }
    }

    // v2.4.0 (Этап 3): zero-CPU merge — слоты {26,38,50} (t=2,3,4) с GPU1 прямо в
    // d_hidden_snap[0] (GPU0) одним strided D2D (peer access), БЕЗ хост-раунд-трипа.
    // После вызова d_hidden_snap[0] содержит полные [batch, 5, HIDDEN] для драфтера.
    // Fallback без peer access (B760 x16+x4): host-staging через merge_hidden_snaps + H2D.
    void merge_hidden_snaps_dev0(int batch_size) {
        GLIM_HIP_CHECK(hipSetDevice(1));
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));  // GPU1 слоты {2,3,4} готовы
        GLIM_HIP_CHECK(hipSetDevice(0));
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[0]));  // GPU0 слоты {0,1} готовы
        if (peer_ok) {
            const size_t pitch = static_cast<size_t>(NUM_TARGET_LAYERS) * HIDDEN_SIZE * sizeof(__half);
            const size_t width = 3 * HIDDEN_SIZE * sizeof(__half);  // batch*3*HIDDEN всего
            GLIM_HIP_CHECK(hipMemcpy2D(d_hidden_snap[0] + 2 * HIDDEN_SIZE, pitch,
                                       d_hidden_snap[1] + 2 * HIDDEN_SIZE, pitch,
                                       width, static_cast<size_t>(batch_size), hipMemcpyDeviceToDevice));
        } else {
            // v4.0.0 (Этап 3): host-staging копирует ТОЛЬКО слоты t=2,3,4
            // (слои >= split_layer) с GPU1 на хост и с хоста на GPU0 — слоты
            // t=0,1 (слои 2,14) уже лежат в d_hidden_snap[0] и НЕ затираются.
            const size_t pitch = static_cast<size_t>(NUM_TARGET_LAYERS) * HIDDEN_SIZE * sizeof(__half);
            const size_t width = 3 * HIDDEN_SIZE * sizeof(__half);
            tmp_snap_buf.resize(static_cast<size_t>(batch_size) * 3 * HIDDEN_SIZE);
            GLIM_HIP_CHECK(hipSetDevice(1));
            GLIM_HIP_CHECK(hipMemcpy2D(tmp_snap_buf.data(), width,
                                       d_hidden_snap[1] + 2 * HIDDEN_SIZE, pitch,
                                       width, static_cast<size_t>(batch_size), hipMemcpyDeviceToHost));
            GLIM_HIP_CHECK(hipSetDevice(0));
            GLIM_HIP_CHECK(hipMemcpy2D(d_hidden_snap[0] + 2 * HIDDEN_SIZE, pitch,
                                       tmp_snap_buf.data(), width,
                                       width, static_cast<size_t>(batch_size), hipMemcpyHostToDevice));
        }
    }

    void run_head(int batch_size) {  // GPU1: output_norm + full output head
        GLIM_HIP_CHECK(hipSetDevice(1));
        hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[1],
                           d_x[1], shards[1].output_norm, d_h[1], HIDDEN_SIZE, RMS_EPS);
        quantize(d_h[1], d_x_q8[1], HIDDEN_SIZE, batch_size, streams[1]);
        if (batch_size >= 2 && batch_size <= 6) {
            hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((VOCAB_SIZE + 7) / 8, (batch_size + 3) / 4), dim3(256), 0, streams[1],
                               shards[1].output_head, d_x_q8[1], d_logits[1], VOCAB_SIZE, HIDDEN_SIZE, batch_size);
        } else {
            hipLaunchKernelGGL(gemm_q4_q8_sdot4_kernel, dim3((VOCAB_SIZE + 3) / 4), dim3(256), 0, streams[1],
                               shards[1].output_head, d_x_q8[1], d_logits[1], VOCAB_SIZE, HIDDEN_SIZE, batch_size);
        }
        hipLaunchKernelGGL(apply_logit_scale_softcap_kernel,
                           dim3((static_cast<size_t>(batch_size) * VOCAB_SIZE + 255) / 256), dim3(256), 0, streams[1],
                           d_logits[1], batch_size * VOCAB_SIZE, LOGIT_SCALE, LOGIT_SOFTCAP);
    }

    static int argmax_row(const __half* row) {
        int best = 0; float bv = -1e30f;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            float val = __half2float(row[v]);
            if (val > bv) { bv = val; best = v; }
        }
        return best;
    }

    int forward_token(int token_id) {
        int pos = kv[0].cur_seq_len;
        // v2.4.0 (Этап 2): GPU-native embedding одного токена (без D2H+CPU-norm+H2D).
        embed_tokens_gpu0(&token_id, 1);
        run_layers(0, 0, split_layer, 1, pos);
        handoff(1);
        run_layers(1, split_layer, NUM_LAYERS - split_layer, 1, pos);
        run_head(1);
        if (capture_hidden) merge_hidden_snaps_dev0(1);  // v2.4.0 (Этап 3): merge в VRAM GPU0
        GLIM_HIP_CHECK(hipSetDevice(1));
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));
        GLIM_HIP_CHECK(hipMemcpy(h_logits_all.data(), d_logits[1], VOCAB_SIZE * sizeof(__half),
                                 hipMemcpyDeviceToHost));
        kv[0].cur_seq_len++;
        kv[1].cur_seq_len++;
        return argmax_row(h_logits_all.data());
    }

    // LM Head for drafter unary logits (GPU1 only). Mirrors
    // GlimmerEngine::compute_batch_logits_from_hidden: NO output_norm (h_block
    // is already the drafter's residual output, same as in the TP path).
    template <typename VIds, typename VVals>
    void compute_batch_topk16_from_dev(const __half* d_dev_on_gpu1, int count, VIds& out_ids, VVals& out_vals) {
        GLIM_HIP_CHECK(hipSetDevice(1));
        quantize(d_dev_on_gpu1, d_x_q8[1], HIDDEN_SIZE, count, streams[1]);
        // v4.0.0 (Этап 3): ветка 2row_reg расширена с count <= 6 до count <= 8
        // (grid.y = (count + 3) / 4 поддерживает любой count; --max-draft 6).
        if (count >= 2 && count <= 8) {
            hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((VOCAB_SIZE + 7) / 8, (count + 3) / 4), dim3(256), 0, streams[1],
                               shards[1].output_head, d_x_q8[1], d_logits[1], VOCAB_SIZE, HIDDEN_SIZE, count);
        } else {
            hipLaunchKernelGGL(gemm_q4_q8_sdot4_kernel, dim3((VOCAB_SIZE + 3) / 4), dim3(256), 0, streams[1],
                               shards[1].output_head, d_x_q8[1], d_logits[1], VOCAB_SIZE, HIDDEN_SIZE, count);
        }
        // v2.3.0: возврат dflash_softcap_post = before_correction (softcap_post = false) —
        // LOGIT_SCALE + tanh-softcap применяются к логитам ДО Top-16 (before_correction
        // даёт 2.61–2.84 tok/step и 56+ tok/s на Muse-Glimmer-1.5-30B).
        hipLaunchKernelGGL(apply_logit_scale_softcap_kernel,
                           dim3((static_cast<size_t>(count) * VOCAB_SIZE + 255) / 256), dim3(256), 0, streams[1],
                           d_logits[1], count * VOCAB_SIZE, LOGIT_SCALE, LOGIT_SOFTCAP);
        hipLaunchKernelGGL(dflash_shard_topk16_stage1_kernel, dim3(32, count), dim3(256), 0, streams[1],
                           d_logits[1], d_topk_pvals_1, d_topk_pids_1, VOCAB_SIZE, 0);
        hipLaunchKernelGGL(dflash_shard_topk16_stage2_kernel, dim3(1, count), dim3(256), 0, streams[1],
                           d_topk_pvals_1, d_topk_pids_1, d_topk_vals_1, d_topk_ids_1, 32 * 16);
        float h_vals[MAX_BATCH * 16]; int h_ids[MAX_BATCH * 16];
        GLIM_HIP_CHECK(hipMemcpyAsync(h_vals, d_topk_vals_1, count * 16 * sizeof(float), hipMemcpyDeviceToHost, streams[1]));
        GLIM_HIP_CHECK(hipMemcpyAsync(h_ids, d_topk_ids_1, count * 16 * sizeof(int), hipMemcpyDeviceToHost, streams[1]));
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));
        for (int b = 0; b < count; ++b) for (int k = 0; k < 16; ++k) { out_vals[b][k] = h_vals[b * 16 + k]; out_ids[b][k] = h_ids[b * 16 + k]; }
    }

    void compute_batch_topk16_from_hidden(const __half* h_host, int count,
                                          std::vector<std::vector<int>>& out_ids,
                                          std::vector<std::vector<float>>& out_vals) {
        GLIM_HIP_CHECK(hipSetDevice(1));
        GLIM_HIP_CHECK(hipMemcpyAsync(d_x[1], h_host, static_cast<size_t>(count) * HIDDEN_SIZE * sizeof(__half),
                                       hipMemcpyHostToDevice, streams[1]));
        quantize(d_x[1], d_x_q8[1], HIDDEN_SIZE, count, streams[1]);
        // v4.0.0 (Этап 3): ветка 2row_reg расширена с count <= 6 до count <= 8
        // (grid.y = (count + 3) / 4 поддерживает любой count; --max-draft 6).
        if (count >= 2 && count <= 8) {
            hipLaunchKernelGGL(gemm_q4_q8_2row_reg_kernel, dim3((VOCAB_SIZE + 7) / 8, (count + 3) / 4), dim3(256), 0, streams[1],
                               shards[1].output_head, d_x_q8[1], d_logits[1], VOCAB_SIZE, HIDDEN_SIZE, count);
        } else {
            hipLaunchKernelGGL(gemm_q4_q8_sdot4_kernel, dim3((VOCAB_SIZE + 3) / 4), dim3(256), 0, streams[1],
                               shards[1].output_head, d_x_q8[1], d_logits[1], VOCAB_SIZE, HIDDEN_SIZE, count);
        }
        // v2.3.0: возврат dflash_softcap_post = before_correction (softcap_post = false) —
        // LOGIT_SCALE + tanh-softcap применяются к логитам ДО Top-16 (before_correction
        // даёт 2.61–2.84 tok/step и 56+ tok/s на Muse-Glimmer-1.5-30B).
        hipLaunchKernelGGL(apply_logit_scale_softcap_kernel,
                           dim3((static_cast<size_t>(count) * VOCAB_SIZE + 255) / 256), dim3(256), 0, streams[1],
                           d_logits[1], count * VOCAB_SIZE, LOGIT_SCALE, LOGIT_SOFTCAP);
        hipLaunchKernelGGL(dflash_shard_topk16_stage1_kernel, dim3(32, count), dim3(256), 0, streams[1],
                           d_logits[1], d_topk_pvals_1, d_topk_pids_1, VOCAB_SIZE, 0);
        hipLaunchKernelGGL(dflash_shard_topk16_stage2_kernel, dim3(1, count), dim3(256), 0, streams[1],
                           d_topk_pvals_1, d_topk_pids_1, d_topk_vals_1, d_topk_ids_1, 32 * 16);

        float h_vals[MAX_BATCH * 16];
        int h_ids[MAX_BATCH * 16];
        GLIM_HIP_CHECK(hipMemcpyAsync(h_vals, d_topk_vals_1, count * 16 * sizeof(float), hipMemcpyDeviceToHost, streams[1]));
        GLIM_HIP_CHECK(hipMemcpyAsync(h_ids, d_topk_ids_1, count * 16 * sizeof(int), hipMemcpyDeviceToHost, streams[1]));
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));

        for (int b = 0; b < count; ++b) {
            for (int k = 0; k < 16; ++k) {
                out_vals[b][k] = h_vals[b * 16 + k];
                out_ids[b][k] = h_ids[b * 16 + k];
                // v4.0.0 (Этап 3): Zero-CPU Top-16 — дублируем слитый Top-16 в
                // Coherent Host-Mapped буферы, чтобы dflash_lattice_walk_kernel
                // на GPU0 читал кандидатов zero-copy по PCIe (без H2D на шаг).
                if (b < 16 && h_topk_ids_1 != nullptr && h_topk_vals_1 != nullptr) {
                    h_topk_ids_1[b * 16 + k] = h_ids[b * 16 + k];
                    h_topk_vals_1[b * 16 + k] = h_vals[b * 16 + k];
                }
            }
        }
    }

    void compute_batch_logits_from_hidden(const __half* h_host, int count, std::vector<__half>& out_logits) {
        out_logits.resize(static_cast<size_t>(count) * VOCAB_SIZE);
        GLIM_HIP_CHECK(hipSetDevice(1));
        GLIM_HIP_CHECK(hipMemcpyAsync(d_x[1], h_host, static_cast<size_t>(count) * HIDDEN_SIZE * sizeof(__half),
                                       hipMemcpyHostToDevice, streams[1]));
        quantize(d_x[1], d_x_q8[1], HIDDEN_SIZE, count, streams[1]);
        hipLaunchKernelGGL(gemm_q4_q8_sdot4_kernel, dim3((VOCAB_SIZE + 3) / 4), dim3(256), 0, streams[1],
                           shards[1].output_head, d_x_q8[1], d_logits[1], VOCAB_SIZE, HIDDEN_SIZE, count);
        hipLaunchKernelGGL(apply_logit_scale_softcap_kernel,
                           dim3((static_cast<size_t>(count) * VOCAB_SIZE + 255) / 256), dim3(256), 0, streams[1],
                           d_logits[1], count * VOCAB_SIZE, LOGIT_SCALE, LOGIT_SOFTCAP);
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));
        GLIM_HIP_CHECK(hipMemcpy(out_logits.data(), d_logits[1],
                                 static_cast<size_t>(count) * VOCAB_SIZE * sizeof(__half), hipMemcpyDeviceToHost));
    }

    // Batch verify: anchor + K draft tokens (K+1 <= 16) through all 52 layers.
    // Accepts the matching prefix + 1 bonus token (same accept rule as TP engine),
    // rolls both KV caches back to the exact accepted position.
    int forward_speculative(const int cur_tok, const std::vector<int>& draft_tokens,
                            std::vector<int>& out_tokens) {
        out_tokens.clear();
        int verify_pos = kv[0].cur_seq_len;
        int num_draft = static_cast<int>(draft_tokens.size());
        if (num_draft == 0 || num_draft + 1 > MAX_BATCH) {
            capture_hidden = true;
            int next = forward_token(cur_tok);
            capture_hidden = false;
            out_tokens.push_back(next);
            return 1;
        }
        int batch_size = num_draft + 1;
        std::vector<int> batch_toks(batch_size);
        batch_toks[0] = cur_tok;
        for (int i = 0; i < num_draft; ++i) batch_toks[i + 1] = draft_tokens[i];

        // v2.4.0 (Этап 2): GPU-native embedding всего окна верификации одним ядром
        // (вместо batch_size итераций get_raw_token_embd D2H + CPU-norm + H2D).
        embed_tokens_gpu0(batch_toks.data(), batch_size);
        bool saved_capture = capture_hidden;
        capture_hidden = true;
        // v2.4.0 (Этап 4): одноплатные HIP Graph для batch 2..8 (--max-draft 7),
        // pos <= 2048. Кэш по batch_size; позиция через d_pos_pp (ptr-ядра);
        // между графами — единственная копия активаций GPU0 -> GPU1 (handoff).
        if (batch_size >= 2 && batch_size <= 8 && verify_pos <= 2048) {
            // v2.3.0: позиция копируется в d_pos_pp[0..1] ДО capture_spec_graphs() —
            // ptr-ядра читают позицию из device-буфера при исполнении, а hipMemset
            // в init() гарантирует детерминированное состояние до первого шага.
            int h_pos = verify_pos;
            GLIM_HIP_CHECK(hipSetDevice(0));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_pos_pp[0], &h_pos, sizeof(int), hipMemcpyHostToDevice, streams[0]));
            GLIM_HIP_CHECK(hipSetDevice(1));
            GLIM_HIP_CHECK(hipMemcpyAsync(d_pos_pp[1], &h_pos, sizeof(int), hipMemcpyHostToDevice, streams[1]));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[0]));
            GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));
            if (g_pp0_spec_exec[batch_size] == nullptr || g_pp1_spec_exec[batch_size] == nullptr) {
                capture_spec_graphs(batch_size);
            }
            GLIM_HIP_CHECK(hipSetDevice(0));
            GLIM_HIP_CHECK(hipGraphLaunch(g_pp0_spec_exec[batch_size], streams[0]));
            handoff(batch_size);
            GLIM_HIP_CHECK(hipSetDevice(1));
            GLIM_HIP_CHECK(hipGraphLaunch(g_pp1_spec_exec[batch_size], streams[1]));
        } else {
            run_layers(0, 0, split_layer, batch_size, verify_pos);
            handoff(batch_size);
            run_layers(1, split_layer, NUM_LAYERS - split_layer, batch_size, verify_pos);
        }
        merge_hidden_snaps_dev0(batch_size);  // v2.4.0 (Этап 3): merge в VRAM GPU0 (zero-CPU DFlash)
        capture_hidden = saved_capture;

        GLIM_HIP_CHECK(hipSetDevice(1));
        int top_ids[MAX_BATCH];
        // v4.0.0 (Этап 2): быстрая ветка встроенного Argmax расширена с batch <= 4
        // до batch <= 8 — при --max-draft 6 (batch = 7) верификатор сразу выдаёт
        // готовый int ID без записи 1.4 млн логитов в HBM2 и без softcap.
        if (batch_size <= 8) {
            // v2.3.0: встроенный Argmax в LM Head — gemm_q4_q8_2row_argmax_kernel
            // (grid_lm = (VOCAB_SIZE + 7) / 8 = 25256) считает частичный argmax
            // по блокам строк словаря, verifier_top1_stage2_kernel редуцирует их
            // в batch_size готовых int ID. Нет записи d_logits[1] (202048*batch*2B),
            // нет apply_logit_scale_softcap_kernel и dflash_shard_topk16 —
            // Top-1 инвариантен к монотонным преобразованиям логитов.
            hipLaunchKernelGGL(rmsnorm_f16_kernel, dim3(batch_size), dim3(256), 0, streams[1],
                               d_x[1], shards[1].output_norm, d_h[1], HIDDEN_SIZE, RMS_EPS);
            quantize(d_h[1], d_x_q8[1], HIDDEN_SIZE, batch_size, streams[1]);
            int grid_lm = (VOCAB_SIZE + 7) / 8;  // 25256
            hipLaunchKernelGGL(gemm_q4_q8_2row_argmax_kernel, dim3(grid_lm, 1), dim3(256), 0, streams[1],
                               shards[1].output_head, d_x_q8[1], d_argmax_pvals_1, d_argmax_pids_1,
                               VOCAB_SIZE, HIDDEN_SIZE, batch_size, 0);
            hipLaunchKernelGGL(verifier_top1_stage2_kernel, dim3(1, batch_size), dim3(256), 0, streams[1],
                               d_argmax_pvals_1, d_argmax_pids_1, d_topk_vals_1, d_topk_ids_1, grid_lm);
            GLIM_HIP_CHECK(hipMemcpyAsync(top_ids, d_topk_ids_1, batch_size * sizeof(int),
                                           hipMemcpyDeviceToHost, streams[1]));
        } else {
            run_head(batch_size);
            hipLaunchKernelGGL(dflash_shard_topk16_stage1_kernel, dim3(32, batch_size), dim3(256), 0, streams[1],
                               d_logits[1], d_topk_pvals_1, d_topk_pids_1, VOCAB_SIZE, 0);
            hipLaunchKernelGGL(dflash_shard_topk16_stage2_kernel, dim3(1, batch_size), dim3(256), 0, streams[1],
                               d_topk_pvals_1, d_topk_pids_1, d_topk_vals_1, d_topk_ids_1, 32 * 16);
            std::vector<int> top_ids16(static_cast<size_t>(batch_size) * 16);
            GLIM_HIP_CHECK(hipMemcpyAsync(top_ids16.data(), d_topk_ids_1, batch_size * 16 * sizeof(int),
                                           hipMemcpyDeviceToHost, streams[1]));
            for (int b = 0; b < batch_size; ++b) top_ids[b] = top_ids16[static_cast<size_t>(b) * 16];
        }
        GLIM_HIP_CHECK(hipStreamSynchronize(streams[1]));

        int n_acc = 0;
        for (int b = 0; b < batch_size; ++b) {
            int best_id = top_ids[b];
            out_tokens.push_back(best_id);
            n_acc++;
            if (b >= num_draft || best_id != draft_tokens[b]) break;
        }
        int final_seq_len = verify_pos + n_acc;
        kv[0].rollback(final_seq_len);
        kv[1].rollback(final_seq_len);
        return n_acc;
    }
};

} // namespace glimmer
