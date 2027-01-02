#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace glimmer {

// ============================================================================
// 1. Основная модель: Muse-Glimmer-1.5-30B (27.8B Text Decoder, Dense)
// ============================================================================
constexpr int HIDDEN_SIZE       = 6656;
constexpr int INTERMEDIATE_SIZE = 19968;
constexpr int NUM_LAYERS        = 52;
constexpr int NUM_HEADS         = 32;
constexpr int NUM_KV_HEADS      = 2;     // GQA 32:2 (16 Q-голов на 1 KV-голову)
constexpr int HEAD_DIM          = 128;   // Q: 4096, K/V: 256
constexpr int VOCAB_SIZE        = 202048;
constexpr float ROPE_THETA      = 500000.0f;
constexpr int SWA_WINDOW        = 2048;  // Sliding Window Attention для 39 слоев
constexpr float RMS_EPS         = 1e-5f;
constexpr float LOGIT_SCALE     = 0.19611613f; // 26^-0.5
constexpr float LOGIT_SOFTCAP   = 20.0f;

// Паттерн SSSG x 13: Global-слои с индексами 3, 7, 11, ..., 51 (13 слоев)
constexpr inline bool is_global_layer(int layer_idx) {
    return (layer_idx % 4) == 3;
}

// ============================================================================
// 2. Драфтер: DFlash-2 (2.8B Block-Diffusion Drafter, целиком на GPU0)
// ============================================================================
constexpr int DFLASH_LAYERS        = 5;
constexpr int DFLASH_HEADS         = 32;
constexpr int DFLASH_KV_HEADS      = 8;    // GQA 32:8
constexpr int DFLASH_BLOCK_SIZE    = 16;   // Параллельный блок предсказания
constexpr int DFLASH_MASK_TOKEN    = 201818;
constexpr int DFLASH_CONV_KERNEL   = 2;
constexpr int DFLASH_CONV_GROUPS   = 16;
constexpr int DFLASH_SELECTOR_RANK = 256;
constexpr int DFLASH_SELECTOR_TOP_K = 16;
constexpr int DFLASH_KV_WINDOW      = 2048;   // sliding window драфтера
constexpr int DFLASH_TARGET_LAYERS[5] = {2, 14, 26, 38, 50};

// ============================================================================
// 3. Бинарный формат весов .glim (оптимизирован под wave64 на Vega 20 / gfx906)
// ============================================================================
enum class GlimDType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_W64  = 2  // 64 веса в блоке: FP16 scale + 32 байта (младшие 0..31, старшие 32..63)
};

// Ровно 34 байта на 64 веса (выравнивание строки матрицы кратно 64)
struct __attribute__((packed)) BlockQ4W64Disk {
    uint16_t d_fp16;   // FP16 масштаб блока
    uint8_t  qs[32];   // qs[t]: low nibble = w[t] + 8, high nibble = w[t + 32] + 8
};
static_assert(sizeof(BlockQ4W64Disk) == 34, "BlockQ4W64Disk must be 34 bytes");

// VRAM-структура: выровнена до 36 байт (padding после d_fp16) для 32-битных загрузок
struct __attribute__((packed)) BlockQ4W64 {
    uint16_t d_fp16;   // FP16 масштаб блока
    uint16_t pad;      // выравнивание до 36 байт (для global_load_dword в ядрах)
    uint8_t  qs[32];   // qs[t]: low nibble = w[t] + 8, high nibble = w[t + 32] + 8
};
static_assert(sizeof(BlockQ4W64) == 36, "BlockQ4W64 must be 36 bytes");

struct BlockQ8W64 {
    uint16_t d_fp16;
    uint16_t pad;
    int32_t qs[16]; // qs[2*g] = 0..31, qs[2*g+1] = 32..63 (смежно для uint2 global_load_dwordx2)
};
static_assert(sizeof(BlockQ8W64) == 68, "BlockQ8W64 must be 68 bytes");

constexpr int Q4_W64_GROUP_SIZE = 64;

// ============================================================================
// 3b. VegaPulse v1.00 — универсальный ModelConfig (.glim v2)
// ============================================================================
// Флаги архитектуры модели. Заполняются конвертером gguf2glim из GGUF
// general.architecture + *.attention.* метаданных; для .glim v1 (Muse-Glimmer)
// подставляются через ModelConfig::default_muse_glimmer().
enum ArchFlags : uint32_t {
    ARCH_HAS_ATTN_GATE   = 1u << 0,  // Muse-Glimmer (у Qwen 3 / Gemma 3 = 0)
    ARCH_HAS_POST_NORM   = 1u << 1,  // Muse-Glimmer, Gemma 3 (у Qwen 3 = 0)
    ARCH_HAS_QK_NORM     = 1u << 2,  // Muse-Glimmer, Qwen 3, Gemma 3
    ARCH_FFN_GEGLU       = 1u << 3,  // Gemma 3: gelu_tanh(gate)*up; иначе SwiGLU
    ARCH_EMBD_RMSNORM    = 1u << 4,  // Muse-Glimmer: RMSNorm после lookup эмбеддингов
    ARCH_EMBD_SCALE_SQRT = 1u << 5,  // Gemma 3: умножение эмбеддингов на sqrt(hidden_size)
    ARCH_NORM_PLUS1      = 1u << 6,  // Gemma 3: веса RMSNorm хранятся как (w - 1.0)
    ARCH_HAS_QKV_BIAS    = 1u << 7,  // Qwen 2.5: bias на Q/K/V
    ARCH_UNIFIED_GLOBAL_KV = 1u << 8, // Gemma 4: Global-слои используют attn_k.weight и для V
    ARCH_V_NORM          = 1u << 9,  // Gemma 4: RMSNorm(V) без веса перед квантованием в v_cache
};

// Ровно 128 байт (выровненная POD-структура; читается/пишется побайтово из
// .glim v2 сразу после GlimHeader). static_assert гарантирует размер.
struct ModelConfig {
    // --- 8 x uint32 = 32 байта (offset 0..31) ---
    uint32_t hidden_size;        // 6656 (Muse) / 5120 (Qwen) / 5376 (Gemma3)
    uint32_t intermediate_size;  // FFN intermediate (на весь модель, до TP-шардинга)
    uint32_t n_layers;           // 52 (Muse) / 64 (Qwen3-32B) / 62 (Gemma3-27B)
    uint32_t n_heads;            // Q-голов (вся модель, до TP-шардинга)
    uint32_t n_kv_heads;         // KV-голов (GQA)
    uint32_t head_dim;           // 128
    uint32_t vocab_size;         // 202048 (Muse)
    uint32_t swa_window;         // 2048 (Muse) / 0 (Qwen) / 1024 (Gemma3)

    // --- 5 x float = 20 байт (offset 32..51) ---
    float rope_theta;            // 500000.0f (Muse)
    float rope_theta_swa;        // theta для SWA-слоёв
    float rms_norm_eps;          // 1e-5f
    float logit_scale;           // 0.19611613f (Muse = 26^-0.5); 1.0 = выключен
    float logit_softcap;         // 20.0f (Muse); <= 0 = выключен

    // --- uint32 = 4 байта (offset 52..55) ---
    uint32_t arch_flags;         // битовая маска ArchFlags

    // --- uint64 = 8 байт (offset 56..63, naturally aligned) ---
    // Битовая маска слоёв: бит i = 1 -> слой i Global, 0 -> SWA.
    // Для Qwen все биты 1 (~0ULL); Muse — SSSG x13 (биты 3,7,...,51).
    uint64_t global_layer_mask;

    // --- 5 x int32 = 20 байт (offset 64..83) ---
    int32_t target_layers[5];    // слои цели для драфтера DFlash

    // --- 2 x uint32 = 8 байт (offset 84..91) ---
    uint32_t d2t_size;           // размер draft-to-target (число target_layers)
    uint32_t dflash_softcap_post;// 0 = before_correction, 1 = after_correction

    // --- 6 x uint32 = 24 байта (offset 92..115) ---
    // v1.05: head_dim / n_kv_heads для SWA-слоёв (Gemma 4: global 512/4, SWA 256/16).
    // 0 = совпадает с head_dim / n_kv_heads (Muse, Qwen, Gemma 3 — однородны).
    uint32_t head_dim_swa;
    uint32_t n_kv_heads_swa;
    // v1.20: Proportional RoPE (Gemma 4). Число координат головы, которым
    // применяется вращение RoPE (кратность 128 — гранулярность суб-блоков).
    // 0 = вращаются все head_dim / head_dim_swa координат (Muse/Qwen/Gemma 3).
    uint32_t rotary_dim;       // Global-слои (gemma4: 128 из 512, partial_rotary_factor=0.25)
    uint32_t rotary_dim_swa;   // SWA-слои (gemma4: 0 = все 256)
    uint32_t reserved[2];

    // --- 3 x uint32 = 12 байт (offset 116..127) — выравнивание до ровно 128 ---
    uint32_t pad_to_128[3];

    // Convenience-хелперы (не влияют на layout).
    bool has(uint32_t flag) const { return (arch_flags & flag) != 0; }
    bool has_attn_gate() const { return has(ARCH_HAS_ATTN_GATE); }
    bool has_post_norm() const { return has(ARCH_HAS_POST_NORM); }
    bool has_qk_norm()   const { return has(ARCH_HAS_QK_NORM); }
    bool ffn_geglu()     const { return has(ARCH_FFN_GEGLU); }
    bool is_global(int layer_idx) const {
        return layer_idx >= 0 && layer_idx < 64 && ((global_layer_mask >> layer_idx) & 1ULL) != 0;
    }
    // v1.05: эффективные head_dim / n_kv_heads слоя с учётом SWA-варианта.
    // head_dim_swa / n_kv_heads_swa == 0 -> совпадает с базовым (Muse/Qwen/Gemma3).
    uint32_t eff_head_dim(int layer_idx) const {
        return (!is_global(layer_idx) && head_dim_swa) ? head_dim_swa : head_dim;
    }
    uint32_t eff_n_kv_heads(int layer_idx) const {
        return (!is_global(layer_idx) && n_kv_heads_swa) ? n_kv_heads_swa : n_kv_heads;
    }
    // v1.20: эффективное rotary_dim слоя (Proportional RoPE). 0 в cfg -> все
    // координаты; значение больше head_dim тоже означает полное вращение.
    // Результат всегда в [128, eff_head_dim] и кратен 128 (гранулярность суб-блоков).
    uint32_t eff_rotary_dim(int layer_idx) const {
        uint32_t rd = (!is_global(layer_idx) && rotary_dim_swa) ? rotary_dim_swa : rotary_dim;
        uint32_t hd = eff_head_dim(layer_idx);
        return (rd == 0 || rd > hd) ? hd : rd;
    }

    // Дефолт для Muse-Glimmer-1.5-30B — подставляется автоматически при
    // header.version == 1 (старые .glim без блока ModelConfig).
    static ModelConfig default_muse_glimmer() {
        ModelConfig c{};  // zero-init (reserved/pad = 0)
        c.hidden_size       = static_cast<uint32_t>(HIDDEN_SIZE);        // 6656
        c.intermediate_size = static_cast<uint32_t>(INTERMEDIATE_SIZE);  // 19968
        c.n_layers          = static_cast<uint32_t>(NUM_LAYERS);         // 52
        c.n_heads           = static_cast<uint32_t>(NUM_HEADS);          // 32
        c.n_kv_heads        = static_cast<uint32_t>(NUM_KV_HEADS);       // 2
        c.head_dim          = static_cast<uint32_t>(HEAD_DIM);           // 128
        c.vocab_size        = static_cast<uint32_t>(VOCAB_SIZE);         // 202048
        c.swa_window        = static_cast<uint32_t>(SWA_WINDOW);         // 2048
        c.rope_theta        = ROPE_THETA;                                // 500000.0f
        c.rope_theta_swa    = ROPE_THETA;
        c.rms_norm_eps      = RMS_EPS;                                   // 1e-5f
        c.logit_scale       = LOGIT_SCALE;                               // 0.19611613f
        c.logit_softcap     = LOGIT_SOFTCAP;                             // 20.0f
        c.arch_flags        = ARCH_HAS_ATTN_GATE | ARCH_HAS_POST_NORM |
                              ARCH_HAS_QK_NORM  | ARCH_EMBD_RMSNORM;
        // Паттерн SSSG x 13: Global-слои i % 4 == 3 -> биты 3,7,...,51 (0x8888...8888)
        uint64_t mask = 0;
        for (uint32_t i = 0; i < c.n_layers; ++i)
            if (is_global_layer(static_cast<int>(i))) mask |= (1ULL << i);
        c.global_layer_mask = mask;
        for (int i = 0; i < 5; ++i) c.target_layers[i] = DFLASH_TARGET_LAYERS[i];
        c.d2t_size = 5;
        c.dflash_softcap_post = 0;  // before_correction (v2.3.0)
        return c;
    }
};
static_assert(sizeof(ModelConfig) == 128, "ModelConfig must be exactly 128 bytes");

struct __attribute__((packed)) GlimTensorInfo {
    char     name[64];
    uint32_t dtype;      // GlimDType
    uint32_t rows;
    uint32_t cols;
    uint64_t offset;     // Смещение от начала файла (выровнено по 64 байтам)
    uint64_t size_bytes;
};

struct __attribute__((packed)) GlimHeader {
    char     magic[4];    // "GLIM"
    uint32_t version;     // 1
    uint32_t shard_id;    // 0 или 1 для TP=2
    uint32_t num_shards;  // 2 для основной модели, 1 для DFlash-2
    uint32_t num_layers;  // 52 (или 1 для тестового среза)
    uint32_t num_tensors;
};

} // namespace glimmer
