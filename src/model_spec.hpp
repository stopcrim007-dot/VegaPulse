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
