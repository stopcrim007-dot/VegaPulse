// gguf2glim.cpp — Native C++20 GGUF → .glim converter (multithreaded, no external deps)
// Converts Muse-Glimmer GGUF (Q4_K_XL, Q4_K_M, etc.) to .glim format for VegaPulse on gfx906.
// Supports TP=2 (main_shard0/1.glim) and PP=2 (pp_shard0/1.glim) modes, optional DFlash-2 drafter.

#include <atomic>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "model_spec.hpp"  // glimmer::ModelConfig, glimmer::ArchFlags (v1.00 .glim v2)

// ============================================================================
// GGUF v2/v3 parser (minimal, no external libraries)
// ============================================================================

#pragma pack(push, 1)
struct GGUFHeader {
    char magic[4];       // "GGUF"
    uint32_t version;    // 2 or 3
    uint64_t tensor_count;
    uint64_t kv_count;
};

struct GGMLType {
    uint32_t id;
    const char* name;
};

enum GGMLTypeIDs {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    // v1.35: значения приведены в соответствие со спецификацией GGML (ggml.h,
    // llama.cpp): Q5_0=6, Q5_1=7, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, BF16=30.
    // Раньше здесь были неверные id (Q5_0=8, Q5_1=9, Q8_0=11, Q4_K=14, Q5_K=15,
    // Q6_K=16, BF16=29) -> реальные Q4_K-матрицы (type 12) не совпадали с
    // case GGML_TYPE_Q4_K и падали в default ("filling with zeros"), а type 11
    // (настоящий Q3_K) ошибочно матчил case Q8_0.
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_BF16 = 30,
};

// v2.3.0: точный размер tensor-блока в GGUF по типу квантования.
// Раньше raw_data читался как num_elements * 4 (предполагая F32), что для
// квантованных типов читало лишние байты и ломало dequantize_row.
static size_t ggml_tensor_bytes(uint32_t ggml_type, size_t n) {
    switch (ggml_type) {
        case GGML_TYPE_F32:  return n * 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: return n * 2;
        case GGML_TYPE_Q8_0: return (n / 32) * 34;   // 32 эл: fp16 scale + 32 int8
        case GGML_TYPE_Q4_0: return (n / 32) * 18;   // 32 эл: fp16 scale + 16 байт nibbles
        case GGML_TYPE_Q4_1: return (n / 32) * 20;   // 32 эл: fp16 scale + fp16 min + 16 байт
        case GGML_TYPE_Q5_0: return (n / 32) * 22;   // 32 эл: fp16 scale + 16 байт + 6 байт extra
        case GGML_TYPE_Q5_1: return (n / 32) * 24;   // 32 эл: fp16 scale + fp16 min + 16 + 6
        case GGML_TYPE_Q4_K: return (n / 256) * 144; // superblock 256: 12 scales*2B + 256*4bit + ...
        case GGML_TYPE_Q5_K: return (n / 256) * 176;
        case GGML_TYPE_Q6_K: return (n / 256) * 210;
        default:             return n * 4;           // F32 fallback
    }
}

struct GGMLTensorInfo {
    std::string name;
    uint32_t n_dims;
    uint64_t shape[4];
    uint32_t ggml_type;
    uint64_t offset;  // relative to data section start
};

struct KVValue {
    uint32_t type;
    std::vector<uint8_t> data;
};

struct KVPair {
    std::string key;
    KVValue value;
};
#pragma pack(pop)

// ============================================================================
// FP16 / BF16 conversion
// ============================================================================

static uint16_t float_to_fp16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) return sign;  // underflow to zero
    if (exp >= 31) return sign | 0x7C00;  // overflow to inf
    return sign | (exp << 10) | (mant >> 13);
}

static float fp16_bits_to_float(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    int32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        f = sign | (mant << 13);  // subnormal or zero
    } else if (exp == 31) {
        f = sign | 0x7F800000 | (mant << 13);  // inf or NaN
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static float bf16_bits_to_float(uint16_t b) {
    uint32_t f = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// ============================================================================
// GGML dequantization (F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K)
// ============================================================================

// v1.6.0: каноничная распаковка 6-битных scale/min из 12 байт scales (K-квантование).
// Точная копия get_scale_min_k4 из llama.cpp (ggml-quants.c). 8 scales + 8 mins
// упакованы в 12 байт без зазоров: для j<4 — младшие 6 бит байтов j и j+4;
// для j>=4 — scale добирается старшими 2 битами байта j-4, min — байтов j и j+4.
static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static void dequantize_row(const uint8_t* src, float* dst, size_t n, uint32_t ggml_type) {
    switch (ggml_type) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, n * 4);
            break;
        case GGML_TYPE_F16:
            for (size_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, src + i * 2, 2);
                dst[i] = fp16_bits_to_float(h);
            }
            break;
        case GGML_TYPE_BF16:
            for (size_t i = 0; i < n; ++i) {
                uint16_t b;
                std::memcpy(&b, src + i * 2, 2);
                dst[i] = bf16_bits_to_float(b);
            }
            break;
        case GGML_TYPE_Q8_0: {
            // 32 elements per block: 1 FP16 scale + 32 int8
            size_t num_blocks = n / 32;
            for (size_t b = 0; b < num_blocks; ++b) {
                uint16_t d_fp16;
                std::memcpy(&d_fp16, src + b * 34, 2);
                float d = fp16_bits_to_float(d_fp16);
                const int8_t* qs = reinterpret_cast<const int8_t*>(src + b * 34 + 2);
                for (int i = 0; i < 32; ++i) {
                    dst[b * 32 + i] = qs[i] * d;
                }
            }
            break;
        }
        case GGML_TYPE_Q4_0: {
            // 32 elements per block: 1 FP16 scale + 16 bytes (2 nibbles per byte)
            size_t num_blocks = n / 32;
            for (size_t b = 0; b < num_blocks; ++b) {
                uint16_t d_fp16;
                std::memcpy(&d_fp16, src + b * 18, 2);
                float d = fp16_bits_to_float(d_fp16);
                const uint8_t* qs = src + b * 18 + 2;
                for (int i = 0; i < 16; ++i) {
                    int q0 = (qs[i] & 0x0F) - 8;
                    int q1 = (qs[i] >> 4) - 8;
                    dst[b * 32 + i] = q0 * d;
                    dst[b * 32 + i + 16] = q1 * d;
                }
            }
            break;
        }
        case GGML_TYPE_Q4_1: {
            // 32 elements per block: 1 FP16 min + 1 FP16 delta + 16 bytes
            size_t num_blocks = n / 32;
            for (size_t b = 0; b < num_blocks; ++b) {
                uint16_t min_fp16, delta_fp16;
                std::memcpy(&min_fp16, src + b * 20, 2);
                std::memcpy(&delta_fp16, src + b * 20 + 2, 2);
                float min_val = fp16_bits_to_float(min_fp16);
                float delta = fp16_bits_to_float(delta_fp16);
                const uint8_t* qs = src + b * 20 + 4;
                for (int i = 0; i < 16; ++i) {
                    int q0 = qs[i] & 0x0F;
                    int q1 = qs[i] >> 4;
                    dst[b * 32 + i] = min_val + q0 * delta;
                    dst[b * 32 + i + 16] = min_val + q1 * delta;
                }
            }
            break;
        }
        case GGML_TYPE_Q5_0: {
            // 32 elements per block: 1 FP16 scale + 16 bytes + 4 bytes (high bits)
            size_t num_blocks = n / 32;
            for (size_t b = 0; b < num_blocks; ++b) {
                uint16_t d_fp16;
                std::memcpy(&d_fp16, src + b * 22, 2);
                float d = fp16_bits_to_float(d_fp16);
                const uint8_t* qs = src + b * 22 + 2;
                const uint8_t* qh = src + b * 22 + 18;
                for (int i = 0; i < 16; ++i) {
                    int q0 = (qs[i] & 0x0F) - 16 + ((qh[i >> 3] >> (i & 7)) & 1) * 16;
                    int q1 = (qs[i] >> 4) - 16 + ((qh[(i + 16) >> 3] >> ((i + 16) & 7)) & 1) * 16;
                    dst[b * 32 + i] = q0 * d;
                    dst[b * 32 + i + 16] = q1 * d;
                }
            }
            break;
        }
        case GGML_TYPE_Q5_1: {
            // 32 elements per block: 1 FP16 min + 1 FP16 delta + 16 bytes + 4 bytes
            size_t num_blocks = n / 32;
            for (size_t b = 0; b < num_blocks; ++b) {
                uint16_t min_fp16, delta_fp16;
                std::memcpy(&min_fp16, src + b * 24, 2);
                std::memcpy(&delta_fp16, src + b * 24 + 2, 2);
                float min_val = fp16_bits_to_float(min_fp16);
                float delta = fp16_bits_to_float(delta_fp16);
                const uint8_t* qs = src + b * 24 + 4;
                const uint8_t* qh = src + b * 24 + 20;
                for (int i = 0; i < 16; ++i) {
                    int q0 = qs[i] & 0x0F;
                    int q1 = qs[i] >> 4;
                    q0 += ((qh[i >> 3] >> (i & 7)) & 1) * 16;
                    q1 += ((qh[(i + 16) >> 3] >> ((i + 16) & 7)) & 1) * 16;
                    dst[b * 32 + i] = min_val + q0 * delta;
                    dst[b * 32 + i + 16] = min_val + q1 * delta;
                }
            }
            break;
        }
        case GGML_TYPE_Q4_K: {
            // 256 elements per superblock: 144 bytes (fp16 d, fp16 dmin, uint8 scales[12], uint8 qs[128])
            // v1.6.0: точная распаковка через get_scale_min_k4 + цикл по всем 256 элементам
            // (8 подблоков по 32). Раскладка совпадает с quantize_row_q4_K_ref из llama.cpp:
            // 4 чанка по 64 элемента, каждый = 2 подблока по 32, делящих 32 байта qs
            // (младший nibble = первый подблок, старший nibble = второй подблок).
            size_t num_blocks = n / 256;
            for (size_t b = 0; b < num_blocks; ++b) {
                const uint8_t* block = src + b * 144;
                uint16_t d_fp16, dmin_fp16;
                std::memcpy(&d_fp16, block, 2);
                std::memcpy(&dmin_fp16, block + 2, 2);
                float d = fp16_bits_to_float(d_fp16);
                float dmin = fp16_bits_to_float(dmin_fp16);
                const uint8_t* scales = block + 4;
                const uint8_t* qs = block + 16;

                const uint8_t* q = qs;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(j / 32 + 0, scales, &sc, &m);
                    float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(j / 32 + 1, scales, &sc, &m);
                    float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) {
                        dst[b * 256 + j + l]      = d1 * (q[l] & 0xF) - m1;
                        dst[b * 256 + j + l + 32] = d2 * (q[l] >> 4) - m2;
                    }
                    q += 32;
                }
            }
            break;
        }
        case GGML_TYPE_Q5_K: {
            // 256 elements per superblock: 176 bytes (fp16 d, fp16 dmin, uint8 scales[12], uint8 qh[32], uint8 qs[128])
            // v1.6.0: точная распаковка через get_scale_min_k4 + цикл по всем 256 элементам
            // (8 подблоков по 32). Точная копия dequantize_row_q5_K из llama.cpp: 5-й бит
            // из qh[l] масками u1/u2 (1,4,16,64 и 2,8,32,128), раскладка qs как в Q4_K.
            size_t num_blocks = n / 256;
            for (size_t b = 0; b < num_blocks; ++b) {
                const uint8_t* block = src + b * 176;
                uint16_t d_fp16, dmin_fp16;
                std::memcpy(&d_fp16, block, 2);
                std::memcpy(&dmin_fp16, block + 2, 2);
                float d = fp16_bits_to_float(d_fp16);
                float dmin = fp16_bits_to_float(dmin_fp16);
                const uint8_t* scales = block + 4;
                const uint8_t* qh = block + 16;
                const uint8_t* ql = block + 48;

                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) {
                        dst[b * 256 + j + l]      = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                        dst[b * 256 + j + l + 32] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            break;
        }
        case GGML_TYPE_Q6_K: {
            // 256 elements per superblock: 210 bytes (uint8 ql[128], uint8 qh[64], int8 scales[16], fp16 d)
            // v2.4.0: полный 256-элементный проход (был баг: цикл i<32 покрывал только 64 элемента).
            // Каноничная раскладка llama.cpp (сверено побитово с gguf/quants.py Q6_K на 200 блоках):
            //   ql[b] (b=0..127): lo-nibble -> out[(b/64)*128 + (b%64)], hi-nibble -> +64
            //   qh[b] (b=0..63):  2-битный чанк sh -> out[(b/32)*128 + sh*32 + (b%32)], sh=0..3
            //   q6 = low4 | (high2 << 4) - 32;  out[e] = d * scales[e/16] * q6  (16 scale по 16 элементов)
            size_t num_blocks = n / 256;
            for (size_t b = 0; b < num_blocks; ++b) {
                const uint8_t* block = src + b * 210;
                const uint8_t* ql = block;
                const uint8_t* qh = block + 128;
                const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
                uint16_t d_fp16;
                std::memcpy(&d_fp16, block + 208, 2);
                float d = fp16_bits_to_float(d_fp16);

                int q6[256];
                for (int e = 0; e < 256; ++e) {
                    // low4 из ql: e = (e/128)*128 + nibble*64 + (e%64)
                    int b_ql = (e >> 7) * 64 + (e & 63);
                    int low4 = (ql[b_ql] >> (((e >> 6) & 1) * 4)) & 0x0F;
                    // high2 из qh: e = (e/128)*128 + sh*32 + (e%32)
                    int b_qh = (e >> 7) * 32 + (e & 31);
                    int high2 = (qh[b_qh] >> (((e >> 5) & 3) * 2)) & 0x03;
                    q6[e] = (low4 | (high2 << 4)) - 32;
                }
                for (int e = 0; e < 256; ++e) {
                    dst[b * 256 + e] = d * static_cast<float>(scales[e / 16]) * static_cast<float>(q6[e]);
                }
            }
            break;
        }
        default:
            std::cerr << "[gguf2glim] WARNING: unsupported GGML type " << ggml_type << ", filling with zeros\n";
            std::memset(dst, 0, n * 4);
            break;
    }
}

// ============================================================================
// Quantization: float32 → BlockQ4W64Disk (34 bytes per 64 weights)
// ============================================================================

struct BlockQ4W64Disk {
    uint16_t d_fp16;  // FP16 scale
    uint8_t qs[32];   // 64 4-bit weights packed into 32 bytes
};

static void quantize_row_q4_w64(const float* src, uint8_t* dst, int cols) {
    // Block of 64 elements: amax = max(|src[0..63]|), d = amax / 7.0
    int num_blocks = cols / 64;
    for (int b = 0; b < num_blocks; ++b) {
        const float* block = src + b * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            amax = std::max(amax, std::abs(block[i]));
        }
        float d = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        float inv_d = (amax > 0.0f) ? (7.0f / amax) : 0.0f;

        // FP16 scale
        uint16_t d_fp16 = float_to_fp16_bits(d);
        std::memcpy(dst + b * 34, &d_fp16, 2);

        // Quantize 64 weights into 32 bytes (2 nibbles per byte)
        uint8_t* qs = dst + b * 34 + 2;
        for (int t = 0; t < 32; ++t) {
            int q0 = std::clamp(static_cast<int>(std::lrintf(block[t] * inv_d)) + 8, 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lrintf(block[t + 32] * inv_d)) + 8, 0, 15);
            qs[t] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

// ============================================================================
// .glim file writer
// ============================================================================

struct GlimTensor {
    std::string name;
    uint32_t dtype;  // 0=F32, 1=F16, 2=Q4_W64
    uint32_t rows;
    uint32_t cols;
    std::vector<uint8_t> data;
};

static void write_glim_file(const std::string& path, uint32_t shard_id, uint32_t num_shards,
                            uint32_t num_layers, const std::vector<GlimTensor>& tensors,
                            const glimmer::ModelConfig* cfg = nullptr) {
    // v2: header(24) + ModelConfig(128) + tensor_index(92*n) + pad + data
    // v1: header(24) + tensor_index(92*n) + pad + data   (обратная совместимость)
    const size_t cfg_size = cfg ? sizeof(glimmer::ModelConfig) : 0;
    size_t cur_offset = 24 + cfg_size + tensors.size() * 92;
    size_t pad0 = (64 - (cur_offset % 64)) % 64;
    cur_offset += pad0;

    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "[gguf2glim] ERROR: cannot open " << path << "\n";
        return;
    }

    // Write header (version=2 when a ModelConfig is supplied)
    f.write("GLIM", 4);
    uint32_t version = cfg ? 2 : 1;
    f.write(reinterpret_cast<const char*>(&version), 4);
    f.write(reinterpret_cast<const char*>(&shard_id), 4);
    f.write(reinterpret_cast<const char*>(&num_shards), 4);
    f.write(reinterpret_cast<const char*>(&num_layers), 4);
    uint32_t num_tensors = static_cast<uint32_t>(tensors.size());
    f.write(reinterpret_cast<const char*>(&num_tensors), 4);

    // Write ModelConfig block (v2 only) — сразу после GlimHeader, перед таблицей тензоров
    if (cfg) {
        f.write(reinterpret_cast<const char*>(cfg), sizeof(glimmer::ModelConfig));
    }

    // Write tensor index
    for (const auto& t : tensors) {
        char name_buf[64] = {};
        std::strncpy(name_buf, t.name.c_str(), 63);
        f.write(name_buf, 64);
        f.write(reinterpret_cast<const char*>(&t.dtype), 4);
        f.write(reinterpret_cast<const char*>(&t.rows), 4);
        f.write(reinterpret_cast<const char*>(&t.cols), 4);
        f.write(reinterpret_cast<const char*>(&cur_offset), 8);
        uint64_t sz = t.data.size();
        f.write(reinterpret_cast<const char*>(&sz), 8);
        cur_offset += sz + ((64 - (sz % 64)) % 64);
    }

    // Pad to 64-byte alignment
    if (pad0 > 0) {
        std::vector<uint8_t> pad(pad0, 0);
        f.write(reinterpret_cast<const char*>(pad.data()), pad0);
    }

    // Write tensor data
    for (const auto& t : tensors) {
        f.write(reinterpret_cast<const char*>(t.data.data()), t.data.size());
        size_t pad = (64 - (t.data.size() % 64)) % 64;
        if (pad > 0) {
            std::vector<uint8_t> pad_buf(pad, 0);
            f.write(reinterpret_cast<const char*>(pad_buf.data()), pad);
        }
    }

    f.close();
    std::cout << "[gguf2glim] Wrote " << path << " (v" << version << ", "
              << (tensors.size()) << " tensors)\n";
}

// ============================================================================
// GGUF parser (full implementation)
// ============================================================================

struct GGUFFile {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    uint32_t bos_id = 0;
    uint32_t eos_id = 0;
    uint32_t eot_id = 0;
    uint32_t eom_id = 0;
    uint32_t pad_id = 0;
    uint32_t alignment = 32;
    std::vector<GGMLTensorInfo> tensors;
    uint64_t data_offset = 0;

    // ---- v1.00: architecture metadata for universal ModelConfig (.glim v2) ----
    // Extracted from GGUF KV pairs: general.architecture + <arch>.* keys.
    std::string architecture;                 // general.architecture
    uint32_t embedding_length      = 0;       // <arch>.embedding_length
    uint32_t feed_forward_length   = 0;       // <arch>.feed_forward_length
    uint32_t block_count           = 0;       // <arch>.block_count
    uint32_t attention_head_count     = 0;    // <arch>.attention.head_count
    uint32_t attention_head_count_kv  = 0;    // <arch>.attention.head_count_kv
    uint32_t attention_key_length     = 0;    // <arch>.attention.key_length
    float    rope_freq_base          = 0.0f;  // <arch>.rope.freq_base
    uint32_t sliding_window          = 0;     // <arch>.attention.sliding_window
    std::vector<uint32_t> sliding_window_pattern;  // <arch>.attention.sliding_window_pattern (0/1 per layer)
    std::vector<uint32_t> head_count_kv_arr;       // v1.05 gemma4: per-layer n_kv_heads (array form)
    float    partial_rotary_factor   = 0.0f;       // v1.20 gemma4: Proportional RoPE (доля вращаемых координат)
    float    layer_norm_rms_epsilon  = 0.0f;  // <arch>.attention.layer_norm_rms_epsilon
    float    final_logit_softcapping = 0.0f;  // <arch>.final_logit_softcapping
    float    logit_scale_kv          = 0.0f;  // <arch>.logit_scale
};

// ---- v1.00 helpers: GGUF KV suffix-match + typed getters ----
static bool kv_ends_with(const std::string& s, const char* suffix) {
    size_t ns = std::strlen(suffix);
    return s.size() >= ns && s.compare(s.size() - ns, ns, suffix) == 0;
}
static bool kv_get_u32(const std::vector<uint8_t>& v, uint32_t type, uint32_t& out) {
    if ((type == 4 || type == 5) && v.size() >= 4) { std::memcpy(&out, v.data(), 4); return true; }
    if (type == 6 && v.size() >= 4) { float f; std::memcpy(&f, v.data(), 4); out = (uint32_t)f; return true; }
    return false;
}
static bool kv_get_f32(const std::vector<uint8_t>& v, uint32_t type, float& out) {
    if (type == 6 && v.size() >= 4) { std::memcpy(&out, v.data(), 4); return true; }
    if (type == 12 && v.size() >= 8) { double d; std::memcpy(&d, v.data(), 8); out = (float)d; return true; }
    if (type == 4 && v.size() >= 4) { uint32_t u; std::memcpy(&u, v.data(), 4); out = (float)u; return true; }
    return false;
}

// ---- v1.00: build universal ModelConfig from GGUF architecture metadata ----
// Qwen 2.5 / Qwen 3 / Gemma 3 -> flags + mask per spec; unknown/Muse -> defaults.
static glimmer::ModelConfig build_model_config(const GGUFFile& g) {
    using namespace glimmer;
    std::string arch = g.architecture;
    for (auto& c : arch) c = (char)std::tolower((unsigned char)c);

    const bool is_qwen   = (arch.find("qwen3") != std::string::npos) ||
                           (arch.find("qwen2") != std::string::npos);
    const bool is_gemma3 = (arch.find("gemma3") != std::string::npos);
    const bool is_gemma4 = (arch.find("gemma4") != std::string::npos);

    ModelConfig cfg{};
    if (is_qwen || is_gemma3 || is_gemma4) {
        cfg.hidden_size       = g.embedding_length;
        cfg.intermediate_size = g.feed_forward_length;
        cfg.n_layers          = g.block_count;
        cfg.n_heads           = g.attention_head_count;
        cfg.n_kv_heads        = g.attention_head_count_kv;
        cfg.head_dim          = g.attention_key_length > 0
                                ? g.attention_key_length
                                : (g.attention_head_count > 0
                                       ? g.embedding_length / g.attention_head_count : 128u);
        cfg.vocab_size        = static_cast<uint32_t>(g.tokens.size());
        cfg.rope_theta        = g.rope_freq_base > 0.0f ? g.rope_freq_base : 500000.0f;
        cfg.rope_theta_swa    = cfg.rope_theta;
        cfg.rms_norm_eps      = g.layer_norm_rms_epsilon > 0.0f ? g.layer_norm_rms_epsilon : 1e-5f;
        cfg.logit_scale       = g.logit_scale_kv > 0.0f ? g.logit_scale_kv : 1.0f;
        cfg.logit_softcap     = g.final_logit_softcapping;   // 0 = выключен
        cfg.d2t_size          = 0;                            // DFlash-драфтер только для Muse
        cfg.dflash_softcap_post = 0;
        for (int i = 0; i < 5; ++i) cfg.target_layers[i] = 0;

        if (is_qwen) {
            // Qwen 2.5 / Qwen 3: все слои Global, без SWA, без attn_gate, без post_norm.
            cfg.global_layer_mask = ~0ULL;
            cfg.swa_window = 0;
            // spec: "для qwen3 выставить ARCH_HAS_QK_NORM"; qwen2 QK-norm не имеет.
            cfg.arch_flags = (arch.find("qwen3") != std::string::npos) ? ARCH_HAS_QK_NORM : 0u;
        } else if (is_gemma4) {
            // v1.05 gemma4 (31B): Global 512/4 @ theta=1e6; SWA 256/16 @ theta=1e4;
            // softcap=30, swa_window=1024. Per-layer n_kv_heads/mask — из массивов
            // (head_count_kv, sliding_window_pattern); fallback — дамп + паттерн 5:1.
            // v1.20: ARCH_UNIFIED_GLOBAL_KV (Global-слои: attn_v.weight отсутствует в
            // GGUF, используется attn_k.weight для K и V) + Proportional RoPE.
            cfg.arch_flags = ARCH_FFN_GEGLU | ARCH_EMBD_SCALE_SQRT |
                             ARCH_HAS_POST_NORM | ARCH_HAS_QK_NORM |
                             ARCH_UNIFIED_GLOBAL_KV | ARCH_V_NORM;
            cfg.swa_window = g.sliding_window > 0 ? g.sliding_window : 1024u;
            if (cfg.logit_softcap <= 0.0f) cfg.logit_softcap = 30.0f;
            cfg.head_dim_swa   = 256u;     // gemma4-31B дамп: head_dim SWA-слоёв.
            cfg.rope_theta_swa = 10000.0f; // gemma4-31B дамп: rope_theta SWA-слоёв.
            // v1.20: Proportional RoPE — Global-слои вращают только первые rotary_dim
            // координат (gemma-4-31B-it-UD-Q4_K_XL: partial_rotary_factor=0.25 -> 128 из 512).
            // Гранулярность 128 (суб-блоки ядра); SWA-слои вращают все head_dim_swa
            // координат (rotary_dim_swa = 0 = full).
            if (g.partial_rotary_factor > 0.0f && g.partial_rotary_factor < 1.0f) {
                uint32_t rd = static_cast<uint32_t>(g.partial_rotary_factor * static_cast<float>(cfg.head_dim) + 0.5f);
                rd = ((rd + 127u) / 128u) * 128u;  // округление вверх до кратности 128
                if (rd > 0u && rd < cfg.head_dim) cfg.rotary_dim = rd;
            }
            const uint32_t nl = cfg.n_layers;
            const bool have_pat = (g.sliding_window_pattern.size() >= nl && nl > 0);
            uint64_t mask = 0;
            for (uint32_t i = 0; i < nl && i < 64; ++i) {
                const bool is_swa = have_pat ? (g.sliding_window_pattern[i] != 0u) : ((i % 6) != 5);
                if (!is_swa) mask |= (1ULL << i);   // Global -> бит 1
            }
            cfg.global_layer_mask = mask;
            cfg.n_kv_heads_swa = 0;
            if (g.head_count_kv_arr.size() >= nl && nl > 0) {
                for (uint32_t i = 0; i < nl; ++i) {
                    const bool is_swa = have_pat ? (g.sliding_window_pattern[i] != 0u) : ((i % 6) != 5);
                    if (!is_swa) { cfg.n_kv_heads = g.head_count_kv_arr[i]; break; }
                }
                for (uint32_t i = 0; i < nl; ++i) {
                    const bool is_swa = have_pat ? (g.sliding_window_pattern[i] != 0u) : ((i % 6) != 5);
                    if (is_swa) { cfg.n_kv_heads_swa = g.head_count_kv_arr[i]; break; }
                }
            }
            if (cfg.n_kv_heads_swa == 0) cfg.n_kv_heads_swa = 16u;  // fallback дампа.
        } else {  // gemma3
            cfg.arch_flags = ARCH_FFN_GEGLU | ARCH_EMBD_SCALE_SQRT | ARCH_NORM_PLUS1 |
                             ARCH_HAS_POST_NORM | ARCH_HAS_QK_NORM;
            cfg.swa_window = g.sliding_window > 0 ? g.sliding_window : 1024u;
            // Паттерн слоёв 5:1 -> (i % 6) == 5 -> Global
            uint64_t mask = 0;
            for (uint32_t i = 0; i < cfg.n_layers; ++i)
                if ((i % 6) == 5) mask |= (1ULL << i);
            cfg.global_layer_mask = mask;
        }
    } else {
        // Неизвестная архитектура / Muse-Glimmer: проверенные дефолты (v1-совместимость).
        cfg = ModelConfig::default_muse_glimmer();
        std::cerr << "[gguf2glim] WARNING: unknown architecture '" << g.architecture
                  << "' — using Muse-Glimmer defaults\n";
    }
    return cfg;
}

static uint32_t read_gguf_value(std::istream& f, uint32_t type, std::vector<uint8_t>& out) {
    switch (type) {
        case 0: { // UINT8
            uint8_t v; f.read(reinterpret_cast<char*>(&v), 1);
            out.clear(); out.push_back(v);
            return 1;
        }
        case 1: { // INT8
            int8_t v; f.read(reinterpret_cast<char*>(&v), 1);
            out.clear(); out.push_back(static_cast<uint8_t>(v));
            return 1;
        }
        case 2: { // UINT16
            uint16_t v; f.read(reinterpret_cast<char*>(&v), 2);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 2);
            return 2;
        }
        case 3: { // INT16
            int16_t v; f.read(reinterpret_cast<char*>(&v), 2);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 2);
            return 2;
        }
        case 4: { // UINT32
            uint32_t v; f.read(reinterpret_cast<char*>(&v), 4);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 4);
            return 4;
        }
        case 5: { // INT32
            int32_t v; f.read(reinterpret_cast<char*>(&v), 4);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 4);
            return 4;
        }
        case 6: { // FLOAT32
            float v; f.read(reinterpret_cast<char*>(&v), 4);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 4);
            return 4;
        }
        case 7: { // BOOL
            uint8_t v; f.read(reinterpret_cast<char*>(&v), 1);
            out.clear(); out.push_back(v);
            return 1;
        }
        case 8: { // STRING
            uint64_t len; f.read(reinterpret_cast<char*>(&len), 8);
            out.resize(len);
            f.read(reinterpret_cast<char*>(out.data()), len);
            return 8 + len;
        }
        case 9: { // ARRAY
            uint32_t elem_type; f.read(reinterpret_cast<char*>(&elem_type), 4);
            uint64_t count; f.read(reinterpret_cast<char*>(&count), 8);
            std::vector<uint8_t> result;
            for (uint64_t i = 0; i < count; ++i) {
                std::vector<uint8_t> elem;
                read_gguf_value(f, elem_type, elem);
                // For STRING arrays, prepend length
                if (elem_type == 8) {
                    uint64_t len = elem.size();
                    result.insert(result.end(), reinterpret_cast<uint8_t*>(&len), reinterpret_cast<uint8_t*>(&len) + 8);
                }
                result.insert(result.end(), elem.begin(), elem.end());
            }
            out = std::move(result);
            return 4 + 8 + out.size();
        }
        case 10: { // UINT64
            uint64_t v; f.read(reinterpret_cast<char*>(&v), 8);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 8);
            return 8;
        }
        case 11: { // INT64
            int64_t v; f.read(reinterpret_cast<char*>(&v), 8);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 8);
            return 8;
        }
        case 12: { // FLOAT64
            double v; f.read(reinterpret_cast<char*>(&v), 8);
            out.clear();
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + 8);
            return 8;
        }
        default:
            std::cerr << "[gguf2glim] ERROR: unknown GGUF type " << type << "\n";
            return 0;
    }
}

static bool parse_gguf(const std::string& path, GGUFFile& gguf) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "[gguf2glim] ERROR: cannot open " << path << "\n";
        return false;
    }

    // Read header
    GGUFHeader header;
    f.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (std::memcmp(header.magic, "GGUF", 4) != 0) {
        std::cerr << "[gguf2glim] ERROR: bad GGUF magic\n";
        return false;
    }
    if (header.version != 2 && header.version != 3) {
        std::cerr << "[gguf2glim] ERROR: unsupported GGUF version " << header.version << "\n";
        return false;
    }

    // Read KV metadata
    for (uint64_t i = 0; i < header.kv_count; ++i) {
        std::vector<uint8_t> key_buf;
        read_gguf_value(f, 8, key_buf);  // key is always STRING
        std::string key(key_buf.begin(), key_buf.end());

        uint32_t type;
        f.read(reinterpret_cast<char*>(&type), 4);

        std::vector<uint8_t> value;
        read_gguf_value(f, type, value);

        if (key == "tokenizer.ggml.tokens" && type == 9) {
            // Array of strings
            size_t pos = 0;
            while (pos < value.size()) {
                uint64_t len;
                std::memcpy(&len, value.data() + pos, 8);
                pos += 8;
                gguf.tokens.emplace_back(reinterpret_cast<const char*>(value.data() + pos), len);
                pos += len;
            }
        } else if (key == "tokenizer.ggml.merges" && type == 9) {
            size_t pos = 0;
            while (pos < value.size()) {
                uint64_t len;
                std::memcpy(&len, value.data() + pos, 8);
                pos += 8;
                gguf.merges.emplace_back(reinterpret_cast<const char*>(value.data() + pos), len);
                pos += len;
            }
        } else if (key == "tokenizer.ggml.bos_token_id" && type == 4) {
            std::memcpy(&gguf.bos_id, value.data(), 4);
        } else if (key == "tokenizer.ggml.eos_token_id" && type == 4) {
            std::memcpy(&gguf.eos_id, value.data(), 4);
        } else if (key == "tokenizer.ggml.eot_token_id" && type == 4) {
            std::memcpy(&gguf.eot_id, value.data(), 4);
        } else if (key == "tokenizer.ggml.eom_token_id" && type == 4) {
            std::memcpy(&gguf.eom_id, value.data(), 4);
        } else if (key == "tokenizer.ggml.pad_token_id" && type == 4) {
            std::memcpy(&gguf.pad_id, value.data(), 4);
        } else if (key == "general.alignment" && type == 4) {
            std::memcpy(&gguf.alignment, value.data(), 4);
        }
        // ---- v1.00: architecture metadata extraction (suffix-match, arch-agnostic) ----
        else if (key == "general.architecture" && type == 8) {
            gguf.architecture.assign(value.begin(), value.end());
        }
        else if (kv_ends_with(key, ".embedding_length")) {
            kv_get_u32(value, type, gguf.embedding_length);
        }
        else if (kv_ends_with(key, ".feed_forward_length")) {
            kv_get_u32(value, type, gguf.feed_forward_length);
        }
        else if (kv_ends_with(key, ".block_count")) {
            kv_get_u32(value, type, gguf.block_count);
        }
        else if (kv_ends_with(key, ".attention.head_count_kv")) {
            if (type == 9) {
                // v1.05 gemma4: per-layer array (4-byte elements). Сохраняем массив + скалярный fallback.
                gguf.head_count_kv_arr.clear();
                for (size_t p = 0; p + 4 <= value.size(); p += 4) {
                    uint32_t v; std::memcpy(&v, value.data() + p, 4);
                    gguf.head_count_kv_arr.push_back(v);
                }
                if (!gguf.head_count_kv_arr.empty())
                    gguf.attention_head_count_kv = gguf.head_count_kv_arr.front();
            } else {
                kv_get_u32(value, type, gguf.attention_head_count_kv);
            }
        }
        else if (kv_ends_with(key, ".attention.sliding_window_pattern")) {
            if (type == 9) {
                // v1.05 gemma4: per-layer bool array (1 byte / элемент, 0/1).
                gguf.sliding_window_pattern.clear();
                gguf.sliding_window_pattern.reserve(value.size());
                for (size_t p = 0; p < value.size(); ++p)
                    gguf.sliding_window_pattern.push_back(value[p] ? 1u : 0u);
            }
        }
        else if (kv_ends_with(key, ".attention.partial_rotary_factor")) {
            // v1.20 gemma4: Proportional RoPE — доля координат головы, которым
            // применяется вращение (gemma-4-31B-it: 0.25 -> 128 из 512 на Global-слоях).
            kv_get_f32(value, type, gguf.partial_rotary_factor);
        }
        else if (kv_ends_with(key, ".attention.head_count")) {
            kv_get_u32(value, type, gguf.attention_head_count);
        }
        else if (kv_ends_with(key, ".attention.key_length")) {
            kv_get_u32(value, type, gguf.attention_key_length);
        }
        else if (kv_ends_with(key, ".rope.freq_base")) {
            kv_get_f32(value, type, gguf.rope_freq_base);
        }
        else if (kv_ends_with(key, ".attention.sliding_window")) {
            kv_get_u32(value, type, gguf.sliding_window);
        }
        else if (kv_ends_with(key, ".attention.layer_norm_rms_epsilon")) {
            kv_get_f32(value, type, gguf.layer_norm_rms_epsilon);
        }
        else if (kv_ends_with(key, ".final_logit_softcapping")) {
            kv_get_f32(value, type, gguf.final_logit_softcapping);
        }
        else if (kv_ends_with(key, ".logit_scale")) {
            kv_get_f32(value, type, gguf.logit_scale_kv);
        }
    }

    // Read tensor info
    gguf.tensors.resize(header.tensor_count);
    for (uint64_t i = 0; i < header.tensor_count; ++i) {
        std::vector<uint8_t> name_buf;
        read_gguf_value(f, 8, name_buf);
        gguf.tensors[i].name.assign(name_buf.begin(), name_buf.end());

        uint32_t n_dims;
        f.read(reinterpret_cast<char*>(&n_dims), 4);
        gguf.tensors[i].n_dims = n_dims;
        for (uint32_t d = 0; d < n_dims; ++d) {
            f.read(reinterpret_cast<char*>(&gguf.tensors[i].shape[d]), 8);
        }

        uint32_t ggml_type;
        f.read(reinterpret_cast<char*>(&ggml_type), 4);
        gguf.tensors[i].ggml_type = ggml_type;

        uint64_t offset;
        f.read(reinterpret_cast<char*>(&offset), 8);
        gguf.tensors[i].offset = offset;
    }

    // Compute data offset (aligned)
    uint64_t current_pos = f.tellg();
    gguf.data_offset = (current_pos + gguf.alignment - 1) & ~(gguf.alignment - 1);

    f.close();
    return true;
}

// ============================================================================
// Export tokenizer: vocab.bin + merges.bin (exact format from src/tokenizer.hpp)
// ============================================================================

static void export_tokenizer(const std::string& out_dir,
                             const std::vector<std::string>& tokens,
                             const std::vector<std::string>& merges,
                             uint32_t bos_id, uint32_t eos_id,
                             uint32_t eot_id, uint32_t eom_id, uint32_t pad_id) {
    // vocab.bin: GLVC magic(4s) vocab_size(u32) bos(u32) eos(u32),
    //            then vocab_size x (score f32, len u16, bytes)
    {
        std::string path = out_dir + "/vocab.bin";
        std::ofstream f(path, std::ios::binary);
        if (!f) {
            std::cerr << "[gguf2glim] ERROR: cannot open " << path << "\n";
            return;
        }

        f.write("GLVC", 4);
        uint32_t vocab_size = static_cast<uint32_t>(tokens.size());
        f.write(reinterpret_cast<const char*>(&vocab_size), 4);
        f.write(reinterpret_cast<const char*>(&bos_id), 4);
        f.write(reinterpret_cast<const char*>(&eos_id), 4);

        for (const auto& tok : tokens) {
            float score = 0.0f;  // default score
            uint16_t len = static_cast<uint16_t>(tok.size());
            f.write(reinterpret_cast<const char*>(&score), 4);
            f.write(reinterpret_cast<const char*>(&len), 2);
            f.write(tok.data(), len);
        }

        f.close();
        std::cout << "[gguf2glim] Exported vocab.bin (" << vocab_size << " tokens)\n";
    }

    // merges.bin: GLMR magic(4s) num_merges(u32) bos(u32) eos(u32) eot(u32) pad(u32),
    //             then num_merges x (len u16, bytes "A B")
    {
        std::string path = out_dir + "/merges.bin";
        std::ofstream f(path, std::ios::binary);
        if (!f) {
            std::cerr << "[gguf2glim] ERROR: cannot open " << path << "\n";
            return;
        }

        f.write("GLMR", 4);
        uint32_t num_merges = static_cast<uint32_t>(merges.size());
        f.write(reinterpret_cast<const char*>(&num_merges), 4);
        f.write(reinterpret_cast<const char*>(&bos_id), 4);
        f.write(reinterpret_cast<const char*>(&eos_id), 4);
        f.write(reinterpret_cast<const char*>(&eot_id), 4);
        f.write(reinterpret_cast<const char*>(&pad_id), 4);

        for (const auto& merge : merges) {
            uint16_t len = static_cast<uint16_t>(merge.size());
            f.write(reinterpret_cast<const char*>(&len), 2);
            f.write(merge.data(), len);
        }

        f.close();
        std::cout << "[gguf2glim] Exported merges.bin (" << num_merges << " merges)\n";
    }
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::string input_path, draft_path, out_dir, mode = "tp";
    int pp_split = -1;
    int threads = std::thread::hardware_concurrency();

    // Parse CLI arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (arg == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--pp-split" && i + 1 < argc) pp_split = std::atoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (arg == "--help") {
            std::cout << "Usage: gguf2glim --input <model.gguf> [--draft <draft.gguf>] --out-dir <dir> "
                      << "[--mode tp|pp] [--pp-split <layer>] [--threads <N>]\n";
            return 0;
        }
    }

    if (input_path.empty() || out_dir.empty()) {
        std::cerr << "ERROR: --input and --out-dir are required\n";
        return 1;
    }

    // v1.05: автоматически создать выходную директорию, если её ещё нет.
    {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            std::cerr << "[gguf2glim] ERROR: cannot create out-dir '" << out_dir
                      << "': " << ec.message() << "\n";
            return 1;
        }
    }

    std::cout << "[gguf2glim] Input: " << input_path << "\n";
    std::cout << "[gguf2glim] Output dir: " << out_dir << "\n";
    std::cout << "[gguf2glim] Mode: " << mode << "\n";
    std::cout << "[gguf2glim] Threads: " << threads << "\n";

    // Parse GGUF
    GGUFFile gguf;
    if (!parse_gguf(input_path, gguf)) {
        std::cerr << "[gguf2glim] ERROR: failed to parse GGUF\n";
        return 1;
    }

    // v1.00: build universal ModelConfig from architecture metadata (.glim v2)
    glimmer::ModelConfig model_cfg = build_model_config(gguf);
    std::cout << "[gguf2glim] arch='" << gguf.architecture << "' -> ModelConfig{"
              << "hidden=" << model_cfg.hidden_size
              << ", inter=" << model_cfg.intermediate_size
              << ", layers=" << model_cfg.n_layers
              << ", heads=" << model_cfg.n_heads
              << ", kv_heads=" << model_cfg.n_kv_heads
              << ", head_dim=" << model_cfg.head_dim
              << ", vocab=" << model_cfg.vocab_size
              << ", swa=" << model_cfg.swa_window
              << ", flags=0x" << std::hex << model_cfg.arch_flags << std::dec << "}\n";

    std::cout << "[gguf2glim] Parsed " << gguf.tensors.size() << " tensors, " 
              << gguf.tokens.size() << " tokens, " << gguf.merges.size() << " merges\n";

    // Export tokenizer if tokens are present
    if (!gguf.tokens.empty()) {
        export_tokenizer(out_dir, gguf.tokens, gguf.merges, 
                        gguf.bos_id, gguf.eos_id, gguf.eot_id, gguf.eom_id, gguf.pad_id);
    }

    // Read and convert tensors with TP/PP sharding
    std::ifstream gguf_file(input_path, std::ios::binary);
    if (!gguf_file) {
        std::cerr << "[gguf2glim] ERROR: cannot reopen GGUF for tensor reading\n";
        return 1;
    }

    std::vector<GlimTensor> shard0_tensors, shard1_tensors;
    
    // Tensor routing rules from convert_gguf_to_glim.py
    const std::vector<std::string> col_suf = {"attn_q.weight", "attn_gate.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight"};
    const std::vector<std::string> row_suf = {"attn_output.weight", "ffn_down.weight"};
    const std::vector<std::string> norm_suf = {"attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight", "output_norm.weight"};
    
    for (const auto& tensor_info : gguf.tensors) {
        std::cout << "[gguf2glim] Processing tensor: " << tensor_info.name << "\n";
        
        // Read tensor data
        gguf_file.seekg(gguf.data_offset + tensor_info.offset);
        size_t num_elements = 1;
        for (uint32_t d = 0; d < tensor_info.n_dims; ++d) {
            num_elements *= tensor_info.shape[d];
        }
        
        std::vector<uint8_t> raw_data(ggml_tensor_bytes(tensor_info.ggml_type, num_elements));
        gguf_file.read(reinterpret_cast<char*>(raw_data.data()), raw_data.size());
        
        // Dequantize to float32
        std::vector<float> float_data(num_elements);
        dequantize_row(raw_data.data(), float_data.data(), num_elements, tensor_info.ggml_type);
        
        // Determine tensor type and shard appropriately
        bool is_norm = false;
        for (const auto& suf : norm_suf) {
            if (tensor_info.name.find(suf) != std::string::npos) {
                is_norm = true;
                break;
            }
        }
        
        if (is_norm || tensor_info.n_dims == 1) {
            // 1D norms: copy to both shards as F32
            GlimTensor gt;
            gt.name = tensor_info.name;
            gt.dtype = 0;  // F32
            gt.rows = 1;
            gt.cols = num_elements;
            gt.data.resize(num_elements * 4);
            std::memcpy(gt.data.data(), float_data.data(), num_elements * 4);
            shard0_tensors.push_back(gt);
            shard1_tensors.push_back(gt);
        } else {
            // 2D matrices: split based on suffix
            uint32_t rows = tensor_info.shape[0];
            uint32_t cols = tensor_info.n_dims > 1 ? tensor_info.shape[1] : 1;
            
            bool is_col_split = false;
            for (const auto& suf : col_suf) {
                if (tensor_info.name.find(suf) != std::string::npos) {
                    is_col_split = true;
                    break;
                }
            }
            
            bool is_row_split = false;
            for (const auto& suf : row_suf) {
                if (tensor_info.name.find(suf) != std::string::npos) {
                    is_row_split = true;
                    break;
                }
            }

            // v1.25: GGUF хранит 2D-матрицы как [in, out] (ne0 = in_features, ne1 = out_features);
            // GEMM-ядра движка индексируют W как [rows=out, cols=in] row-major
            // (W + row*(cols/64) + blk), embedding-lookup ожидает [vocab, hidden].
            // Референсный конвертер (tools/convert_gguf_to_glim.py, проверен на железе
            // Muse-Glimmer) транспонирует перед разбиением:
            //   col_suf (attn_q/gate/k/v, ffn_gate/up): (hidden, X) -> (X, hidden), split по строкам (выходам);
            //   row_suf (attn_output, ffn_down):        (X, hidden) -> (hidden, X), split по столбцам;
            //   token_embd.weight:                      (hidden, vocab) -> (vocab, hidden), split по vocab.
            // output.weight (untied, напр. Qwen3) уже (vocab, hidden) — default row-split, без транспонирования.
            const float* src = float_data.data();
            std::vector<float> tbuf;
            const uint32_t hidden = model_cfg.hidden_size;
            const bool is_token_embd = (tensor_info.name == "token_embd.weight");
            bool do_transpose = false;
            if (is_token_embd || is_col_split) do_transpose = (rows == hidden && cols != hidden);
            else if (is_row_split)             do_transpose = (cols == hidden && rows != hidden);
            if (do_transpose) {
                tbuf.resize(float_data.size());
                for (uint32_t i = 0; i < rows; ++i)
                    for (uint32_t j = 0; j < cols; ++j)
                        tbuf[j * rows + i] = float_data[i * cols + j];
                std::swap(rows, cols);
                src = tbuf.data();
            }

            if (is_col_split || is_token_embd) {
                // v1.25: после транспонирования это [X_out, hidden] — split по строкам (выходам):
                // первая половина строк (голов / vocab) — shard0, вторая — shard1.
                uint32_t half_rows = rows / 2;

                GlimTensor gt0, gt1;
                gt0.name = tensor_info.name;
                gt0.dtype = 2;  // Q4_W64
                gt0.rows = half_rows;
                gt0.cols = cols;

                gt1.name = tensor_info.name;
                gt1.dtype = 2;  // Q4_W64
                gt1.rows = rows - half_rows;
                gt1.cols = cols;

                // Quantize top half
                std::vector<uint8_t> blocks0(half_rows * ((cols + 63) / 64) * 34);
                for (uint32_t r = 0; r < half_rows; ++r) {
                    quantize_row_q4_w64(src + r * cols, blocks0.data() + r * ((cols + 63) / 64) * 34, cols);
                }
                gt0.data = std::move(blocks0);

                // Quantize bottom half
                std::vector<uint8_t> blocks1((rows - half_rows) * ((cols + 63) / 64) * 34);
                for (uint32_t r = 0; r < rows - half_rows; ++r) {
                    quantize_row_q4_w64(src + (half_rows + r) * cols, blocks1.data() + r * ((cols + 63) / 64) * 34, cols);
                }
                gt1.data = std::move(blocks1);

                shard0_tensors.push_back(gt0);
                shard1_tensors.push_back(gt1);
            } else if (is_row_split) {
                // v1.25: после транспонирования это [hidden, X_in] — split по столбцам
                // (входная размерность): первая половина столбцов (голов / входов FFN) —
                // shard0, вторая — shard1. Блоки Q4_W64 выровнены (X_in кратно 128).
                uint32_t half_cols = cols / 2;

                GlimTensor gt0, gt1;
                gt0.name = tensor_info.name;
                gt0.dtype = 2;  // Q4_W64
                gt0.rows = rows;
                gt0.cols = half_cols;

                gt1.name = tensor_info.name;
                gt1.dtype = 2;  // Q4_W64
                gt1.rows = rows;
                gt1.cols = cols - half_cols;

                // Quantize left half
                std::vector<uint8_t> blocks0(rows * ((half_cols + 63) / 64) * 34);
                for (uint32_t r = 0; r < rows; ++r) {
                    quantize_row_q4_w64(src + r * cols, blocks0.data() + r * ((half_cols + 63) / 64) * 34, half_cols);
                }
                gt0.data = std::move(blocks0);

                // Quantize right half
                std::vector<uint8_t> blocks1(rows * (((cols - half_cols) + 63) / 64) * 34);
                for (uint32_t r = 0; r < rows; ++r) {
                    quantize_row_q4_w64(src + r * cols + half_cols, blocks1.data() + r * (((cols - half_cols) + 63) / 64) * 34, cols - half_cols);
                }
                gt1.data = std::move(blocks1);

                shard0_tensors.push_back(gt0);
                shard1_tensors.push_back(gt1);
            } else {
                // Default: treat as row split
                uint32_t half_rows = rows / 2;
                
                GlimTensor gt0, gt1;
                gt0.name = tensor_info.name;
                gt0.dtype = 2;  // Q4_W64
                gt0.rows = half_rows;
                gt0.cols = cols;
                
                gt1.name = tensor_info.name;
                gt1.dtype = 2;  // Q4_W64
                gt1.rows = rows - half_rows;
                gt1.cols = cols;
                
                std::vector<uint8_t> blocks0(half_rows * ((cols + 63) / 64) * 34);
                for (uint32_t r = 0; r < half_rows; ++r) {
                    quantize_row_q4_w64(src + r * cols, blocks0.data() + r * ((cols + 63) / 64) * 34, cols);
                }
                gt0.data = std::move(blocks0);
                
                std::vector<uint8_t> blocks1((rows - half_rows) * ((cols + 63) / 64) * 34);
                for (uint32_t r = 0; r < rows - half_rows; ++r) {
                    quantize_row_q4_w64(src + (half_rows + r) * cols, blocks1.data() + r * ((cols + 63) / 64) * 34, cols);
                }
                gt1.data = std::move(blocks1);
                
                shard0_tensors.push_back(gt0);
                shard1_tensors.push_back(gt1);
            }
        }
    }

    gguf_file.close();

    // v1.20: Unified KV (Gemma 4 Global-слои 5, 11, 17, ..., 59) — в GGUF отсутствует
    // blk.<i>.attn_v.weight (используется общий тензор blk.<i>.attn_k.weight для K и V).
    // При ARCH_UNIFIED_GLOBAL_KV дублируем attn_k как attn_v (те же данные/размер),
    // чтобы движок читал оба тензора без ветвлений. Движок дополнительно алиасит
    // указатель в load_shard (safety-net для .glim без attn_v).
    if (model_cfg.has(glimmer::ARCH_UNIFIED_GLOBAL_KV)) {
        auto duplicate_unified_kv = [](std::vector<GlimTensor>& vec, uint32_t n_layers) {
            for (uint32_t i = 0; i < n_layers; ++i) {
                std::string vname = "blk." + std::to_string(i) + ".attn_v.weight";
                std::string kname = "blk." + std::to_string(i) + ".attn_k.weight";
                bool has_v = false;
                const GlimTensor* kt = nullptr;
                for (const auto& t : vec) {
                    if (t.name == vname) { has_v = true; break; }
                    if (t.name == kname) kt = &t;
                }
                if (!has_v && kt != nullptr) {
                    GlimTensor vt = *kt;   // копия данных КВАРТИРОВАННОГО тензора
                    vt.name = vname;
                    vec.push_back(std::move(vt));
                    std::cerr << "[gguf2glim] Unified KV: blk." << i
                              << ".attn_v.weight <- attn_k.weight (copy)\n";
                }
            }
        };
        duplicate_unified_kv(shard0_tensors, model_cfg.n_layers);
        duplicate_unified_kv(shard1_tensors, model_cfg.n_layers);
    }

    // Write .glim files based on mode
    if (mode == "pp") {
        // PP=2 mode: split by layers
        int split_layer = (pp_split >= 0) ? pp_split : 26;  // Default: 26 for 52 layers
        
        std::vector<GlimTensor> pp0_tensors, pp1_tensors;
        
        // Add token_embd to pp0 (full matrix, no split)
        for (const auto& t : shard0_tensors) {
            if (t.name == "token_embd.weight") {
                pp0_tensors.push_back(t);
            }
        }
        
        // Add layers 0..split_layer-1 to pp0, split_layer..end to pp1
        for (const auto& t : shard0_tensors) {
            if (t.name.find("blk.") == 0) {
                // Extract layer number
                int layer_num = std::stoi(t.name.substr(4, t.name.find('.', 4) - 4));
                if (layer_num < split_layer) {
                    pp0_tensors.push_back(t);
                } else {
                    pp1_tensors.push_back(t);
                }
            }
        }
        
        // Add output_norm and output.weight to pp1
        for (const auto& t : shard0_tensors) {
            if (t.name == "output_norm.weight" || t.name == "output.weight") {
                pp1_tensors.push_back(t);
            }
        }
        
        write_glim_file(out_dir + "/pp_shard0.glim", 0, 2, split_layer, pp0_tensors, &model_cfg);
        write_glim_file(out_dir + "/pp_shard1.glim", 1, 2, model_cfg.n_layers - split_layer, pp1_tensors, &model_cfg);
    } else {
        // TP=2 mode (default)
        write_glim_file(out_dir + "/main_shard0.glim", 0, 2, 1, shard0_tensors, &model_cfg);
        write_glim_file(out_dir + "/main_shard1.glim", 1, 2, 1, shard1_tensors, &model_cfg);
    }

    // Handle draft model if provided
    if (!draft_path.empty()) {
        std::cout << "[gguf2glim] Processing draft model: " << draft_path << "\n";
        
        GGUFFile draft_gguf;
        if (!parse_gguf(draft_path, draft_gguf)) {
            std::cerr << "[gguf2glim] ERROR: failed to parse draft GGUF\n";
            return 1;
        }
        
        std::ifstream draft_file(draft_path, std::ios::binary);
        if (!draft_file) {
            std::cerr << "[gguf2glim] ERROR: cannot reopen draft GGUF\n";
            return 1;
        }
        
        std::vector<GlimTensor> dflash_tensors;
        
        for (const auto& tensor_info : draft_gguf.tensors) {
            std::cout << "[gguf2glim] Processing draft tensor: " << tensor_info.name << "\n";
            
            draft_file.seekg(draft_gguf.data_offset + tensor_info.offset);
            size_t num_elements = 1;
            for (uint32_t d = 0; d < tensor_info.n_dims; ++d) {
                num_elements *= tensor_info.shape[d];
            }
            
            std::vector<uint8_t> raw_data(ggml_tensor_bytes(tensor_info.ggml_type, num_elements));
            draft_file.read(reinterpret_cast<char*>(raw_data.data()), raw_data.size());
            
            std::vector<float> float_data(num_elements);
            dequantize_row(raw_data.data(), float_data.data(), num_elements, tensor_info.ggml_type);
            
            GlimTensor gt;
            gt.name = tensor_info.name;
            
            // Determine dtype based on tensor name and shape
            // v2.4.0: conv_base must be F32 (was incorrectly Q4_W64 with cols=2 -> 0-byte blocks)
            if (tensor_info.name.find("norm") != std::string::npos ||
                tensor_info.name.find("conv_base") != std::string::npos) {
                gt.dtype = 0;  // F32 for norms and conv_base
            } else if (tensor_info.name.find("mask_embd") != std::string::npos) {
                gt.dtype = 1;  // F16 for mask_embd
            } else if (tensor_info.name.find("conv_proj") != std::string::npos || 
                       tensor_info.name.find("selector_hidden") != std::string::npos) {
                gt.dtype = 1;  // F16 for conv_proj and selector_hidden
            } else if (tensor_info.n_dims != 2) {
                gt.dtype = 0;  // F32 for all 1D and 3D tensors (mirrors convert_dflash_to_glim.py)
            } else {
                gt.dtype = 2;  // Q4_W64 for 2D matrices
            }
            
            if (gt.dtype == 0) {
                // F32 — полный дамп float_data; метаданные формы как в convert_dflash_to_glim.py:
                // 3D -> (shape[0], shape[1]*shape[2]), иначе (1, num_elements)
                if (tensor_info.n_dims == 3) {
                    gt.rows = tensor_info.shape[0];
                    gt.cols = tensor_info.shape[1] * tensor_info.shape[2];
                } else {
                    gt.rows = 1;
                    gt.cols = num_elements;
                }
                gt.data.resize(num_elements * 4);
                std::memcpy(gt.data.data(), float_data.data(), num_elements * 4);
            } else if (gt.dtype == 1) {
                // F16
                gt.rows = 1;
                gt.cols = num_elements;
                gt.data.resize(num_elements * 2);
                for (size_t i = 0; i < num_elements; ++i) {
                    uint16_t fp16 = float_to_fp16_bits(float_data[i]);
                    std::memcpy(&gt.data[i * 2], &fp16, 2);
                }
            } else {
                // Q4_W64
                uint32_t rows = tensor_info.shape[0];
                uint32_t cols = tensor_info.n_dims > 1 ? tensor_info.shape[1] : 1;
                gt.rows = rows;
                gt.cols = cols;
                
                std::vector<uint8_t> blocks(rows * ((cols + 63) / 64) * 34);
                for (uint32_t r = 0; r < rows; ++r) {
                    quantize_row_q4_w64(&float_data[r * cols], blocks.data() + r * ((cols + 63) / 64) * 34, cols);
                }
                gt.data = std::move(blocks);
            }
            
            dflash_tensors.push_back(gt);
        }
        
        draft_file.close();
        
        write_glim_file(out_dir + "/dflash_gpu0.glim", 0, 1, 1, dflash_tensors);
    }

    std::cout << "[gguf2glim] Conversion complete\n";

    return 0;
}