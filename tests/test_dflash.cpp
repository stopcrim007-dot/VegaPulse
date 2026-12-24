#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include "dflash.hpp"

// Тест DFlashDrafter: загрузка весов, encode, inject, decode_block, замер латентности.
// Запуск: timeout 30s ./test_dflash [--weights /work/weights]

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string weights_dir = "/work/weights";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weights_dir = argv[++i];
    }

    printf("=== DFlashDrafter Test ===\n");
    printf("Weights dir: %s\n", weights_dir.c_str());

    // 1. Загрузка драфтера
    glimmer::DFlashDrafter drafter;
    drafter.load(weights_dir + "/dflash_gpu0.glim");
    drafter.init(0);

    // 2. Синтетические входные данные (для теста без полной модели)
    const int NUM_TARGET_LAYERS = 5;
    std::vector<__half> target_feats(NUM_TARGET_LAYERS * glimmer::HIDDEN_SIZE);
    for (auto& v : target_feats) v = __float2half(static_cast<float>(rand() % 1000) / 1000.0f);

    std::vector<__half> anchor_embd(glimmer::HIDDEN_SIZE);
    for (auto& v : anchor_embd) v = __float2half(static_cast<float>(rand() % 1000) / 1000.0f);

    std::vector<__half> mask_embd(glimmer::HIDDEN_SIZE);
    for (auto& v : mask_embd) v = __float2half(static_cast<float>(rand() % 1000) / 1000.0f);

    // 3. Test: encode
    printf("\n[1] Testing encode...\n");
    std::vector<__half> enc_out(glimmer::HIDDEN_SIZE);
    auto t0 = std::chrono::high_resolution_clock::now();
    drafter.encode(target_feats.data(), enc_out.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    double encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("    encode: %.2f ms\n", encode_ms);

    // 4. Test: inject
    printf("\n[2] Testing inject...\n");
    t0 = std::chrono::high_resolution_clock::now();
    drafter.inject(enc_out.data(), 0);
    t1 = std::chrono::high_resolution_clock::now();
    double inject_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("    inject: %.2f ms\n", inject_ms);

    // 5. Test: decode_block
    printf("\n[3] Testing decode_block...\n");
    std::vector<__half> block_embd(glimmer::DFLASH_BLOCK_SIZE * glimmer::HIDDEN_SIZE);
    for (int k = 0; k < glimmer::HIDDEN_SIZE; ++k) {
        block_embd[k] = anchor_embd[k];
    }
    for (int t = 1; t < glimmer::DFLASH_BLOCK_SIZE; ++t) {
        for (int k = 0; k < glimmer::HIDDEN_SIZE; ++k) {
            block_embd[t * glimmer::HIDDEN_SIZE + k] = mask_embd[k];
        }
    }

    std::vector<__half> h_block(glimmer::DFLASH_BLOCK_SIZE * glimmer::HIDDEN_SIZE);
    t0 = std::chrono::high_resolution_clock::now();
    drafter.decode_block(block_embd.data(), h_block.data());
    t1 = std::chrono::high_resolution_clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("    decode_block: %.2f ms\n", decode_ms);

    // 6. Test: compute_gate
    printf("\n[4] Testing compute_gate...\n");
    std::vector<__half> gate(glimmer::DFLASH_BLOCK_SIZE * glimmer::DFLASH_SELECTOR_RANK);
    t0 = std::chrono::high_resolution_clock::now();
    drafter.compute_gate(h_block.data(), gate.data());
    t1 = std::chrono::high_resolution_clock::now();
    double gate_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("    compute_gate: %.2f ms\n", gate_ms);

    // 7. Test: draft_block (полный цикл)
    printf("\n[5] Testing draft_block (full cycle)...\n");
    t0 = std::chrono::high_resolution_clock::now();
    auto draft_tokens = drafter.draft_block(target_feats.data(), anchor_embd.data(), mask_embd.data(), 0);
    t1 = std::chrono::high_resolution_clock::now();
    double draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("    draft_block: %.2f ms\n", draft_ms);
    printf("    Draft tokens: %zu tokens\n", draft_tokens.size());
    for (size_t i = 0; i < std::min(draft_tokens.size(), size_t(5)); ++i) {
        printf("      [%zu] = %d\n", i, draft_tokens[i]);
    }

    // 8. Итоги
    printf("\n=== Summary ===\n");
    printf("Encode:        %.2f ms\n", encode_ms);
    printf("Inject:        %.2f ms\n", inject_ms);
    printf("Decode block:  %.2f ms\n", decode_ms);
    printf("Compute gate:  %.2f ms\n", gate_ms);
    printf("Draft block:   %.2f ms (total)\n", draft_ms);
    printf("Draft tokens:  %zu\n", draft_tokens.size());

    drafter.destroy();
    printf("\n=== Test PASSED ===\n");
    return 0;
}
