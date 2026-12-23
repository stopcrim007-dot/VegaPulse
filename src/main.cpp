#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <chrono>
#include "engine.hpp"

struct Vocab {
    uint32_t vocab_size = 0;
    uint32_t bos_id = 200000;
    uint32_t eos_id = 200001;
    std::vector<std::string> id_to_str;

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[vocab] Cannot open %s\n", path.c_str()); std::exit(1); }
        char magic[4];
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&vocab_size), 4);
        f.read(reinterpret_cast<char*>(&bos_id), 4);
        f.read(reinterpret_cast<char*>(&eos_id), 4);
        id_to_str.resize(vocab_size);

        for (uint32_t i = 0; i < vocab_size; ++i) {
            float score = 0.0f;
            uint16_t len = 0;
            f.read(reinterpret_cast<char*>(&score), 4);
            f.read(reinterpret_cast<char*>(&len), 2);
            id_to_str[i].resize(len);
            if (len > 0) f.read(&id_to_str[i][0], len);
        }
        printf("[vocab] Loaded %u tokens (bos=%u, eos=%u)\n", vocab_size, bos_id, eos_id);
    }

    std::string decode_token(int id) const {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) return "";
        std::string s = id_to_str[id];
        size_t pos = 0;
        while ((pos = s.find("\xE2\x96\x81", pos)) != std::string::npos) {
            s.replace(pos, 3, " ");
            pos += 1;
        }
        return s;
    }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string weights_dir = "/work/weights";
    int gen_tokens = 64;
    int ctx_len = 32768;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weights_dir = argv[++i];
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_len = std::atoi(argv[++i]);
    }

    Vocab vocab;
    vocab.load(weights_dir + "/vocab.bin");

    glimmer::GlimmerEngine engine;
    engine.init(weights_dir, ctx_len);

    printf("\n=== Generating %d tokens (TP=2, 52 layers, bs=1) ===\n", gen_tokens);
    int cur_tok = static_cast<int>(vocab.bos_id);
    double decode_ms = 0.0;
    int generated = 0;

    for (int step = 0; step < gen_tokens; ++step) {
        auto t0 = std::chrono::high_resolution_clock::now();
        int next_tok = engine.forward_token(cur_tok);
        auto t1 = std::chrono::high_resolution_clock::now();

        if (step > 0) {
            decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            generated++;
        }

        std::string piece = vocab.decode_token(next_tok);
        printf("%s", piece.c_str());

        if (static_cast<uint32_t>(next_tok) == vocab.eos_id) break;
        cur_tok = next_tok;
    }

    double tok_s = (generated > 0 && decode_ms > 0.0) ? (generated * 1000.0 / decode_ms) : 0.0;
    printf("\n\n[perf] Generated %d tokens in %.2f ms -> %.2f tok/s (avg %.2f ms/tok)\n",
           generated, decode_ms, tok_s, generated > 0 ? decode_ms / generated : 0.0);
    return 0;
}
