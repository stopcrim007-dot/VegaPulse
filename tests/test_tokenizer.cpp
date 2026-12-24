// test_tokenizer.cpp — CPU-тест GlimmerTokenizer.
// Проверка: decode(encode(s)) == s на русском, английском и Python-коде;
// распознавание спецтокенов; форматирование чат-промпта.
#include <cstdio>
#include <string>
#include <vector>
#include "../src/tokenizer.hpp"

static int g_failures = 0;

static void check(bool cond, const std::string& what) {
    if (!cond) {
        printf("  [FAIL] %s\n", what.c_str());
        g_failures++;
    } else {
        printf("  [ok] %s\n", what.c_str());
    }
}

int main(int argc, char** argv) {
    std::string weights_dir = (argc > 1) ? argv[1] : "weights";

    glimmer::GlimmerTokenizer tok;
    if (!tok.load(weights_dir + "/vocab.bin", weights_dir + "/merges.bin")) {
        printf("FATAL: cannot load tokenizer files\n");
        return 1;
    }

    std::vector<std::string> samples = {
        // Русский
        "Привет, как дела? Это тест токенизатора на русском языке.",
        "Быстрая лисица прыгает через ленивую собаку. Ёжик нашёл ёлку.",
        // Английский
        "Hello, world! This is a tokenizer test with punctuation: commas; colons: and more...",
        "The quick brown fox jumps over the lazy dog. 0123456789 don't stop.",
        // Python-код
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        "import os, sys\nfrom typing import List, Optional\n\nasync def fetch(url: str) -> Optional[bytes]:\n    async with session.get(url) as resp:\n        return await resp.read()  # bytes\n",
        // Смешанный
        "Función función — функция — 功能 — 機能. Emoji test: 🚀🔥✅",
        "Tab\there, newline\nhere, and multiple   spaces  everywhere.",
    };

    printf("=== Round-trip decode(encode(s)) == s ===\n");
    for (size_t i = 0; i < samples.size(); ++i) {
        const std::string& s = samples[i];
        auto ids = tok.encode(s, /*add_bos=*/false);
        std::string back = tok.decode(ids);
        char buf[256];
        snprintf(buf, sizeof(buf), "sample %zu: %zu tokens, round-trip %s",
                 i, ids.size(), (back == s) ? "OK" : "MISMATCH");
        check(back == s, buf);
        if (back != s) {
            printf("    orig: %s\n    back: %s\n", s.c_str(), back.c_str());
        }
    }

    printf("=== BOS prepending ===\n");
    {
        auto ids = tok.encode("test", true);
        check(!ids.empty() && ids[0] == glimmer::TOK_BOS, "encode(add_bos=true) starts with BOS");
        auto ids2 = tok.encode("test", false);
        check(ids2.empty() || ids2[0] != glimmer::TOK_BOS || ids2.size() == 1, "encode(add_bos=false) no BOS");
    }

    printf("=== Special tokens ===\n");
    {
        std::string sp_prompt = "<|begin_of_text|><|start|>user<|message|>hi<|eot|><|start|>assistant";
        auto ids = tok.encode(sp_prompt, false);
        check(!ids.empty() && ids[0] == glimmer::TOK_BOS, "special: <|begin_of_text|> -> BOS id");
        bool has_start = false, has_message = false, has_eot = false;
        for (int id : ids) {
            if (id == glimmer::TOK_START) has_start = true;
            if (id == glimmer::TOK_MESSAGE) has_message = true;
            if (id == glimmer::TOK_EOT) has_eot = true;
        }
        check(has_start, "special: <|start|> recognized");
        check(has_message, "special: <|message|> recognized");
        check(has_eot, "special: <|eot|> recognized");

        std::string back = tok.decode(ids);
        check(back == sp_prompt, "special: round-trip of special-token prompt");
    }

    printf("=== Chat prompt format ===\n");
    {
        std::string prompt = tok.format_chat("", "Напиши функцию hello world на Python.");
        auto ids = tok.encode(prompt, false);
        check(!ids.empty() && ids[0] == glimmer::TOK_BOS, "chat: starts with BOS");
        // промпт заканчивается на "<|start|>assistant" -> предпоследний токен = <|start|>
        check(ids.size() >= 2 && ids[ids.size() - 2] == tok.token_to_id("<|start|>"),
              "chat: penultimate token is <|start|>");
        std::string back = tok.decode(ids);
        check(back == prompt, "chat: round-trip");
        printf("    chat prompt tokens: %zu\n", ids.size());
    }

    printf("\n%s (%d failures)\n", g_failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
