#pragma once

// ============================================================================
// GlimmerTokenizer — GPT-2 style BPE токенизатор для Muse-Glimmer-1.5-30B.
//
// Препроцессор `inkling2` (как в llama.cpp):
//   * pre-type = GPT4O regex:  <o200k words>|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
//   * clean_spaces = false, ignore_merges = true:
//       - если целое слово есть в словаре -> один токен;
//       - иначе стандартный BPE по merges (ранги).
// Работаем напрямую по UTF-8 (как llama.cpp): символы BPE — UTF-8 кодовые точки,
// merges — пары UTF-8 подстрок. decode = конкатенация строк токенов.
//
// Форматы файлов:
//   vocab.bin  (GLVC): magic(4s) vocab_size(u32) bos(u32) eos(u32),
//                      затем vocab_size x (score f32, len u16, bytes)
//   merges.bin (GLMR): magic(4s) num_merges(u32) bos(u32) eos(u32) eot(u32) pad(u32),
//                      затем num_merges x (len u16, bytes "A B")
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>

namespace glimmer {

constexpr int TOK_BOS = 200000;  // <|begin_of_text|>
constexpr int TOK_EOS = 200001;  // <|end_of_text|>
constexpr int TOK_EOM = 200007;  // <|eom|>
constexpr int TOK_EOT = 200008;  // <|eot|>
constexpr int TOK_PAD = 200018;  // <|finetune_right_pad|>
constexpr int TOK_START = 200022;   // <|start|>
constexpr int TOK_MESSAGE = 200023; // <|message|>

// ============================================================================
// GPT-2 byte-level BPE: словарь хранит токены в byte-to-unicode кодировке.
// Байт 0x20 (пробел) -> U+0120 'Ġ', 0x0A (newline) -> U+010A 'Ċ' и т.д.
// encode(): текст -> UTF-8 байты -> byte-to-unicode -> BPE по merges.
// decode(): id -> строка токена -> unicode-to-byte -> UTF-8 байты.
// ============================================================================
namespace gpt2_bytes {

inline const std::vector<int>& bs_table() {
    static const std::vector<int> bs = [] {
        std::vector<int> v;
        for (int b = '!'; b <= '~'; ++b) v.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) v.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) v.push_back(b);
        return v;
    }();
    return bs;
}

// byte -> unicode codepoint (обратная таблица)
inline const std::unordered_map<uint8_t, uint32_t>& byte_to_unicode() {
    static std::unordered_map<uint8_t, uint32_t> m = [] {
        std::unordered_map<uint8_t, uint32_t> m;
        auto& bs = bs_table();
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            bool found = false;
            for (int x : bs) if (x == b) { found = true; break; }
            if (found) m[static_cast<uint8_t>(b)] = static_cast<uint32_t>(b);
            else m[static_cast<uint8_t>(b)] = static_cast<uint32_t>(256 + n++);
        }
        return m;
    }();
    return m;
}

// unicode codepoint -> byte
inline const std::unordered_map<uint32_t, uint8_t>& unicode_to_byte() {
    static std::unordered_map<uint32_t, uint8_t> m = [] {
        std::unordered_map<uint32_t, uint8_t> m;
        auto& b2u = byte_to_unicode();
        for (auto& [b, u] : b2u) m[u] = b;
        return m;
    }();
    return m;
}

// UTF-8 текст -> строка в byte-to-unicode кодировке
inline std::string text_to_bpe_string(const std::string& text) {
    auto& b2u = byte_to_unicode();
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char c : text) {
        uint32_t cp = b2u.at(c);
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

// Строка в byte-to-unicode кодировке -> UTF-8 байты
inline std::string bpe_string_to_bytes(const std::string& s) {
    auto& u2b = unicode_to_byte();
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t step = 1;
        if ((c & 0x80) == 0) { cp = c; step = 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            step = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) | (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            step = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) | ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            step = 4;
        }
        auto it = u2b.find(cp);
        if (it != u2b.end()) out.push_back(static_cast<char>(it->second));
        else out.append(s, i, step);  // fallback: исходные байты
        i += step;
    }
    return out;
}

} // namespace gpt2_bytes

class GlimmerTokenizer {
public:
    uint32_t vocab_size = 0;
    uint32_t bos_id = TOK_BOS;
    uint32_t eos_id = TOK_EOS;
    uint32_t eot_id = TOK_EOT;
    uint32_t eom_id = TOK_EOM;
    uint32_t pad_id = TOK_PAD;

    std::vector<std::string> id_to_str;
    std::unordered_map<std::string, int> str_to_id;
    std::unordered_map<std::string, int> merge_rank;   // "A B" -> rank
    std::vector<std::string> special_tokens;           // строки спецтокенов

    bool load(const std::string& vocab_path, const std::string& merges_path) {
        if (!load_vocab(vocab_path)) return false;
        if (!load_merges(merges_path)) return false;

        // Спецтокены: всё, что начинается с "<|" и содержит "|>"
        special_tokens.clear();
        for (uint32_t i = 200000; i < vocab_size; ++i) {
            const std::string& s = id_to_str[i];
            if (s.size() > 3 && s.compare(0, 2, "<|") == 0 && s.compare(s.size() - 2, 2, "|>") == 0) {
                special_tokens.push_back(s);
            }
        }
        // Сортировка по убыванию длины — жадное распознавание
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
        return true;
    }

    // ------------------------------------------------------------------
    // encode: текст -> id токенов (с распознаванием спецтокенов)
    // ------------------------------------------------------------------
    std::vector<int> encode(const std::string& text, bool add_bos = false) const {
        std::vector<int> out;
        if (add_bos) out.push_back(static_cast<int>(bos_id));

        // GPT-2 byte-level: текст -> BPE-строка (пробел -> Ġ и т.д.)
        std::string bpe_text = gpt2_bytes::text_to_bpe_string(text);

        size_t i = 0;
        while (i < bpe_text.size()) {
            // 1. Пробуем распознать спецтокен (жадно, по длине)
            bool matched = false;
            for (const auto& sp : special_tokens) {
                if (bpe_text.compare(i, sp.size(), sp) == 0) {
                    auto it = str_to_id.find(sp);
                    if (it != str_to_id.end()) {
                        out.push_back(it->second);
                        i += sp.size();
                        matched = true;
                    }
                    break;
                }
            }
            if (matched) continue;

            // 2. Иначе — препроцессинг на слова (inkling2/GPT4O approximation)
            std::string piece = next_piece(bpe_text, i);
            encode_piece(piece, out);
        }
        return out;
    }

    // ------------------------------------------------------------------
    // decode: id токенов -> текст (конкатенация UTF-8)
    // ------------------------------------------------------------------
    std::string decode(const std::vector<int>& ids) const {
        std::string bpe_str;
        bpe_str.reserve(ids.size() * 4);
        for (int id : ids) {
            if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) continue;
            bpe_str += id_to_str[id];
        }
        return gpt2_bytes::bpe_string_to_bytes(bpe_str);
    }

    std::string decode_one(int id) const {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) return "";
        return id_to_str[id];
    }

    int token_to_id(const std::string& s) const {
        auto it = str_to_id.find(s);
        return it != str_to_id.end() ? it->second : -1;
    }

    // ------------------------------------------------------------------
    // Чат-промпт по шаблону Muse-Glimmer (упрощённо, без tools):
    //   <bos><|start|>system<|message|>{sys}<|eot|>
    //   <|start|>user<|message|>{user}<|eot|>
    //   <|start|>assistant
    // ------------------------------------------------------------------
    std::string format_chat(const std::string& system_prompt,
                            const std::string& user_prompt,
                            const std::string& date_str = "") const {
        std::string p;
        p += "<|begin_of_text|>";
        p += "<|start|>system<|message|>";
        p += "You are an open source large language model trained by Meta Superintelligence Labs\n\n";
        p += "Knowledge cutoff: 2026-02-28.";
        if (!date_str.empty()) p += "\n\nCurrent date: " + date_str + ".";
        if (!system_prompt.empty()) p += "\n\n" + system_prompt;
        p += "\n\nReasoning strength: 512.";
        p += "\n\n# Valid recipients: \"self\", \"commentary\", \"user\".";
        p += "<|eot|>";
        p += "<|start|>user<|message|>";
        p += user_prompt;
        p += "<|eot|>";
        p += "<|start|>assistant";
        return p;
    }

private:
    bool load_vocab(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[tokenizer] Cannot open %s\n", path.c_str()); return false; }

        char magic[4];
        f.read(magic, 4);
        if (std::memcmp(magic, "GLVC", 4) != 0) {
            fprintf(stderr, "[tokenizer] Bad vocab magic\n");
            return false;
        }
        f.read(reinterpret_cast<char*>(&vocab_size), 4);
        f.read(reinterpret_cast<char*>(&bos_id), 4);
        f.read(reinterpret_cast<char*>(&eos_id), 4);

        id_to_str.resize(vocab_size);
        str_to_id.reserve(vocab_size * 2);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            float score; uint16_t len;
            f.read(reinterpret_cast<char*>(&score), 4);
            f.read(reinterpret_cast<char*>(&len), 2);
            id_to_str[i].resize(len);
            if (len > 0) f.read(&id_to_str[i][0], len);
            str_to_id.emplace(id_to_str[i], static_cast<int>(i));
        }
        printf("[tokenizer] Loaded vocab: %u tokens (bos=%u, eos=%u)\n", vocab_size, bos_id, eos_id);
        return true;
    }

    bool load_merges(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[tokenizer] Cannot open %s\n", path.c_str()); return false; }

        char magic[4];
        uint32_t n_merges, bos, eos, eot, pad;
        f.read(magic, 4);
        if (std::memcmp(magic, "GLMR", 4) != 0) {
            fprintf(stderr, "[tokenizer] Bad merges magic\n");
            return false;
        }
        f.read(reinterpret_cast<char*>(&n_merges), 4);
        f.read(reinterpret_cast<char*>(&bos), 4);
        f.read(reinterpret_cast<char*>(&eos), 4);
        f.read(reinterpret_cast<char*>(&eot), 4);
        f.read(reinterpret_cast<char*>(&pad), 4);
        bos_id = bos; eos_id = eos; eot_id = eot; pad_id = pad;

        merge_rank.reserve(n_merges * 2);
        for (uint32_t r = 0; r < n_merges; ++r) {
            uint16_t len;
            f.read(reinterpret_cast<char*>(&len), 2);
            std::string pair(len, '\0');
            f.read(&pair[0], len);
            merge_rank.emplace(std::move(pair), static_cast<int>(r));
        }
        printf("[tokenizer] Loaded %u merges (eot=%u, eom=%u, pad=%u)\n", n_merges, eot_id, eom_id, pad_id);
        return true;
    }

    // ------------------------------------------------------------------
    // UTF-8 helpers
    // ------------------------------------------------------------------
    static bool is_ascii_letter(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
    static bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
    static bool is_ascii_space(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    }
    // Кодовая точка — буква/цифра Юникода (грубая эвристика по UTF-8 байтам)
    static bool is_unicode_letter_or_digit(const std::string& s, size_t i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) return is_ascii_letter(c) || is_ascii_digit(c);
        // Многобайтовые: считаем буквы/цифры (покрывает кириллицу, CJK и т.д.)
        return true;
    }
    static bool is_unicode_space(const std::string& s, size_t i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) return is_ascii_space(c);
        // NBSP и прочие Unicode-пробелы (U+00A0, U+2000..U+200A, U+3000)
        if (c == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0xA0) return true;
        if (c == 0xE2 && i + 2 < s.size()) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if (b1 == 0x80 && (b2 >= 0x80 && b2 <= 0x8A)) return true;  // U+2000..U+200A
            if (b1 == 0x80 && b2 == 0x8B) return true;                   // U+200B (zero-width space)
        }
        if (c == 0xE3 && i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0x80) return true; // U+3000
        return false;
    }
    static size_t utf8_seq_len(unsigned char c) {
        if ((c & 0x80) == 0) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }

    // ------------------------------------------------------------------
    // Препроцессор inkling2/GPT4O (аппроксимация):
    //   слово = run букв/цифр (включая Юникод), опц. внутренние ' - _
    //   числа = до 3 цифр
    //   пунктуация = run не-букв/не-цифр/не-пробелов
    //   пробелы = run пробелов
    // ------------------------------------------------------------------
    std::string next_piece(const std::string& text, size_t& i) const {
        size_t start = i;

        if (is_unicode_space(text, i)) {
            // \s+ (жадно)
            while (i < text.size() && is_unicode_space(text, i)) {
                i += utf8_seq_len(static_cast<unsigned char>(text[i]));
            }
            return text.substr(start, i - start);
        }

        if (is_unicode_letter_or_digit(text, i)) {
            // <o200k words>: run букв/цифр + внутренние апострофы/дефисы/подчёркивания
            while (i < text.size()) {
                if (is_unicode_letter_or_digit(text, i)) {
                    i += utf8_seq_len(static_cast<unsigned char>(text[i]));
                } else if (text[i] == '\'' || text[i] == '-' || text[i] == '_') {
                    // включаем, только если после него идёт буква/цифра
                    size_t nxt = i + 1;
                    if (nxt < text.size() && is_unicode_letter_or_digit(text, nxt)) {
                        i = nxt;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            return text.substr(start, i - start);
        }

        // Пунктуация: [^\s\p{L}\p{N}]+[\r\n/]*
        // ВАЖНО: не захватываем "<|" — это начало спецтокена (<|eot|>, <|start|> и т.д.),
        // его должен распознать special-token check в encode(), а не BPE.
        while (i < text.size() && !is_unicode_space(text, i) && !is_unicode_letter_or_digit(text, i)) {
            if (text[i] == '<' && i + 1 < text.size() && text[i + 1] == '|') break;
            i += utf8_seq_len(static_cast<unsigned char>(text[i]));
        }
        // [\r\n/]*
        while (i < text.size() && (text[i] == '\r' || text[i] == '\n' || text[i] == '/')) {
            i++;
        }
        return text.substr(start, i - start);
    }

    // ------------------------------------------------------------------
    // BPE одного слова (ignore_merges: сначала целый словарь)
    // ------------------------------------------------------------------
    void encode_piece(const std::string& word, std::vector<int>& out) const {
        if (word.empty()) return;

        // ignore_merges: целое слово -> один токен
        auto it = str_to_id.find(word);
        if (it != str_to_id.end()) {
            out.push_back(it->second);
            return;
        }

        // Разбиваем на UTF-8 символы
        std::vector<std::string> symbols;
        size_t i = 0;
        while (i < word.size()) {
            size_t len = utf8_seq_len(static_cast<unsigned char>(word[i]));
            symbols.push_back(word.substr(i, len));
            i += len;
        }

        // BPE: жадно применяем merge с минимальным рангом
        while (symbols.size() > 1) {
            int best_rank = INT32_MAX;
            int best_idx = -1;
            for (size_t k = 0; k + 1 < symbols.size(); ++k) {
                std::string pair = symbols[k] + " " + symbols[k + 1];
                auto mit = merge_rank.find(pair);
                if (mit != merge_rank.end() && mit->second < best_rank) {
                    best_rank = mit->second;
                    best_idx = static_cast<int>(k);
                }
            }
            if (best_idx < 0) break;  // больше нечего мержить

            symbols[best_idx] = symbols[best_idx] + symbols[best_idx + 1];
            symbols.erase(symbols.begin() + best_idx + 1);
        }

        // Маппинг символов в id (с fallback на longest-prefix)
        for (const auto& sym : symbols) {
            auto sit = str_to_id.find(sym);
            if (sit != str_to_id.end()) {
                out.push_back(sit->second);
                continue;
            }
            // Fallback: longest prefix из словаря
            int emitted = 0;
            size_t off = 0;
            while (off < sym.size()) {
                bool found = false;
                for (size_t len = sym.size() - off; len > 0; --len) {
                    std::string sub = sym.substr(off, len);
                    auto vit = str_to_id.find(sub);
                    if (vit != str_to_id.end()) {
                        out.push_back(vit->second);
                        off += len;
                        emitted++;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    // Совсем неизвестный байт — пропускаем (не роняем инференс)
                    off += utf8_seq_len(static_cast<unsigned char>(sym[off]));
                }
            }
            (void)emitted;
        }
    }
};

} // namespace glimmer
