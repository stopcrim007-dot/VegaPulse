#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <chrono>
#include "engine.hpp"
#include "pp_engine.hpp"
#include "dflash.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

struct Vocab {
    uint32_t vocab_size = 0;
    uint32_t bos_id = 200000;
    uint32_t eos_id = 200001;
    std::vector<std::string> id_to_str;
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte;

    void init_gpt2_byte_decoder() {
        std::vector<int> bs, cs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            bool found = false;
            for (int x : bs) if (x == b) { found = true; break; }
            if (!found) { bs.push_back(b); cs.push_back(256 + n++); }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            unicode_to_byte[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
    }

    void load(const std::string& path) {
        init_gpt2_byte_decoder();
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
        const std::string& raw = id_to_str[id];
        if (id >= 200000) return raw; // спецтокены печатаем как есть

        std::string out;
        size_t i = 0;
        while (i < raw.size()) {
            uint32_t cp = 0;
            uint8_t c = static_cast<uint8_t>(raw[i]);
            size_t step = 1;
            if ((c & 0x80) == 0) { cp = c; step = 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < raw.size()) {
                cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(raw[i + 1]) & 0x3F);
                step = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < raw.size()) {
                cp = ((c & 0x0F) << 12) | ((static_cast<uint8_t>(raw[i + 1]) & 0x3F) << 6) | (static_cast<uint8_t>(raw[i + 2]) & 0x3F);
                step = 3;
            }
            auto it = unicode_to_byte.find(cp);
            if (it != unicode_to_byte.end()) out.push_back(static_cast<char>(it->second));
            else out.append(raw, i, step);
            i += step;
        }
        return out;
    }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string weights_dir = "/work/weights";
    std::string prompt_path = "";
    int gen_tokens = 128;
    int ctx_len = 32768;
    int port = 0;  // 0 = CLI mode, >0 = server mode
    bool use_spec = false;
    bool use_pp = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weights_dir = argv[++i];
        else if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_path = argv[++i];
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_len = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--spec") == 0) use_spec = true;
        else if (std::strcmp(argv[i], "--pp") == 0) use_pp = true;
    }

    Vocab vocab;
    vocab.load(weights_dir + "/vocab.bin");

    if (use_pp && port > 0) {
        fprintf(stderr, "[main] --pp is CLI-only (server mode uses TP=2)\n");
        return 1;
    }

    // === PP=2 CLI mode (GPU0: layers 0..25, GPU1: layers 26..51 + head) ===
    if (use_pp) {
        glimmer::PPEngine pp_engine;
        pp_engine.init(weights_dir, ctx_len);

        std::vector<int> prompt_ids = { static_cast<int>(vocab.bos_id) };
        if (!prompt_path.empty()) {
            std::ifstream pf(prompt_path, std::ios::binary);
            if (pf) {
                uint32_t cnt = 0;
                pf.read(reinterpret_cast<char*>(&cnt), 4);
                prompt_ids.resize(cnt);
                pf.read(reinterpret_cast<char*>(prompt_ids.data()), cnt * sizeof(int));
            }
        }

        glimmer::DFlashDrafter drafter;
        std::vector<__half> mask_embd;
        if (use_spec) {
            drafter.init(0);
            drafter.load(weights_dir + "/dflash_gpu0.glim");
        drafter.target_feats_on_dev = false;
            drafter.target_feats_on_dev = false;
            pp_engine.get_raw_token_embd(glimmer::DFLASH_MASK_TOKEN, mask_embd);
        }

        int next_tok = static_cast<int>(vocab.bos_id);
        __half enc_out[glimmer::HIDDEN_SIZE];
        auto t_pf0 = std::chrono::high_resolution_clock::now();
        constexpr size_t PP_PF_CHUNK = 256;
        for (size_t i = 0; i < prompt_ids.size(); i += PP_PF_CHUNK) {
            size_t cnt = std::min(PP_PF_CHUNK, prompt_ids.size() - i);
            bool is_last = (i + cnt == prompt_ids.size());
            pp_engine.capture_hidden = use_spec;
            next_tok = pp_engine.forward_prefill_batch(prompt_ids.data() + i, static_cast<int>(cnt), is_last);
            if (use_spec) {
                for (size_t b = 0; b < cnt; ++b) {
                    const __half* snap_b = pp_engine.h_hidden_snap.data() + b * 5 * glimmer::HIDDEN_SIZE;
                    drafter.encode(snap_b, enc_out);
                    drafter.inject(enc_out, static_cast<int>(i + b));
                }
                if (is_last && cnt > 1) {
                    std::memcpy(pp_engine.h_hidden_snap.data(), pp_engine.h_hidden_snap.data() + (cnt - 1) * 5 * glimmer::HIDDEN_SIZE, 5 * glimmer::HIDDEN_SIZE * sizeof(__half));
                }
            }
        }
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_pf0).count();
        printf("[perf] Prefill %zu tokens in %.2f ms -> %.2f tok/s\n", prompt_ids.size(), pf_ms, (prompt_ids.size() * 1000.0) / pf_ms);
        pp_engine.capture_hidden = false;

        printf("\n=== Generating %d tokens (PP=2, 52 layers, %s) ===\n",
               gen_tokens, use_spec ? "Speculative DFlash-2" : "bs=1");
        double decode_ms = 0.0;
        int generated = 0, spec_steps = 0;

        if (!use_spec) {
            for (int step = 0; step < gen_tokens; ++step) {
                printf("%s", vocab.decode_token(next_tok).c_str());
                if (static_cast<uint32_t>(next_tok) == vocab.eos_id || next_tok == 200008) break;
                auto t0 = std::chrono::high_resolution_clock::now();
                next_tok = pp_engine.forward_token(next_tok);
                auto t1 = std::chrono::high_resolution_clock::now();
                decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                generated++;
            }
        } else {
            auto lm_cb = [&pp_engine](const __half* h_blk, int cnt, std::vector<std::vector<int>>& ids, std::vector<std::vector<float>>& vals) {
                pp_engine.compute_batch_topk16_from_hidden(h_blk, cnt, ids, vals);
            };
            std::vector<__half> anchor_embd;
            std::vector<int> accepted;
            int cur_tok = next_tok;
            // Адаптивная спекуляция: EMA числа принятых токенов на шаг. При низкой
            // предсказуемости текста (acc_ema < 1.55) переключаемся на 16 шагов
            // чистого bs=1 без драфтера — не тратим время на batch=4 верификацию.
            float acc_ema = 2.5f;
            int fallback_rem = 0;

            while (generated < gen_tokens) {
                printf("%s", vocab.decode_token(cur_tok).c_str());
                if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;

                if (fallback_rem > 0) {
                    // bs=1 шаг без драфтера
                    auto t0 = std::chrono::high_resolution_clock::now();
                    int tok_pos = pp_engine.kv[0].cur_seq_len;
                    pp_engine.capture_hidden = true;
                    int next_t = pp_engine.forward_token(cur_tok);
                    pp_engine.capture_hidden = false;
                    // Синхронизируем KV драфтера (host-путь, как в prefill/spec-цикле)
                    drafter.encode(pp_engine.h_hidden_snap.data(), enc_out);
                    drafter.inject(enc_out, tok_pos);
                    auto t1 = std::chrono::high_resolution_clock::now();
                    decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    fallback_rem--;
                    if (fallback_rem == 0) acc_ema = 2.0f;  // чистый рестарт статистики драфтера
                    cur_tok = next_t;
                    generated++;
                    continue;
                }

                auto t0 = std::chrono::high_resolution_clock::now();
                int inject_pos = pp_engine.kv[0].cur_seq_len;
                pp_engine.get_raw_token_embd(cur_tok, anchor_embd);
                // Full DFlash-2 window: block_size = 16 (1 anchor + up to 15 draft)
                auto draft = drafter.draft_block(pp_engine.h_hidden_snap.data(), anchor_embd.data(),
                                                 mask_embd.data(), inject_pos, cur_tok, lm_cb, 0.05f, 3);
                int n_acc = pp_engine.forward_speculative(cur_tok, draft, accepted);

                // EMA-трекинг эффективности драфтера (n_acc >= 1 всегда: верифицированный токен)
                acc_ema = 0.85f * acc_ema + 0.15f * static_cast<float>(n_acc);
                if (acc_ema < 1.55f) fallback_rem = 16;

                for (int a = 0; a < n_acc - 1; ++a) {
                    const __half* snap_a = pp_engine.h_hidden_snap.data()
                        + static_cast<size_t>(a + 1) * 5 * glimmer::HIDDEN_SIZE;
                    drafter.encode(snap_a, enc_out);
                    drafter.inject(enc_out, inject_pos + 1 + a);
                }
                if (n_acc > 1) {
                    const __half* last_snap = pp_engine.h_hidden_snap.data()
                        + static_cast<size_t>(n_acc - 1) * 5 * glimmer::HIDDEN_SIZE;
                    std::memcpy(pp_engine.h_hidden_snap.data(), last_snap, 5 * glimmer::HIDDEN_SIZE * sizeof(__half));
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                spec_steps++;

                for (int a = 0; a < n_acc - 1 && generated + 1 < gen_tokens; ++a) {
                    generated++;
                    printf("%s", vocab.decode_token(accepted[a]).c_str());
                    if (static_cast<uint32_t>(accepted[a]) == vocab.eos_id || accepted[a] == 200008) {
                        cur_tok = accepted[a];
                        break;
                    }
                }
                if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;
                cur_tok = accepted[n_acc - 1];
                generated++;
            }
        }

        double tok_s = (generated > 0 && decode_ms > 0.0) ? (generated * 1000.0 / decode_ms) : 0.0;
        printf("\n\n[perf] Generated %d tokens in %.2f ms -> %.2f tok/s (avg %.2f ms/tok",
               generated, decode_ms, tok_s, generated > 0 ? decode_ms / generated : 0.0);
        if (use_spec && spec_steps > 0) {
            printf(", avg %.2f tok/step", static_cast<double>(generated) / spec_steps);
        }
        printf(")\n");
        return 0;
    }

    glimmer::GlimmerEngine engine;
    engine.init(weights_dir, ctx_len);

    // === Server mode (OpenAI-compatible JSON + SSE streaming, поддержка --spec) ===
    if (port > 0) {
        glimmer::GlimmerTokenizer tokenizer;
        if (!tokenizer.load(weights_dir + "/vocab.bin", weights_dir + "/merges.bin")) {
            fprintf(stderr, "[server] Failed to load tokenizer\n");
            return 1;
        }

        glimmer::DFlashDrafter srv_drafter;
        std::vector<__half> srv_mask_embd;
        if (use_spec) {
            srv_drafter.init(0);
            srv_drafter.load(weights_dir + "/dflash_gpu0.glim");
            // Без-CPU оптимизации (те же, что в CLI --spec): фичи и anchor на GPU,
            // topk-источник на device (D2D вместо H2D в compute_batch_topk16_from_hidden).
            srv_drafter.target_feats_on_dev = true;
            srv_drafter.anchor_on_dev = true;
            engine.d_gpu0_topk_src = srv_drafter.d_block_norm + glimmer::HIDDEN_SIZE;
            engine.get_raw_token_embd(glimmer::DFLASH_MASK_TOKEN, srv_mask_embd);
        }

        auto escape_json = [](const std::string& str) {
            std::string out;
            out.reserve(str.size() + 8);
            for (unsigned char c : str) {
                if (c == '"') out += "\\\"";
                else if (c == '\\') out += "\\\\";
                else if (c == '\n') out += "\\n";
                else if (c == '\r') out += "\\r";
                else if (c == '\t') out += "\\t";
                else if (c >= 0x20) out.push_back(static_cast<char>(c));
            }
            return out;
        };

        // v1.5.1: разэкранирование JSON-строки (\", \\, \n, \r, \t, \uXXXX -> UTF-8, суррогатные пары)
        auto json_unescape = [](const std::string& s) {
            std::string out;
            out.reserve(s.size());
            auto append_cp = [&](uint32_t cp) {
                if (cp < 0x80) out.push_back(static_cast<char>(cp));
                else if (cp < 0x800) {
                    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else if (cp < 0x10000) {
                    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                }
            };
            auto hex4 = [&](size_t k) -> int {
                int v = 0;
                for (int j = 0; j < 4 && k + static_cast<size_t>(j) < s.size(); ++j) {
                    char c = s[k + static_cast<size_t>(j)];
                    int d = (c >= '0' && c <= '9') ? c - '0' :
                            (c >= 'a' && c <= 'f') ? c - 'a' + 10 :
                            (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
                    if (d < 0) return -1;
                    v = v * 16 + d;
                }
                return v;
            };
            for (size_t k = 0; k < s.size(); ++k) {
                if (s[k] != '\\' || k + 1 >= s.size()) { out.push_back(s[k]); continue; }
                ++k;
                char c = s[k];
                if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else if (c == 'b') out.push_back('\b');
                else if (c == 'f') out.push_back('\f');
                else if (c == '"') out.push_back('"');
                else if (c == '\\') out.push_back('\\');
                else if (c == 'u') {
                    int v = hex4(k + 1);
                    if (v < 0) { out.push_back('?'); k += 4; continue; }
                    k += 4;
                    // Суррогатная пара high+low -> кодпоинт > 0xFFFF
                    if (v >= 0xD800 && v <= 0xDBFF && k + 6 < s.size() && s[k + 1] == '\\' && s[k + 2] == 'u') {
                        int v2 = hex4(k + 3);
                        if (v2 >= 0xDC00 && v2 <= 0xDFFF) {
                            v = 0x10000 + ((v - 0xD800) << 10) + (v2 - 0xDC00);
                            k += 6;
                        }
                    }
                    append_cp(static_cast<uint32_t>(v));
                }
                else out.push_back(c);
            }
            return out;
        };

        auto parse_req = [&](const std::string& body, std::string& user_msg, std::string& formatted_out, int& max_toks, bool& is_stream) {
            is_stream = body.find("\"stream\": true") != std::string::npos ||
                        body.find("\"stream\":true") != std::string::npos;
            max_toks = 256;
            size_t mt = body.find("\"max_tokens\":");
            if (mt != std::string::npos) {
                size_t num_s = body.find_first_of("0123456789", mt + 13);
                if (num_s != std::string::npos) max_toks = std::clamp(std::atoi(body.c_str() + num_s), 1, 4096);
            }

            // v1.5.1: полноценный парсер messages[] с поддержкой экранированных символов
            // Извлекает последовательность {role, content} из массива "messages": [...]
            size_t msg_start = body.find("\"messages\":");
            if (msg_start != std::string::npos) {
                size_t arr_start = body.find('[', msg_start + 11);
                if (arr_start != std::string::npos) {
                    // Парсим каждый объект {"role": "...", "content": "..."}
                    size_t pos = arr_start + 1;
                    std::vector<std::pair<std::string, std::string>> messages;
                    
                    while (pos < body.size()) {
                        // Пропускаем пробелы и запятые
                        while (pos < body.size() && (body[pos] == ' ' || body[pos] == ',' || body[pos] == '\n' || body[pos] == '\r' || body[pos] == '\t')) pos++;
                        if (pos >= body.size() || body[pos] == ']') break;
                        if (body[pos] != '{') { pos++; continue; }
                        
                        size_t obj_start = pos;
                        int brace_count = 1;
                        pos++;
                        while (pos < body.size() && brace_count > 0) {
                            if (body[pos] == '{') brace_count++;
                            else if (body[pos] == '}') brace_count--;
                            else if (body[pos] == '"') {
                                // Пропускаем строку (включая экранированные символы)
                                pos++;
                                while (pos < body.size() && body[pos] != '"') {
                                    if (body[pos] == '\\') pos++; // пропускаем экранированный символ
                                    pos++;
                                }
                            }
                            pos++;
                        }
                        
                        std::string obj = body.substr(obj_start, pos - obj_start);
                        
                        // Извлекаем role
                        size_t role_pos = obj.find("\"role\":");
                        std::string role = "";
                        if (role_pos != std::string::npos) {
                            size_t qs = obj.find('"', role_pos + 7);
                            if (qs != std::string::npos) {
                                size_t qe = qs + 1;
                                while (qe < obj.size() && obj[qe] != '"') {
                                    if (obj[qe] == '\\') qe++;
                                    qe++;
                                }
                                role = json_unescape(obj.substr(qs + 1, qe - qs - 1));
                            }
                        }
                        
                        // Извлекаем content
                        size_t content_pos = obj.find("\"content\":");
                        std::string content = "";
                        if (content_pos != std::string::npos) {
                            size_t qs = obj.find('"', content_pos + 10);
                            if (qs != std::string::npos) {
                                size_t qe = qs + 1;
                                while (qe < obj.size() && obj[qe] != '"') {
                                    if (obj[qe] == '\\') qe++;
                                    qe++;
                                }
                                content = json_unescape(obj.substr(qs + 1, qe - qs - 1));
                            }
                        }
                        
                        if (!role.empty() && !content.empty()) {
                            messages.emplace_back(role, content);
                        }
                    }
                    
                    // Формируем formatted по шаблону Muse-Glimmer (см. tests/test_tokenizer.cpp)
                    std::string formatted = "<|begin_of_text|>";
                    for (const auto& [role, content] : messages) {
                        if (role == "system" || role == "developer") {
                            formatted += "<|start|>system<|message|>" + content + "<|eot|>";
                        } else if (role == "user") {
                            formatted += "<|start|>user<|message|>" + content + "<|eot|>";
                        } else if (role == "assistant") {
                            formatted += "<|start|>assistant<|message|>" + content + "<|eot|>";
                        }
                    }
                    formatted += "<|start|>assistant";
                    
                    // Сохраняем в user_msg для обратной совместимости (последний user message)
                    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
                        if (it->first == "user") {
                            user_msg = it->second;
                            break;
                        }
                    }

                    // Итоговый шаблон чата — в formatted_out
                    formatted_out = formatted;
                    return;
                }
            }

            // Fallback: старая логика с одиночным "content":
            size_t cp = body.rfind("\"content\":");
            if (cp != std::string::npos) {
                size_t qs = body.find('"', cp + 10);
                if (qs != std::string::npos) {
                    size_t qe = qs + 1;
                    while (qe < body.size()) {
                        if (body[qe] == '"' && body[qe - 1] != '\\') break;
                        qe++;
                    }
                    user_msg = body.substr(qs + 1, qe - qs - 1);
                }
            }
        };

        auto run_generation = [&](const std::vector<int>& prompt_ids, int max_toks,
                                  std::function<void(const std::string&)> on_piece,
                                  std::function<void(const std::string&)> on_reasoning = nullptr) -> int {
            // v1.5.1: Prefix Caching с защитой кольцевого буфера SWA
            static std::vector<int> cached_ids;
            static int cached_next_tok = -1;

            size_t common = 0;
            while (common < cached_ids.size() && common < prompt_ids.size() && cached_ids[common] == prompt_ids[common]) {
                ++common;
            }

            // Защита SWA_WINDOW (2048) и DFLASH_KV_WINDOW (2048)
            if (common < cached_ids.size() && cached_ids.size() > 2048 && common < (cached_ids.size() - 2048)) {
                common = 0;
            }
            if (common == prompt_ids.size() && common > 0) {
                common = prompt_ids.size() - 1;
            }

            // Откат KV-кэшей до common
            engine.kv[0].rollback(static_cast<int>(common));
            engine.kv[1].rollback(static_cast<int>(common));
            if (use_spec) srv_drafter.kv.cur_len = static_cast<int>(common);

            int next_tok = static_cast<int>(vocab.bos_id);
            size_t prefill_start = common;

            if (common < prompt_ids.size()) {
                // Прогоняем только новые токены чанками по 256
                constexpr size_t PF_CHUNK = 256;
                for (size_t i = prefill_start; i < prompt_ids.size(); i += PF_CHUNK) {
                    size_t cnt = std::min(PF_CHUNK, prompt_ids.size() - i);
                    bool is_last = (i + cnt == prompt_ids.size());
                    engine.capture_hidden = use_spec;
                    next_tok = engine.forward_prefill_chunk(prompt_ids.data() + i, static_cast<int>(cnt), is_last);
                    if (use_spec) {
                        for (size_t off = 0; off < cnt; off += 16) {
                            size_t sub = std::min<size_t>(16, cnt - off);
                            srv_drafter.encode_inject_batch_dev(engine.d_hidden_snap[0] + off * 5 * glimmer::HIDDEN_SIZE, 
                                                                static_cast<int>(i + off), static_cast<int>(sub));
                        }
                    }
                }
                engine.capture_hidden = false;
                
                // Сохраняем состояние кэша
                cached_ids = prompt_ids;
                cached_next_tok = next_tok;
            } else if (cached_next_tok >= 0) {
                // Идентичный промпт — используем закэшированный next_tok
                next_tok = cached_next_tok;
            }

            printf("[cache] prompt=%zu tokens, hit=%zu tokens (%.1f%%), prefill=%zu new tokens\n",
                   prompt_ids.size(), common, 100.0 * common / prompt_ids.size(), prompt_ids.size() - common);

            // v1.5.1: отслеживание состояния мыслей (to=self<|message|>...) для reasoning_content
            bool in_thought = true;
            std::string channel_state; // накопленный текст канала после <|start|>assistant

            int gen = 0;
            if (!use_spec) {
                while (gen < max_toks) {
                    if (static_cast<uint32_t>(next_tok) == vocab.eos_id || next_tok == 200008) break;
                    
                    std::string token_str = vocab.decode_token(next_tok);
                    
                    // Отслеживаем состояние канала
                    if (in_thought) {
                        channel_state += token_str;
                        // Ищем переход на канал пользователя: <|start|>assistant...<|message|>
                        if (channel_state.find("<|start|>assistant") != std::string::npos) {
                            // После <|start|>assistant может быть <|recipient|>user и затем <|message|>
                            size_t start_pos = channel_state.find("<|start|>assistant");
                            size_t msg_pos = channel_state.find("<|message|>", start_pos);
                            if (msg_pos != std::string::npos) {
                                // Канал переключен на пользователя — извлекаем текст после <|message|>
                                in_thought = false;
                                std::string user_text = channel_state.substr(msg_pos + 11);
                                if (!user_text.empty()) on_piece(user_text);
                                channel_state.clear();
                                gen++;
                                next_tok = engine.forward_token(next_tok);
                                continue;
                            }
                        }
                        // Если ещё в размышлениях — отправляем в reasoning_content (очищая служебный префикс)
                        if (on_reasoning && !token_str.empty()) {
                            std::string clean = token_str;
                            // Удаляем "to=self<|message|>" и " to=self<|message|>" в начале
                            if (clean.find("to=self<|message|>") == 0) {
                                clean = clean.substr(17);
                            } else if (clean.find(" to=self<|message|>") == 0) {
                                clean = clean.substr(18);
                            }
                            if (!clean.empty()) on_reasoning(clean);
                        }
                    } else {
                        // Уже в канале пользователя — отправляем в content
                        on_piece(token_str);
                    }
                    
                    gen++;
                    next_tok = engine.forward_token(next_tok);
                }
            } else {
                auto lm_cb = [&engine](const __half* h_blk, int cnt, std::vector<std::vector<int>>& ids, std::vector<std::vector<float>>& vals) {
                    engine.compute_batch_topk16_from_hidden(h_blk, cnt, ids, vals);
                };
                std::vector<int> accepted;
                int cur_tok = next_tok;
                // Адаптивная спекуляция: EMA числа принятых токенов на шаг. При низкой
                // предсказуемости текста (acc_ema < 1.55) переключаемся на 16 шагов
                // чистого bs=1 без драфтера — не тратим время на batch=4 верификацию.
                float acc_ema = 2.5f;
                int fallback_rem = 0;

                while (gen < max_toks) {
                    if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;
                    
                    std::string token_str = vocab.decode_token(cur_tok);
                    
                    // Отслеживаем состояние канала (speculative decoding)
                    if (in_thought) {
                        channel_state += token_str;
                        // Ищем переход на канал пользователя: <|start|>assistant...<|message|>
                        if (channel_state.find("<|start|>assistant") != std::string::npos) {
                            size_t start_pos = channel_state.find("<|start|>assistant");
                            size_t msg_pos = channel_state.find("<|message|>", start_pos);
                            if (msg_pos != std::string::npos) {
                                in_thought = false;
                                std::string user_text = channel_state.substr(msg_pos + 11);
                                if (!user_text.empty()) on_piece(user_text);
                                channel_state.clear();
                                gen++;
                                // Пропускаем speculative decoding для этого токена
                                cur_tok = accepted.empty() ? cur_tok : accepted[0];
                                continue;
                            }
                        }
                        if (on_reasoning && !token_str.empty()) {
                            on_reasoning(token_str);
                        }
                    } else {
                        on_piece(token_str);
                    }
                    
                    gen++;
                    if (gen >= max_toks) break;

                    if (fallback_rem > 0) {
                        // bs=1 шаг без драфтера (единый Q8 KV-кэш, C1-путь forward_token)
                        int tok_pos = engine.kv[0].cur_seq_len;
                        engine.capture_hidden = true;
                        int next_t = engine.forward_token(cur_tok);
                        engine.capture_hidden = false;
                        // Синхронизируем KV драфтера: инжект скрытого состояния обработанного
                        // токена на его позицию (иначе у драфтера дыра в KV после серии bs=1).
                        srv_drafter.encode_inject_dev(engine.d_hidden_snap[0], tok_pos);
                        fallback_rem--;
                        if (fallback_rem == 0) acc_ema = 2.0f;  // чистый рестарт статистики драфтера
                        cur_tok = next_t;
                        continue;
                    }

                    int inject_pos = engine.kv[0].cur_seq_len;
                    const __half* anchor_dev = engine.get_raw_token_embd_dev0_ptr(cur_tok);
                    auto draft = srv_drafter.draft_block(engine.d_hidden_snap[0], anchor_dev,
                                                         srv_mask_embd.data(), inject_pos, cur_tok, lm_cb, 0.05f, 3);
                    int n_acc = engine.forward_speculative(cur_tok, draft, accepted);

                    // EMA-трекинг эффективности драфтера (n_acc >= 1 всегда: верифицированный токен)
                    acc_ema = 0.85f * acc_ema + 0.15f * static_cast<float>(n_acc);
                    if (acc_ema < 1.55f) fallback_rem = 16;

                    // Батчевый encode+inject всех принятых draft-токенов на GPU (без CPU-синхронизаций)
                    if (n_acc > 1) {
                        srv_drafter.encode_inject_batch_dev(engine.d_hidden_snap[0] + 5 * glimmer::HIDDEN_SIZE, inject_pos + 1, n_acc - 1);
                    }
                    if (n_acc > 1) {
                        const __half* last_snap = engine.d_hidden_snap[0] + static_cast<size_t>(n_acc - 1) * 5 * glimmer::HIDDEN_SIZE;
                        GLIM_HIP_CHECK(hipMemcpy(engine.d_hidden_snap[0], last_snap, 5 * glimmer::HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice));
                    }

                    for (int a = 0; a < n_acc - 1 && gen < max_toks; ++a) {
                        if (static_cast<uint32_t>(accepted[a]) == vocab.eos_id || accepted[a] == 200008) {
                            cur_tok = accepted[a];
                            break;
                        }
                        
                        std::string acc_str = vocab.decode_token(accepted[a]);
                        
                        // Отслеживаем состояние канала для speculative токенов
                        if (in_thought) {
                            channel_state += acc_str;
                            if (channel_state.find("<|start|>assistant") != std::string::npos) {
                                size_t start_pos = channel_state.find("<|start|>assistant");
                                size_t msg_pos = channel_state.find("<|message|>", start_pos);
                                if (msg_pos != std::string::npos) {
                                    in_thought = false;
                                    std::string user_text = channel_state.substr(msg_pos + 11);
                                    if (!user_text.empty()) on_piece(user_text);
                                    channel_state.clear();
                                    gen++;
                                    continue;
                                }
                            }
                            if (on_reasoning && !acc_str.empty()) {
                                std::string clean = acc_str;
                                // Удаляем "to=self<|message|>" и " to=self<|message|>" в начале
                                if (clean.find("to=self<|message|>") == 0) {
                                    clean = clean.substr(17);
                                } else if (clean.find(" to=self<|message|>") == 0) {
                                    clean = clean.substr(18);
                                }
                                if (!clean.empty()) on_reasoning(clean);
                            }
                        } else {
                            on_piece(acc_str);
                        }
                        
                        gen++;
                    }
                    if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;
                    cur_tok = accepted[n_acc - 1];
                }
            }
            return gen;
        };

        glimmer::HttpServer server;
        
        // CORS preflight handler
        server.route("OPTIONS", "*", [](const glimmer::HttpRequest&) {
            glimmer::HttpResponse r;
            r.status = 204;
            r.status_text = "No Content";
            r.content_type = "";
            r.body = "";
            return r;
        });
        
        server.route("GET", "/health", [](const glimmer::HttpRequest&) {
            glimmer::HttpResponse r; r.body = R"({"status":"ok"})"; return r;
        });
        
        server.route("GET", "/v1/models", [](const glimmer::HttpRequest&) {
            glimmer::HttpResponse r;
            r.body = R"({"object":"list","data":[{"id":"muse-glimmer-30b","object":"model","created":1735300000,"owned_by":"vegapulse"}]})";
            return r;
        });
        
        server.route("GET", "/models", [](const glimmer::HttpRequest&) {
            glimmer::HttpResponse r;
            r.body = R"({"object":"list","data":[{"id":"muse-glimmer-30b","object":"model","created":1735300000,"owned_by":"vegapulse"}]})";
            return r;
        });

        server.route_stream("POST", "/v1/chat/completions", [&](const glimmer::HttpRequest& req, int fd) -> bool {
            std::string user_msg, formatted; int max_toks = 256; bool is_stream = false;
            parse_req(req.body, user_msg, formatted, max_toks, is_stream);
            if (!is_stream) return false;

            // v1.5.1: formatted из парсера messages[]; fallback — одиночный user-шаблон
            if (formatted.empty()) formatted = "<|begin_of_text|><|start|>user<|message|>" + user_msg + "<|eot|><|start|>assistant";

            std::vector<int> prompt_ids = tokenizer.encode(formatted, false);
            glimmer::HttpServer::begin_sse(fd);
            
            std::string reasoning_text; // накопленные размышления для SSE
            
            run_generation(prompt_ids, max_toks, 
                [&](const std::string& piece) {
                    // Контент для пользователя
                    if (!piece.empty()) {
                        glimmer::HttpServer::send_sse_chunk(fd,
                            R"({"id":"chatcmpl-glim","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":")" +
                            escape_json(piece) + R"("}}]})");
                    }
                },
                [&](const std::string& reasoning_piece) {
                    // Размышления модели (reasoning_content)
                    if (!reasoning_piece.empty()) {
                        reasoning_text += reasoning_piece;
                        glimmer::HttpServer::send_sse_chunk(fd,
                            R"({"id":"chatcmpl-glim","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":")" +
                            escape_json(reasoning_piece) + R"("}}]})");
                    }
                });
            
            glimmer::HttpServer::send_sse_chunk(fd, R"({"id":"chatcmpl-glim","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})");
            glimmer::HttpServer::send_all(fd, "data: [DONE]\n\n");
            return true;
        });

        server.route("POST", "/v1/chat/completions", [&](const glimmer::HttpRequest& req) {
            std::string user_msg, formatted; int max_toks = 256; bool is_stream = false;
            parse_req(req.body, user_msg, formatted, max_toks, is_stream);
            // v1.5.1: formatted из парсера messages[]; fallback — одиночный user-шаблон
            if (formatted.empty()) formatted = "<|begin_of_text|><|start|>user<|message|>" + user_msg + "<|eot|><|start|>assistant";
            std::vector<int> prompt_ids = tokenizer.encode(formatted, false);
            std::string full_text;
            std::string reasoning_text;
            
            int gen = run_generation(prompt_ids, max_toks, 
                [&](const std::string& piece) { full_text += piece; },
                [&](const std::string& reasoning_piece) { reasoning_text += reasoning_piece; });

            glimmer::HttpResponse resp;
            resp.body = R"({"id":"chatcmpl-glim","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant")";
            if (!reasoning_text.empty()) {
                resp.body += R"(,"reasoning_content":")" + escape_json(reasoning_text) + R"(")";
            }
            resp.body += R"(,"content":")" + escape_json(full_text) + R"("},"finish_reason":"stop"}],"usage":{"prompt_tokens":)" +
                        std::to_string(prompt_ids.size()) + R"(,"completion_tokens":)" + std::to_string(gen) +
                        R"(,"total_tokens":)" + std::to_string(prompt_ids.size() + gen) + R"(}})";
            return resp;
        });

        server.start(port);
        return 0;
    }

    // === CLI mode (существующая логика) ===

    std::vector<int> prompt_ids = { static_cast<int>(vocab.bos_id) };
    if (!prompt_path.empty()) {
        std::ifstream pf(prompt_path, std::ios::binary);
        if (pf) {
            uint32_t cnt = 0;
            pf.read(reinterpret_cast<char*>(&cnt), 4);
            prompt_ids.resize(cnt);
            pf.read(reinterpret_cast<char*>(prompt_ids.data()), cnt * sizeof(int));
        }
    }

    glimmer::DFlashDrafter drafter;
    std::vector<__half> mask_embd;
    if (use_spec) {
        drafter.init(0);
        drafter.load(weights_dir + "/dflash_gpu0.glim");
        drafter.target_feats_on_dev = true;
        engine.d_gpu0_topk_src = drafter.d_block_norm + glimmer::HIDDEN_SIZE;
        drafter.anchor_on_dev = true;
        engine.get_raw_token_embd(glimmer::DFLASH_MASK_TOKEN, mask_embd);
    }

    auto t_pf0 = std::chrono::high_resolution_clock::now();
    int next_tok = static_cast<int>(vocab.bos_id);
    constexpr size_t PF_CHUNK = 256;
    for (size_t i = 0; i < prompt_ids.size(); i += PF_CHUNK) {
        size_t cnt = std::min(PF_CHUNK, prompt_ids.size() - i);
        bool is_last = (i + cnt == prompt_ids.size());
        engine.capture_hidden = use_spec;
        next_tok = engine.forward_prefill_chunk(prompt_ids.data() + i, static_cast<int>(cnt), is_last);
        if (use_spec) {
            for (size_t off = 0; off < cnt; off += 16) { size_t sub = std::min<size_t>(16, cnt - off); drafter.encode_inject_batch_dev(engine.d_hidden_snap[0] + off * 5 * glimmer::HIDDEN_SIZE, static_cast<int>(i + off), static_cast<int>(sub)); }
        }
    }
    engine.capture_hidden = false;
    double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_pf0).count();
    printf("[perf] Prefill %zu tokens in %.2f ms -> %.2f tok/s\n", prompt_ids.size(), pf_ms, prompt_ids.size() * 1000.0 / pf_ms);

    // 2. Decode генерация (bs=1 или Speculative DFlash-2)
    printf("\n=== Generating %d tokens (TP=2, 52 layers, %s) ===\n",
           gen_tokens, use_spec ? "Speculative DFlash-2" : "bs=1");
    double decode_ms = 0.0;
    int generated = 0;
    int spec_steps = 0;

    if (!use_spec) {
        for (int step = 0; step < gen_tokens; ++step) {
            printf("%s", vocab.decode_token(next_tok).c_str());
            if (static_cast<uint32_t>(next_tok) == vocab.eos_id || next_tok == 200008) break;

            auto t0 = std::chrono::high_resolution_clock::now();
            next_tok = engine.forward_token(next_tok);
            auto t1 = std::chrono::high_resolution_clock::now();

            decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            generated++;
        }
    } else {
        auto lm_cb = [&engine](const __half* h_blk, int cnt, std::vector<std::vector<int>>& ids, std::vector<std::vector<float>>& vals) {
            engine.compute_batch_topk16_from_hidden(h_blk, cnt, ids, vals);
        };
        std::vector<__half> anchor_embd;
        std::vector<int> accepted;
        int cur_tok = next_tok;
        // Адаптивная спекуляция: EMA числа принятых токенов на шаг. При низкой
        // предсказуемости текста (acc_ema < 1.55) переключаемся на 16 шагов
        // чистого bs=1 без драфтера — не тратим время на batch=4 верификацию.
        float acc_ema = 2.5f;
        int fallback_rem = 0;

        while (generated < gen_tokens) {
            printf("%s", vocab.decode_token(cur_tok).c_str());
            if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;

            if (fallback_rem > 0) {
                // bs=1 шаг без драфтера (единый Q8 KV-кэш, C1-путь forward_token)
                auto t0 = std::chrono::high_resolution_clock::now();
                int tok_pos = engine.kv[0].cur_seq_len;
                engine.capture_hidden = true;
                int next_t = engine.forward_token(cur_tok);
                engine.capture_hidden = false;
                // Синхронизируем KV драфтера: инжект скрытого состояния обработанного
                // токена на его позицию (иначе у драфтера дыра в KV после серии bs=1).
                drafter.encode_inject_dev(engine.d_hidden_snap[0], tok_pos);
                auto t1 = std::chrono::high_resolution_clock::now();
                decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                fallback_rem--;
                if (fallback_rem == 0) acc_ema = 2.0f;  // чистый рестарт статистики драфтера
                cur_tok = next_t;
                generated++;
                continue;
            }

            auto t0 = std::chrono::high_resolution_clock::now();
            int inject_pos = engine.kv[0].cur_seq_len;
            const __half* anchor_dev = engine.get_raw_token_embd_dev0_ptr(cur_tok);

            auto draft = drafter.draft_block(engine.d_hidden_snap[0], anchor_dev,
                                             mask_embd.data(), inject_pos, cur_tok, lm_cb, 0.05f, 3);
            int n_acc = engine.forward_speculative(cur_tok, draft, accepted);

            // EMA-трекинг эффективности драфтера (n_acc >= 1 всегда: верифицированный токен)
            acc_ema = 0.85f * acc_ema + 0.15f * static_cast<float>(n_acc);
            if (acc_ema < 1.55f) fallback_rem = 16;

            // Батчевый encode+inject всех принятых draft-токенов на GPU (без CPU-синхронизаций)
            if (n_acc > 1) {
                drafter.encode_inject_batch_dev(engine.d_hidden_snap[0] + 5 * glimmer::HIDDEN_SIZE, inject_pos + 1, n_acc - 1);
            }
            if (n_acc > 1) {
                const __half* last_snap = engine.d_hidden_snap[0] + static_cast<size_t>(n_acc - 1) * 5 * glimmer::HIDDEN_SIZE;
                GLIM_HIP_CHECK(hipMemcpy(engine.d_hidden_snap[0], last_snap, 5 * glimmer::HIDDEN_SIZE * sizeof(__half), hipMemcpyDeviceToDevice));
            }
            auto t1 = std::chrono::high_resolution_clock::now();

            decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            spec_steps++;

            for (int a = 0; a < n_acc - 1 && generated + 1 < gen_tokens; ++a) {
                generated++;
                printf("%s", vocab.decode_token(accepted[a]).c_str());
                if (static_cast<uint32_t>(accepted[a]) == vocab.eos_id || accepted[a] == 200008) {
                    cur_tok = accepted[a];
                    break;
                }
            }
            if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;
            cur_tok = accepted[n_acc - 1];
            generated++;
        }
    }

    double tok_s = (generated > 0 && decode_ms > 0.0) ? (generated * 1000.0 / decode_ms) : 0.0;
    printf("\n\n[perf] Generated %d tokens in %.2f ms -> %.2f tok/s (avg %.2f ms/tok",
           generated, decode_ms, tok_s, generated > 0 ? decode_ms / generated : 0.0);
    if (use_spec && spec_steps > 0) {
        printf(", avg %.2f tok/step", static_cast<double>(generated) / spec_steps);
    }
    printf(")\n");
    return 0;
}
