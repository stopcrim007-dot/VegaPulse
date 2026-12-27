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

            while (generated < gen_tokens) {
                printf("%s", vocab.decode_token(cur_tok).c_str());
                if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;

                auto t0 = std::chrono::high_resolution_clock::now();
                int inject_pos = pp_engine.kv[0].cur_seq_len;
                pp_engine.get_raw_token_embd(cur_tok, anchor_embd);
                // Full DFlash-2 window: block_size = 16 (1 anchor + up to 15 draft)
                auto draft = drafter.draft_block(pp_engine.h_hidden_snap.data(), anchor_embd.data(),
                                                 mask_embd.data(), inject_pos, cur_tok, lm_cb, 0.05f, 3);
                int n_acc = pp_engine.forward_speculative(cur_tok, draft, accepted);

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

        auto parse_req = [](const std::string& body, std::string& user_msg, int& max_toks, bool& is_stream) {
            is_stream = body.find("\"stream\": true") != std::string::npos ||
                        body.find("\"stream\":true") != std::string::npos;
            max_toks = 256;
            size_t mt = body.find("\"max_tokens\":");
            if (mt != std::string::npos) {
                size_t num_s = body.find_first_of("0123456789", mt + 13);
                if (num_s != std::string::npos) max_toks = std::clamp(std::atoi(body.c_str() + num_s), 1, 4096);
            }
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
                                  std::function<void(const std::string&)> on_piece) -> int {
            engine.kv[0].rollback(0);
            engine.kv[1].rollback(0);
            if (use_spec) srv_drafter.kv.cur_len = 0;

            int next_tok = static_cast<int>(vocab.bos_id);
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                engine.capture_hidden = use_spec;
                next_tok = engine.forward_token(prompt_ids[i]);
                if (use_spec) {
                    // encode+inject целиком на GPU: без hipStreamSynchronize и хост-копий
                    srv_drafter.encode_inject_dev(engine.d_hidden_snap[0], static_cast<int>(i));
                }
            }
            engine.capture_hidden = false;

            int gen = 0;
            if (!use_spec) {
                while (gen < max_toks) {
                    if (static_cast<uint32_t>(next_tok) == vocab.eos_id || next_tok == 200008) break;
                    on_piece(vocab.decode_token(next_tok));
                    gen++;
                    next_tok = engine.forward_token(next_tok);
                }
            } else {
                auto lm_cb = [&engine](const __half* h_blk, int cnt, std::vector<std::vector<int>>& ids, std::vector<std::vector<float>>& vals) {
                    engine.compute_batch_topk16_from_hidden(h_blk, cnt, ids, vals);
                };
                std::vector<int> accepted;
                int cur_tok = next_tok;

                while (gen < max_toks) {
                    if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;
                    on_piece(vocab.decode_token(cur_tok));
                    gen++;
                    if (gen >= max_toks) break;

                    int inject_pos = engine.kv[0].cur_seq_len;
                    const __half* anchor_dev = engine.get_raw_token_embd_dev0_ptr(cur_tok);
                    auto draft = srv_drafter.draft_block(engine.d_hidden_snap[0], anchor_dev,
                                                         srv_mask_embd.data(), inject_pos, cur_tok, lm_cb, 0.05f, 3);
                    int n_acc = engine.forward_speculative(cur_tok, draft, accepted);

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
                        on_piece(vocab.decode_token(accepted[a]));
                        gen++;
                    }
                    if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;
                    cur_tok = accepted[n_acc - 1];
                }
            }
            return gen;
        };

        glimmer::HttpServer server;
        server.route("GET", "/health", [](const glimmer::HttpRequest&) {
            glimmer::HttpResponse r; r.body = R"({"status":"ok"})"; return r;
        });
        server.route("GET", "/v1/models", [](const glimmer::HttpRequest&) {
            glimmer::HttpResponse r; r.body = R"({"object":"list","data":[{"id":"muse-glimmer-30b","object":"model"}]})"; return r;
        });

        server.route_stream("POST", "/v1/chat/completions", [&](const glimmer::HttpRequest& req, int fd) -> bool {
            std::string user_msg; int max_toks = 256; bool is_stream = false;
            parse_req(req.body, user_msg, max_toks, is_stream);
            if (!is_stream) return false;

            std::string formatted = "<|turn|>user\n" + user_msg + "\n<|turn|>model\n<|thought|>\n\n";
            std::vector<int> prompt_ids = tokenizer.encode(formatted, true);
            glimmer::HttpServer::begin_sse(fd);
            run_generation(prompt_ids, max_toks, [&](const std::string& piece) {
                if (!piece.empty()) {
                    glimmer::HttpServer::send_sse_chunk(fd,
                        R"({"id":"chatcmpl-glim","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":")" +
                        escape_json(piece) + R"("}}]})");
                }
            });
            glimmer::HttpServer::send_sse_chunk(fd, R"({"id":"chatcmpl-glim","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})");
            glimmer::HttpServer::send_all(fd, "data: [DONE]\n\n");
            return true;
        });

        server.route("POST", "/v1/chat/completions", [&](const glimmer::HttpRequest& req) {
            std::string user_msg; int max_toks = 256; bool is_stream = false;
            parse_req(req.body, user_msg, max_toks, is_stream);
            std::string formatted = "<|turn|>user\n" + user_msg + "\n<|turn|>model\n<|thought|>\n\n";
            std::vector<int> prompt_ids = tokenizer.encode(formatted, true);
            std::string full_text;
            int gen = run_generation(prompt_ids, max_toks, [&](const std::string& piece) { full_text += piece; });

            glimmer::HttpResponse resp;
            resp.body = R"({"id":"chatcmpl-glim","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":")" +
                        escape_json(full_text) + R"("},"finish_reason":"stop"}],"usage":{"prompt_tokens":)" +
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

        while (generated < gen_tokens) {
            printf("%s", vocab.decode_token(cur_tok).c_str());
            if (static_cast<uint32_t>(cur_tok) == vocab.eos_id || cur_tok == 200008) break;

            auto t0 = std::chrono::high_resolution_clock::now();
            int inject_pos = engine.kv[0].cur_seq_len;
            const __half* anchor_dev = engine.get_raw_token_embd_dev0_ptr(cur_tok);

            auto draft = drafter.draft_block(engine.d_hidden_snap[0], anchor_dev,
                                             mask_embd.data(), inject_pos, cur_tok, lm_cb, 0.05f, 3);
            int n_acc = engine.forward_speculative(cur_tok, draft, accepted);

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
