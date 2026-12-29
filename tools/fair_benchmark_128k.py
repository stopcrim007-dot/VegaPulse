#!/usr/bin/env python3
"""
Fair 1K -> 128K Context Benchmark: VegaPulse v3.2.0 (TP=2) vs llama-muse (llama.cpp-rocm7 + DFlash-2)
Uses identical source-code prompts from the VegaPulse repository for both engines.

Запуск (всё внутри контейнера ruby-gfx906:2.2.2 — в нём ROCm 7.14,
совместимый и с VegaPulse, и с llama.cpp-rocm7):

  # 1. Остановить ruby-llm (освободить GPU):  ~/ai/stop-ruby.sh
  # 2. Запустить бенчмарк:
  podman run --rm -it \
    --device=/dev/kfd --device=/dev/dri --group-add keep-groups \
    --security-opt seccomp=unconfined \
    -v ~/projects/glimmer-gfx906:/work:Z \
    -v ~/ai/llama.cpp-rocm7:/workspace:Z \
    -v ~/ai/Strata-data/models/Muse-Glimmer-1.5-30B:/models:ro \
    ghcr.io/g0ldd1/ruby-gfx906:2.2.2 \
    python3 /work/tools/fair_benchmark_128k.py \
      --gguf /models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
      --draft-gguf /models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf

Ожидаемая раскладка монтиваний (совпадает с дефолтами аргументов):
  /work       — репозиторий VegaPulse (build/vegapulse-cli, weights/)
  /workspace  — llama.cpp-rocm7 (build/bin/llama-speculative, build/bin/llama-tokenize)
  /models     — GGUF-модели Muse-Glimmer-1.5-30B

Схема контекста (fair): промпт ровно L токенов для обоих движков;
n_ctx обоих движков = L + 256 (запас под генерацию 128 токенов + окно драфта).
У VegaPulse --ctx округляется вверх до степени двойки (инвариант page_mask
в PagedKVCache::init); размер KV-пула на скорость не влияет — ядра внимания
итерируются по фактической длине последовательности (attn_len_base).
"""

import argparse
import array
import os
import re
import struct
import subprocess
import sys
import time

CONTEXT_LENGTHS = [1024, 4096, 8192, 16384, 32768, 65536, 131072]

CORPUS_FILES = [
    "src/comm_b760.hpp",
    "src/kv_cache.hpp",
    "src/engine.hpp",
    "src/kernels_wave64.hip",
    "src/dflash.hpp",
    "README.md",
]


def load_vocab_and_merges(weights_dir: str):
    vocab_path = os.path.join(weights_dir, "vocab.bin")
    with open(vocab_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GLVC", f"Bad vocab magic: {magic}"
        vocab_size, bos_id, eos_id = struct.unpack("<III", f.read(12))
        id_to_bytes = []
        for _ in range(vocab_size):
            score, length = struct.unpack("<fH", f.read(6))
            raw = f.read(length)
            id_to_bytes.append(raw)
    return vocab_size, bos_id, eos_id, id_to_bytes


def build_gpt2_unicode_to_byte():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): bytes([b]) for b, c in zip(bs, cs)}


def decode_tokens(ids, id_to_bytes, u2b):
    out = bytearray()
    for tid in ids:
        if tid < 0 or tid >= len(id_to_bytes) or tid >= 200000:
            continue
        s = id_to_bytes[tid].decode("utf-8", errors="replace")
        for ch in s:
            if ch in u2b:
                out.extend(u2b[ch])
            else:
                out.extend(ch.encode("utf-8"))
    return out.decode("utf-8", errors="replace")


def next_pow2(n: int) -> int:
    """Ближайшая степень двойки >= n.

    VegaPulse требует --ctx степенью двойки: PagedKVCache::init считает
    max_pages_global = ctx/16 и page_mask = max_pages-1 для ring-safe
    индексации (инвариант "всегда степень двойки", kv_cache.hpp:159-161).
    Запас +256 к длине промпта нужен под генерацию 128 токенов + окно драфта.
    """
    p = 1
    while p < n:
        p <<= 1
    return p


def prepare_identical_prompts(repo_dir: str, weights_dir: str, llama_bin: str, gguf_path: str, out_dir: str, max_ctx: int):
    os.makedirs(out_dir, exist_ok=True)
    _, bos_id, _, id_to_bytes = load_vocab_and_merges(weights_dir)
    u2b = build_gpt2_unicode_to_byte()

    chunks = []
    for rel in CORPUS_FILES:
        p = os.path.join(repo_dir, rel)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                chunks.append(f"// === FILE: {rel} ===\n" + f.read() + "\n\n")
    full_text = "".join(chunks)
    if not full_text:
        print("ERROR: No corpus files found in repo_dir")
        sys.exit(1)

    while len(full_text) < 700_000:
        full_text += full_text

    raw_corpus_path = os.path.join(out_dir, "corpus_raw.txt")
    with open(raw_corpus_path, "w", encoding="utf-8") as f:
        f.write(full_text[:700_000])

    llama_dir = os.path.dirname(llama_bin)
    tok_bin = os.path.join(llama_dir, "llama-tokenize")
    if not os.path.exists(tok_bin):
        print(f"ERROR: llama-tokenize not found at {tok_bin}")
        print("       Соберите: podman run --rm -v ~/ai/llama.cpp-rocm7:/workspace:Z -w /workspace/build \\")
        print("         ghcr.io/g0ldd1/ruby-gfx906:2.2.2 ninja llama-tokenize")
        sys.exit(1)

    # llama-* binaries need their own dir in LD_LIBRARY_PATH (libllama-cli-impl.so etc.)
    llama_env = dict(os.environ)
    llama_env["LD_LIBRARY_PATH"] = llama_dir + (":" + llama_env["LD_LIBRARY_PATH"] if llama_env.get("LD_LIBRARY_PATH") else "")

    res = subprocess.run(
        [tok_bin, "-m", gguf_path, "-f", raw_corpus_path, "--ids"],
        capture_output=True, encoding="utf-8", errors="replace", check=True, env=llama_env
    )
    all_ids = [int(x) for x in re.findall(r"\d+", res.stdout)]
    if not all_ids or all_ids[0] != bos_id:
        all_ids = [bos_id] + all_ids

    print(f"[prep] Tokenized repository corpus: {len(all_ids)} tokens available")

    prompt_pairs = {}
    question_suffix = "\n\n// Question: Summarize the memory synchronization protocol above in 3 bullet points.\n"
    q_res = subprocess.run(
        [tok_bin, "-m", gguf_path, "-p", question_suffix, "--ids", "--no-bos"],
        capture_output=True, encoding="utf-8", errors="replace", check=True, env=llama_env
    )
    q_ids = [int(x) for x in re.findall(r"\d+", q_res.stdout)]

    for ctx in CONTEXT_LENGTHS:
        if ctx > max_ctx:
            continue
        body_len = ctx - len(q_ids)
        exact_ids = all_ids[:body_len] + q_ids
        assert len(exact_ids) == ctx

        bin_file = os.path.join(out_dir, f"prompt_{ctx}.bin")
        txt_file = os.path.join(out_dir, f"prompt_{ctx}.txt")

        with open(bin_file, "wb") as fb:
            fb.write(struct.pack("<I", len(exact_ids)))
            fb.write(array.array("i", exact_ids).tobytes())

        exact_text = decode_tokens(exact_ids[1:], id_to_bytes, u2b)
        with open(txt_file, "w", encoding="utf-8") as ft:
            ft.write(exact_text)

        prompt_pairs[ctx] = (bin_file, txt_file)
        print(f"[prep] ctx={ctx:6d} -> {bin_file} & {txt_file} ready")

    return prompt_pairs


def run_vegapulse(vp_bin: str, weights_dir: str, bin_file: str, ctx_len: int) -> dict | None:
    # --ctx: степень двойки >= ctx_len+256 (инвариант page_mask + запас под
    # генерацию 128 токенов и окно драфта). Размер пула на скорость не влияет:
    # ядра внимания итерируются по фактической attn_len_base (kv_cache.hpp:202).
    cmd = [
        vp_bin,
        "--weights", weights_dir,
        "--prompt", bin_file,
        "--ctx", str(next_pow2(ctx_len + 256)),
        "--tokens", "128",
        "--spec", "--max-draft", "3"
    ]
    print(f"  [VegaPulse] ctx={ctx_len} ...")
    res = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=3600)
    out = res.stdout + res.stderr
    m_pf = re.search(r"\[perf\] Prefill (\d+) tokens in ([\d.]+) ms -> ([\d.]+) tok/s", out)
    m_gen = re.search(r"\[perf\] Generated (\d+) tokens in ([\d.]+) ms -> ([\d.]+) tok/s \(avg ([\d.]+) ms/tok, avg ([\d.]+) tok/step\)", out)
    if not m_pf or not m_gen:
        print("  [VegaPulse] Parse failed:\n", out[-400:])
        return None
    return {
        "prefill_tps": float(m_pf.group(3)),
        "ttft_s": float(m_pf.group(2)) / 1000.0,
        "decode_tps": float(m_gen.group(3)),
        "ms_per_tok": float(m_gen.group(4)),
        "tok_per_step": float(m_gen.group(5)),
    }


def run_llama_muse(llama_bin: str, gguf_path: str, draft_gguf: str, txt_file: str, ctx_len: int) -> dict | None:
    # ВАЖНО: бинарник — llama-speculative (единственный CLI с одновременно
    # --model-draft/--spec-draft-n-max и печатью таймингов):
    #   - llama-completion: НЕ поддерживает --model-draft (gated to SPECULATIVE/SERVER/CLI/IMATRIX)
    #   - llama-cli: поддерживает spec-флаги, но НЕ печатает "prompt eval time"/"eval time"
    # llama-speculative печатает тайминги ДВАЖДЫ: сначала драфт (llama_perf_context_print),
    # потом цель (common_perf_print) — берём ПОСЛЕДНЕЕ совпадение (секция target).
    cmd = [
        llama_bin,
        "-m", gguf_path,
        "--model-draft", draft_gguf,
        "--spec-draft-n-max", "6",
        "-c", str(ctx_len + 256),  # промпт ctx_len + запас под 128 генерируемых + драфт
        "-ngl", "99",
        "--split-mode", "layer",
        "--tensor-split", "44,56",
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "-n", "128",
        "-f", txt_file,
    ]
    print(f"  [llama-muse] ctx={ctx_len} ...")
    llama_env = dict(os.environ)
    llama_dir = os.path.dirname(llama_bin)
    llama_env["LD_LIBRARY_PATH"] = llama_dir + (":" + llama_env["LD_LIBRARY_PATH"] if llama_env.get("LD_LIBRARY_PATH") else "")
    res = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=3600, env=llama_env)
    out = res.stdout + res.stderr
    pf_matches = re.findall(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([\d.]+)\s*tokens per second\)", out)
    ev_matches = re.findall(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)", out)
    if not pf_matches or not ev_matches:
        print("  [llama-muse] Parse failed:\n", out[-500:])
        return None
    pf = pf_matches[-1]  # секция target (печатается после секции draft)
    ev = ev_matches[-1]
    return {
        "actual_toks": int(pf[1]),
        "prefill_tps": float(pf[2]),
        "ttft_s": float(pf[0]) / 1000.0,
        "decode_tps": float(ev[3]),
        "ms_per_tok": float(ev[2]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/work")
    ap.add_argument("--weights", default="/work/weights")
    ap.add_argument("--vp-bin", default="/work/build/vegapulse-cli")
    ap.add_argument("--llama-bin", default="/workspace/build/bin/llama-speculative")
    ap.add_argument("--gguf", default="/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    ap.add_argument("--draft-gguf", default="/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--prompts-dir", default="/tmp/fair_prompts")
    ap.add_argument("--out", default="/work/fair_benchmark_128k.md")
    ap.add_argument("--prep-only", action="store_true",
                    help="сгенерировать промпты и выйти (без запуска GPU-бенчмарка)")
    args = ap.parse_args()

    # Fail-fast checks before the (long) benchmark
    for p, name in [(args.vp_bin, "vegapulse-cli"), (args.llama_bin, "llama-speculative"),
                    (args.gguf, "main GGUF"), (args.draft_gguf, "draft GGUF"),
                    (os.path.join(args.weights, "vocab.bin"), "vocab.bin")]:
        if not os.path.exists(p):
            print(f"ERROR: {name} not found: {p}")
            sys.exit(1)

    prompts = prepare_identical_prompts(args.repo, args.weights, args.llama_bin, args.gguf, args.prompts_dir, args.max_ctx)

    if args.prep_only:
        print(f"\n[prep-only] Done. Prompts in {args.prompts_dir}")
        return

    rows = []
    for ctx, (bin_f, txt_f) in prompts.items():
        print(f"\n=== Benchmarking Context = {ctx} tokens ===")
        vp = run_vegapulse(args.vp_bin, args.weights, bin_f, ctx)
        lm = run_llama_muse(args.llama_bin, args.gguf, args.draft_gguf, txt_f, ctx)
        rows.append((ctx, vp, lm))

    lines = [
        "# Fair Head-to-Head Benchmark: VegaPulse v3.2.0 (TP=2) vs llama-muse (1K -> 128K)",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        "**Corpus:** Identical C++20/HIP repository source code tokenized to exact lengths (`1024` .. `131072` tokens).  ",
        "**Hardware:** 2x AMD Instinct MI50 / Radeon Pro VII (`gfx906`, 32 GB HBM2), B760 (`PCIe x16 + x4`, no P2P).",
        "",
        "| Context | VegaPulse Prefill | llama-muse Prefill | VegaPulse Decode | llama-muse Decode | Decode Delta | VegaPulse tok/step |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ctx, vp, lm in rows:
        vp_pf = f"{vp['prefill_tps']:.2f} tok/s" if vp else "ERR"
        lm_pf = f"{lm['prefill_tps']:.2f} tok/s" if lm else "ERR"
        vp_dc = f"**{vp['decode_tps']:.2f} tok/s**" if vp else "ERR"
        lm_dc = f"{lm['decode_tps']:.2f} tok/s" if lm else "ERR"
        if vp and lm and lm["decode_tps"] > 0:
            diff = (vp["decode_tps"] - lm["decode_tps"]) / lm["decode_tps"] * 100.0
            delta = f"**{diff:+.1f}%**"
        else:
            delta = "-"
        tps = f"{vp['tok_per_step']:.2f}" if vp else "-"
        lines.append(f"| {ctx} | {vp_pf} | {lm_pf} | {vp_dc} | {lm_dc} | {delta} | {tps} |")

    report = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)


if __name__ == "__main__":
    main()