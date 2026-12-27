#!/usr/bin/env python3
"""
VegaPulse v1.5.0 Benchmark Comparison Script
Compares VegaPulse v1.5.0 with llama.cpp reference benchmarks.
"""

import argparse
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request
import json
from pathlib import Path

# Reference benchmarks from llama_cpp_128k_results.md
LLAMA_REFERENCE = {
    1024: {"prompt_tokens": 1296, "prefill_tps": 181.92, "ttft_s": 7.12, "decode_tps": 69.56, "ms_per_tok": 14.38},
    4096: {"prompt_tokens": 4590, "prefill_tps": 260.11, "ttft_s": 17.65, "decode_tps": 31.42, "ms_per_tok": 31.83},
    8192: {"prompt_tokens": 8822, "prefill_tps": 269.23, "ttft_s": 32.77, "decode_tps": 31.50, "ms_per_tok": 31.74},
    16384: {"prompt_tokens": 17529, "prefill_tps": 261.43, "ttft_s": 67.05, "decode_tps": 30.20, "ms_per_tok": 33.11},
    32768: {"prompt_tokens": 34975, "prefill_tps": 245.98, "ttft_s": 142.19, "decode_tps": 33.06, "ms_per_tok": 30.24},
    65536: {"prompt_tokens": 68665, "prefill_tps": 226.92, "ttft_s": 302.59, "decode_tps": 35.26, "ms_per_tok": 28.36},
    131072: {"prompt_tokens": 137078, "prefill_tps": 202.30, "ttft_s": 677.58, "decode_tps": 36.50, "ms_per_tok": 27.40},
}

CONTEXT_LENGTHS = [1024, 4096, 8192, 16384, 32768, 65536, 131072]


def generate_prompt_files(weights_dir: str, max_ctx: int) -> dict:
    """Generate binary prompt files for each context length."""
    base_prompt_path = os.path.join(weights_dir, "test_prompt.bin")
    if not os.path.exists(base_prompt_path):
        print(f"ERROR: Base prompt not found: {base_prompt_path}")
        sys.exit(1)
    
    # Read base prompt
    with open(base_prompt_path, 'rb') as f:
        cnt = struct.unpack('<I', f.read(4))[0]
        base_tokens = struct.unpack(f'<{cnt}i', f.read(cnt * 4))
    
    print(f"Base prompt: {cnt} tokens")
    
    prompt_files = {}
    bos = 200000
    
    for ctx in CONTEXT_LENGTHS:
        if ctx > max_ctx:
            continue
        
        # Build prompt: BOS + repeated base tokens
        prompt = [bos]
        while len(prompt) < ctx:
            prompt.extend(base_tokens)
        prompt = prompt[:ctx]
        
        # Write binary file
        output_path = f"/tmp/bench_p_{ctx}.bin"
        with open(output_path, 'wb') as f:
            f.write(struct.pack('<I', len(prompt)))
            f.write(struct.pack(f'<{len(prompt)}i', *prompt))
        
        prompt_files[ctx] = output_path
        print(f"Generated {output_path} ({len(prompt)} tokens)")
    
    return prompt_files


def run_vegapulse_bench(weights_dir: str, bin_path: str, prompt_file: str, ctx: int) -> dict | None:
    """Run VegaPulse benchmark and parse metrics."""
    cmd = [
        bin_path,
        "--weights", weights_dir,
        "--prompt", prompt_file,
        "--ctx", "131072",
        "--tokens", "128",
        "--spec"
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        output = result.stdout + result.stderr
        
        if result.returncode != 0:
            print(f"ERROR: vegapulse-cli failed with code {result.returncode}")
            print(output[-500:])
            return None
        
        # Parse Prefill metrics
        prefill_match = re.search(r'\[perf\] Prefill (\d+) tokens in ([\d.]+) ms -> ([\d.]+) tok/s', output)
        if not prefill_match:
            print("WARNING: Could not parse Prefill metrics")
            return None
        
        prefill_toks = int(prefill_match.group(1))
        prefill_ms = float(prefill_match.group(2))
        prefill_tps = float(prefill_match.group(3))
        ttft_s = prefill_ms / 1000.0
        
        # Parse Generated metrics
        gen_match = re.search(
            r'\[perf\] Generated (\d+) tokens in ([\d.]+) ms -> ([\d.]+) tok/s '
            r'\(avg ([\d.]+) ms/tok, avg ([\d.]+) tok/step\)',
            output
        )
        
        if gen_match:
            gen_toks = int(gen_match.group(1))
            gen_ms = float(gen_match.group(2))
            decode_tps = float(gen_match.group(3))
            ms_per_tok = float(gen_match.group(4))
            tok_per_step = float(gen_match.group(5))
        else:
            # Fallback: try without tok/step
            gen_match = re.search(
                r'\[perf\] Generated (\d+) tokens in ([\d.]+) ms -> ([\d.]+) tok/s '
                r'\(avg ([\d.]+) ms/tok\)',
                output
            )
            if gen_match:
                gen_toks = int(gen_match.group(1))
                gen_ms = float(gen_match.group(2))
                decode_tps = float(gen_match.group(3))
                ms_per_tok = float(gen_match.group(4))
                tok_per_step = 0.0
            else:
                print("WARNING: Could not parse Generated metrics")
                return None
        
        return {
            "ctx": ctx,
            "prefill_toks": prefill_toks,
            "prefill_tps": prefill_tps,
            "ttft_s": ttft_s,
            "decode_tps": decode_tps,
            "ms_per_tok": ms_per_tok,
            "tok_per_step": tok_per_step,
        }
        
    except subprocess.TimeoutExpired:
        print(f"ERROR: Benchmark timed out for ctx={ctx}")
        return None
    except Exception as e:
        print(f"ERROR: {e}")
        return None


def run_http_server_test(weights_dir: str, bin_path: str) -> dict | None:
    """Run HTTP server test for cache and reasoning_content."""
    port = 8089
    
    # Start server
    cmd = [bin_path, "--weights", weights_dir, "--port", str(port), "--spec"]
    print(f"Starting HTTP server on port {port}...")
    
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    # Wait for server to be ready
    max_wait = 60
    waited = 0
    while waited < max_wait:
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2)
            break
        except:
            time.sleep(1)
            waited += 1
    
    if waited >= max_wait:
        print("ERROR: Server did not start within 60s")
        proc.terminate()
        return None
    
    print("Server ready")
    
    # Send two requests with common system prompt
    system_prompt = "You are a helpful assistant. Hello, my name is"
    
    results = {"cache_hit": False, "reasoning_content": False, "content": False}
    
    for i in range(2):
        data = json.dumps({
            "messages": [{"role": "user", "content": system_prompt}],
            "max_tokens": 256,
            "temperature": 0.7
        }).encode('utf-8')
        
        req = urllib.request.Request(
            f"http://localhost:{port}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"}
        )
        
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                response_text = resp.read().decode('utf-8')

                if "reasoning_content" in response_text:
                    results["reasoning_content"] = True

                if "content" in response_text:
                    results["content"] = True

        except Exception as e:
            print(f"Request {i+1} failed: {e}")

    # Stop server: terminate + communicate (НЕ wait() — он не дренирует пайпы stdout/stderr,
    # из-за чего сервер может заблокироваться на записи и лог [cache] потеряется).
    proc.terminate()
    try:
        out_bytes, err_bytes = proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        out_bytes, err_bytes = proc.communicate()
    server_output = (out_bytes or b"").decode('utf-8', errors='replace') + \
                    (err_bytes or b"").decode('utf-8', errors='replace')

    # v1.6.0: cache-hit детектится по логу сервера "[cache] prompt=N tokens, hit=M tokens ...",
    # а не по HTTP-ответу. Ищем любую строку [cache] prompt= с hit= > 0.
    for m in re.finditer(r"\[cache\] prompt=(\d+) tokens, hit=(\d+) tokens", server_output):
        if int(m.group(2)) > 0:
            results["cache_hit"] = True
            break
    
    print("\n=== HTTP Server Test Summary ===")
    print(f"Cache hit detected: {'✓' if results['cache_hit'] else '✗'}")
    print(f"reasoning_content present: {'✓' if results['reasoning_content'] else '✗'}")
    print(f"content field present: {'✓' if results['content'] else '✗'}")
    print("==============================\n")
    
    return results


def generate_markdown_table(vegapulse_results: list, llama_results: dict, http_test: dict | None) -> str:
    """Generate Markdown comparison table."""
    lines = [
        "# VegaPulse v1.5.0 vs llama.cpp Benchmark Comparison",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## VegaPulse v1.5.0 Results",
        "",
        "| Context | Prefill tok/s | TTFT (s) | Gen tokens | Decode tok/s | ms/tok | tok/step |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    
    for r in vegapulse_results:
        lines.append(
            f"| {r['ctx']} | {r['prefill_tps']:.2f} | {r['ttft_s']:.2f} | 128 | "
            f"**{r['decode_tps']:.2f}** | {r['ms_per_tok']:.2f} | {r['tok_per_step']:.2f} |"
        )
    
    lines.extend([
        "",
        "## llama.cpp Reference (from llama_cpp_128k_results.md)",
        "",
        "| Context | Prompt tokens | Prefill tok/s | TTFT (s) | Gen tokens | Decode tok/s | ms/tok |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    
    for ctx in CONTEXT_LENGTHS:
        if ctx in llama_results:
            ref = llama_results[ctx]
            lines.append(
                f"| {ctx} | {ref['prompt_tokens']} | {ref['prefill_tps']:.2f} | "
                f"{ref['ttft_s']:.2f} | 128 | **{ref['decode_tps']:.2f}** | {ref['ms_per_tok']:.2f} |"
            )
    
    lines.extend([
        "",
        "## HTTP Server Test",
        "",
        f"- Cache hit detected: {'✓' if http_test and http_test.get('cache_hit') else '✗'}",
        f"- reasoning_content present: {'✓' if http_test and http_test.get('reasoning_content') else '✗'}",
        f"- content field present: {'✓' if http_test and http_test.get('content') else '✗'}",
        "",
    ])
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="VegaPulse v1.5.0 Benchmark Comparison")
    parser.add_argument("--weights", default="/weights", help="Weights directory")
    parser.add_argument("--bin", default="/work/build/vegapulse-cli", help="vegapulse-cli binary path")
    parser.add_argument("--gguf", help="GGUF model path for llama-muse comparison")
    parser.add_argument("--draft-gguf", help="GGUF draft model for llama-muse")
    parser.add_argument("--out", default="/work/bench_comparison_v15.md", help="Output markdown file")
    parser.add_argument("--max-ctx", type=int, default=131072, help="Maximum context length")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("VegaPulse v1.5.0 Benchmark Comparison")
    print("=" * 60)
    print(f"Weights: {args.weights}")
    print(f"Binary: {args.bin}")
    print(f"Output: {args.out}")
    print()
    
    # Check prerequisites
    if not os.path.exists(args.bin):
        print(f"ERROR: Binary not found: {args.bin}")
        sys.exit(1)
    
    # Generate prompt files
    print("Step 1: Generating prompt files...")
    prompt_files = generate_prompt_files(args.weights, args.max_ctx)
    print()
    
    # Run VegaPulse benchmarks
    print("Step 2: Running VegaPulse benchmarks...")
    vegapulse_results = []
    
    for ctx in CONTEXT_LENGTHS:
        if ctx > args.max_ctx:
            continue
        
        if ctx not in prompt_files:
            continue
        
        result = run_vegapulse_bench(args.weights, args.bin, prompt_files[ctx], ctx)
        if result:
            vegapulse_results.append(result)
    
    print()
    
    # Run HTTP server test
    print("Step 3: Running HTTP server test...")
    http_test = run_http_server_test(args.weights, args.bin)
    print()
    
    # Use reference llama.cpp results
    print("Step 4: Using llama.cpp reference results...")
    llama_results = LLAMA_REFERENCE
    print()
    
    # Generate markdown table
    print("Step 5: Generating markdown table...")
    markdown = generate_markdown_table(vegapulse_results, llama_results, http_test)
    
    # Save to file
    with open(args.out, 'w') as f:
        f.write(markdown)
    
    print(f"Results saved to: {args.out}")
    print()
    print(markdown)
    
    # Cleanup
    for path in prompt_files.values():
        if os.path.exists(path):
            os.remove(path)
    
    print("Cleanup complete.")


if __name__ == "__main__":
    main()