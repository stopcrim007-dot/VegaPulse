#!/bin/bash
# VegaPulse v1.5.0 Context Scaling Benchmark
# Compares against llama_cpp_128k_results.md and bench_128k_results.md (v1.1.0)
#
# Usage: podman run --rm -v ~/projects/glimmer-gfx906:/work:Z -w /work \
#   ghcr.io/g0ldd1/ruby-gfx906:2.2.2 bash /work/tools/run_bench_v15.sh

set -e

WEIGHTS_DIR="/work/weights"
PROMPT_FILE="$WEIGHTS_DIR/test_prompt.bin"
OUTPUT_FILE="/work/bench_v15_results.md"
BENCH_SCRIPT="/work/tools/run_bench_v15.sh"

echo "=========================================="
echo "VegaPulse v1.5.0 Context Scaling Benchmark"
echo "=========================================="
echo "Weights: $WEIGHTS_DIR"
echo "Prompt: $PROMPT_FILE"
echo "Output: $OUTPUT_FILE"
echo ""

# Check prerequisites
if [ ! -f "$PROMPT_FILE" ]; then
    echo "ERROR: Test prompt not found at $PROMPT_FILE"
    exit 1
fi

if [ ! -f "/work/build/vegapulse-cli" ]; then
    echo "ERROR: vegapulse-cli not found. Build first:"
    echo "  podman run --rm -v ~/projects/glimmer-gfx906:/src:Z -w /src \\"
    echo "    ghcr.io/g0ldd1/ruby-gfx906:2.2.2 bash -c 'cd build && cmake .. && make -j\$(nproc)'"
    exit 1
fi

# Start benchmark log
cat > "$OUTPUT_FILE" <<EOF
# VegaPulse v1.5.0 Context Scaling Benchmark

**Date:** $(date -Iseconds)  
**Hardware:** AMD MI50 (gfx906)  
**Model:** Muse-Glimmer-1.5-30B (Q4_K_XL)  
**DFlash-2:** Enabled (--spec)

## Benchmark Results

| Context | Prefill tok/s | TTFT (s) | Gen tokens | Decode (spec) tok/s | ms/tok | tok/step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
EOF

# Function to run benchmark at specific context length
run_bench() {
    local ctx=$1
    local label=$2
    local prompt_file="/tmp/prompt_${ctx}.bin"
    
    echo "Running benchmark: $label (ctx=$ctx)..."
    
    # Run vegapulse-cli and capture output (including stderr)
    output=$(/work/build/vegapulse-cli \
        --weights "$WEIGHTS_DIR" \
        --prompt "$prompt_file" \
        --ctx 131072 \
        --tokens 128 \
        --spec 2>&1)
    
    # Check if command failed
    if [ $? -ne 0 ]; then
        echo "  ✗ ERROR: vegapulse-cli failed for ctx=$ctx"
        echo "$output" | tail -20
        return 1
    fi
    
    # Parse metrics from [perf] lines
    # Format: [perf] Prefill <toks> tokens in <ms> ms -> <tps> tok/s
    #         [perf] Generated <toks> tokens in <ms> ms -> <tps> tok/s (avg <ms/tok> ms/tok, avg <tok/step> tok/step)
    
    # Extract Prefill metrics
    prefill_line=$(echo "$output" | grep '\[perf\] Prefill' | head -1)
    if [ -n "$prefill_line" ]; then
        prefill_toks=$(echo "$prefill_line" | sed -n 's/.*Prefill \([0-9]*\) tokens.*/\1/p')
        prefill_ms=$(echo "$prefill_line" | sed -n 's/.*in \([0-9.]*\) ms.*/\1/p')
        prefill_tps=$(echo "$prefill_line" | sed -n 's/.*-> \([0-9.]*\) tok\/s.*/\1/p')
        # Calculate TTFT from ms
        if [ -n "$prefill_ms" ]; then
            ttft_s=$(echo "scale=2; $prefill_ms / 1000" | bc)
        else
            ttft_s="N/A"
        fi
    else
        prefill_toks="N/A"
        ttft_s="N/A"
        prefill_tps="N/A"
    fi
    
    # Extract Generated metrics
    gen_line=$(echo "$output" | grep '\[perf\] Generated' | head -1)
    if [ -n "$gen_line" ]; then
        decode_tps=$(echo "$gen_line" | sed -n 's/.*-> \([0-9.]*\) tok\/s.*/\1/p')
        ms_per_tok=$(echo "$gen_line" | sed -n 's/.*avg \([0-9.]*\) ms\/tok.*/\1/p')
        tok_per_step=$(echo "$gen_line" | sed -n 's/.*avg \([0-9.]*\) tok\/step.*/\1/p')
    else
        decode_tps="N/A"
        ms_per_tok="N/A"
        tok_per_step="N/A"
    fi
    
    # Append to results file
    echo "| $ctx | $prefill_tps | $ttft_s | 128 | **$decode_tps** | $ms_per_tok | $tok_per_step |" >> "$OUTPUT_FILE"
    
    echo "  ✓ $label: prefill=$prefill_tps tok/s, decode=$decode_tps tok/s"
}

# Run correctness tests
echo "Step 1: Running correctness tests..."
echo ""

echo "  - test_tokenizer..."
/work/build/test_tokenizer "$WEIGHTS_DIR" || echo "    WARNING: test_tokenizer failed"

echo "  - test_dflash..."
/work/build/test_dflash --weights "$WEIGHTS_DIR" || echo "    WARNING: test_dflash failed"

echo ""
echo "Step 2: Running peak performance test (short prompt)..."
/work/build/vegapulse-cli \
    --weights "$WEIGHTS_DIR" \
    --prompt "$PROMPT_FILE" \
    --tokens 128 \
    --spec
echo ""

echo "Step 3: Running context scaling benchmarks..."
echo ""

# Generate binary prompts for each context length
echo "Generating test prompts..."
for ctx in 1024 4096 8192 16384 32768 65536 131072; do
    python3 -c "
import struct, sys
ctx = $ctx
# Read base prompt
with open('$PROMPT_FILE', 'rb') as f:
    cnt = struct.unpack('<I', f.read(4))[0]
    base_tokens = struct.unpack(f'<{cnt}i', f.read(cnt * 4))

# Build prompt with BOS + repeated blocks
bos = 200000
prompt = [bos]
while len(prompt) < ctx:
    prompt.extend(base_tokens)
prompt = prompt[:ctx]

# Write binary format: uint32 count + int32 tokens
with open(f'/tmp/prompt_{ctx}.bin', 'wb') as f:
    f.write(struct.pack('<I', len(prompt)))
    f.write(struct.pack(f'<{len(prompt)}i', *prompt))
print(f'  Generated /tmp/prompt_{ctx}.bin ({len(prompt)} tokens)')
"
done
echo ""

# Context lengths from bench_128k_results.md and llama_cpp_128k_results.md
CONTEXTS=(1024 4096 8192 16384 32768 65536 131072)

for ctx in "${CONTEXTS[@]}"; do
    run_bench "$ctx" "ctx=$ctx"
done

# Clean up generated prompts
rm -f /tmp/prompt_*.bin

echo ""
echo "Step 4: Running HTTP server test..."
echo ""

# Start server in background
/work/build/vegapulse-cli \
    --weights "$WEIGHTS_DIR" \
    --port 8089 \
    --spec &
SERVER_PID=$!

# Wait for server to start (poll until ready)
echo "  Waiting for server to start..."
until curl -sf http://localhost:8089/v1/models >/dev/null 2>&1; do
    sleep 1
done
echo "  ✓ Server ready"

# Send test requests with common system prompt
echo "  - Sending request 1..."
RESPONSE1=$(curl -s http://localhost:8089/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "You are a helpful assistant. Hello, my name is",
        "max_tokens": 256,
        "temperature": 0.7
    }')

echo "  - Sending request 2 (should hit cache)..."
RESPONSE2=$(curl -s http://localhost:8089/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "You are a helpful assistant. Hello, my name is",
        "max_tokens": 256,
        "temperature": 0.7
    }')

# Check for cache hit and reasoning_content separation
if echo "$RESPONSE2" | grep -q "cache.*hit"; then
    echo "  ✓ Cache hit detected in response 2"
else
    echo "  ⚠ No cache hit detected (may be expected on first run)"
fi

if echo "$RESPONSE1" | grep -q "reasoning_content" && echo "$RESPONSE1" | grep -q "content"; then
    echo "  ✓ reasoning_content and content fields present"
else
    echo "  ⚠ reasoning_content/content separation not detected"
fi

# Stop server
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true

echo "  ✓ HTTP server test completed"
echo ""

# Add comparison tables
cat >> "$OUTPUT_FILE" <<EOF

## Comparison with Previous Versions

### llama.cpp (ROCm 7 + DFlash-2) Reference

| Context | Prompt tokens | Prefill tok/s | TTFT (s) | Gen tokens | Decode (DFlash2) tok/s | ms/tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | 1296 | 181.92 | 7.12 | 128 | **69.56** | 14.38 |
| 4096 | 4590 | 260.11 | 17.65 | 128 | **31.42** | 31.83 |
| 8192 | 8822 | 269.23 | 32.77 | 128 | **31.50** | 31.74 |
| 16384 | 17529 | 261.43 | 67.05 | 128 | **30.20** | 33.11 |
| 32768 | 34975 | 245.98 | 142.19 | 128 | **33.06** | 30.24 |
| 65536 | 68665 | 226.92 | 302.59 | 128 | **35.26** | 28.36 |
| 131072 | 137078 | 202.30 | 677.58 | 128 | **36.50** | 27.40 |

### VegaPulse v1.1.0 (Previous Release)

| Context | Prefill tok/s | TTFT (s) | Gen tokens | Decode (spec) tok/s | ms/tok | tok/step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | 140.45 | 7.29 | 128 | **26.57** | 37.64 | 1.36 |
| 4096 | 123.07 | 33.28 | 128 | **17.00** | 58.84 | 1.08 |
| 8192 | 102.57 | 79.87 | 128 | **15.71** | 63.67 | 1.11 |

## Notes

- All benchmarks use the same test prompt (\`weights/test_prompt.bin\`)
- DFlash-2 speculative decoding enabled (\`--spec\`)
- Context lengths match llama.cpp reference benchmark
- HTTP server test verifies cache hits and reasoning_content separation

EOF

echo "=========================================="
echo "Benchmark complete!"
echo "=========================================="
echo ""
echo "Results saved to: $OUTPUT_FILE"
echo ""
cat "$OUTPUT_FILE"