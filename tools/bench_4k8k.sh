#!/bin/bash
# VegaPulse — целевой бенчмарк Prefill/Decode 4K / 8K на 2× MI50 (gfx906).
#
# ВАЖНО: освободите GPU перед запуском (остановите Qwen4-сервер ruby-llm):
#   ~/ai/stop-ruby.sh
#
# Запуск:
#   podman run --rm -it --device=/dev/kfd --device=/dev/dri \
#     --security-opt seccomp=unconfined --group-add video \
#     -v ~/projects/glimmer-gfx906:/work:Z -w /work \
#     ghcr.io/g0ldd1/ruby-gfx906:2.2.2 bash /work/tools/bench_4k8k.sh
#
# Печатает строки [perf] Prefill / [perf] Generated для ctx=4096 и ctx=8192.
# Фикс acc[2][2] (Action 1) + Шаг 3 влияют на prefill-путь count>=32 (MMQ 32x32),
# который и используется на 4K/8K — бенчмарк подтверждает скорость end-to-end.

set -e

WEIGHTS_DIR="/work/weights"
BASE_PROMPT="$WEIGHTS_DIR/test_prompt.bin"
CLI="/work/build/vegapulse-cli"

if [ ! -f "$CLI" ]; then
    echo "ERROR: $CLI not found. Build first (see README)." >&2
    exit 1
fi
if [ ! -f "$BASE_PROMPT" ]; then
    echo "ERROR: base prompt not found: $BASE_PROMPT" >&2
    exit 1
fi

for ctx in 4096 8192; do
    prompt_file="/tmp/prompt_${ctx}.bin"
    # Сгенерировать бинарный промпт: uint32 count + int32 ids (BOS=200000 + повтор base)
    python3 - "$ctx" "$BASE_PROMPT" "$prompt_file" <<'PYEOF'
import struct, sys
ctx = int(sys.argv[1]); base_path = sys.argv[2]; out_path = sys.argv[3]
with open(base_path, "rb") as f:
    cnt = struct.unpack("<I", f.read(4))[0]
    base = struct.unpack("<%di" % cnt, f.read(cnt * 4))
p = [200000]
while len(p) < ctx:
    p.extend(base)
p = p[:ctx]
with open(out_path, "wb") as f:
    f.write(struct.pack("<I", len(p)))
    f.write(struct.pack("<%di" % len(p), *p))
print("  generated %s (%d tokens)" % (out_path, len(p)))
PYEOF

    echo ""
    echo "=============================================="
    echo " VegaPulse 4K/8K Benchmark: ctx=$ctx (--spec DFlash)"
    echo "=============================================="
    "$CLI" --weights "$WEIGHTS_DIR" --prompt "$prompt_file" --ctx 131072 --tokens 128 --spec
done

rm -f /tmp/prompt_4096.bin /tmp/prompt_8192.bin
echo ""
echo "Done. Compare [perf] Prefill tok/s against baseline v0.85 (target: restore ~246 tok/s @8K)."