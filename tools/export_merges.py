#!/usr/bin/env python3
"""Экспорт BPE-merges + спецтокенов из GGUF в weights/merges.bin.

Формат:
  header: magic "GLMR" (4s), u32 num_merges, u32 bos, u32 eos, u32 eot, u32 pad
  merges: num_merges x (u16 len, bytes "A B")
"""
import os, struct, argparse
import gguf


def read_str_field(field):
    """Поле массива строк GGUF -> список bytes."""
    if field is None:
        return []
    out = []
    for idx in field.data:
        out.append(bytes(field.parts[idx]))
    return out


def read_u32_field(field, default):
    if field is None:
        return default
    try:
        return int(field.parts[-1][0])
    except Exception:
        return default


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-gguf",
                        default="/home/ivan/ai/Strata-data/models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    parser.add_argument("--out-path", default=os.path.expanduser("~/glimmer-gfx906/weights/merges.bin"))
    args = parser.parse_args()

    reader = gguf.GGUFReader(args.main_gguf, mode="r")
    merges = read_str_field(reader.fields.get("tokenizer.ggml.merges"))
    bos = read_u32_field(reader.fields.get("tokenizer.ggml.bos_token_id"), 200000)
    eos = read_u32_field(reader.fields.get("tokenizer.ggml.eos_token_id"), 200001)
    eot = read_u32_field(reader.fields.get("tokenizer.ggml.eot_token_id"), 200002)
    pad = read_u32_field(reader.fields.get("tokenizer.ggml.padding_token_id"), 200007)

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, "wb") as f:
        f.write(struct.pack("<4sIIIII", b"GLMR", len(merges), bos, eos, eot, pad))
        for m in merges:
            f.write(struct.pack("<H", len(m)))
            f.write(m)

    print(f"[merges] Exported {len(merges)} merges (bos={bos}, eos={eos}, eot={eot}, pad={pad}) "
          f"-> {args.out_path} ({os.path.getsize(args.out_path)/(1024*1024):.2f} MB)")
    if merges:
        print(f"[merges] first: {merges[0][:60]!r}  last: {merges[-1][:60]!r}")


if __name__ == "__main__":
    main()
