#!/usr/bin/env python3
import os, struct, argparse
import gguf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-gguf", default="/home/ivan/ai/Strata-data/models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    parser.add_argument("--out-path", default=os.path.expanduser("~/glimmer-gfx906/weights/vocab.bin"))
    args = parser.parse_args()

    reader = gguf.GGUFReader(args.main_gguf, mode="r")
    tokens_field = reader.fields.get("tokenizer.ggml.tokens")
    scores_field = reader.fields.get("tokenizer.ggml.scores")
    bos_field = reader.fields.get("tokenizer.ggml.bos_token_id")
    eos_field = reader.fields.get("tokenizer.ggml.eos_token_id")

    tokens = [bytes(tokens_field.parts[idx]) for idx in tokens_field.data]
    scores = [float(scores_field.parts[idx][0]) for idx in scores_field.data] if scores_field else [0.0] * len(tokens)
    bos_id = int(bos_field.parts[-1][0]) if bos_field else 1
    eos_id = int(eos_field.parts[-1][0]) if eos_field else 2

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, "wb") as f:
        f.write(struct.pack("<4sIII", b"GLVC", len(tokens), bos_id, eos_id))
        for tok, sc in zip(tokens, scores):
            f.write(struct.pack("<fH", sc, len(tok)))
            f.write(tok)

    print(f"[vocab] Exported {len(tokens)} tokens (bos={bos_id}, eos={eos_id}) -> {args.out_path} ({os.path.getsize(args.out_path)/(1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
