from __future__ import annotations
import argparse
from pathlib import Path
from bpe_tokenizer import BPETokenizer

def main() -> None:
    parser = argparse.ArgumentParser(description="Train and use a from-scratch byte-level BPE tokenizer.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train from a UTF-8 text corpus.")
    train.add_argument("input", type=Path)
    train.add_argument("--vocab-size", type=int, default=500)
    train.add_argument("--min-frequency", type=int, default=2)
    train.add_argument("--out", type=Path, default=Path("tokenizer.json"))

    enc = sub.add_parser("encode", help="Encode text with a saved tokenizer.")
    enc.add_argument("tokenizer", type=Path)
    enc.add_argument("input", type=Path)

    dec = sub.add_parser("decode", help="Decode a whitespace-separated list of token IDs.")
    dec.add_argument("tokenizer", type=Path)
    dec.add_argument("ids", nargs="+")

    compare = sub.add_parser("compare-gpt2", help="Compare token counts and vocabulary overlap with GPT-2 via tiktoken.")
    compare.add_argument("tokenizer", type=Path)
    compare.add_argument("input", type=Path)

    args = parser.parse_args()
    if args.command == "train":
        text = args.input.read_text(encoding="utf-8")
        tokenizer = BPETokenizer.train(text, args.vocab_size, args.min_frequency)
        tokenizer.save(args.out)
        print(f"Saved {len(tokenizer.vocab)} tokens ({len(tokenizer.merges)} merges) to {args.out}")
    elif args.command == "encode":
        tokenizer = BPETokenizer.load(args.tokenizer)
        text = args.input.read_text(encoding="utf-8")
        ids = tokenizer.encode(text)
        print(" ".join(map(str, ids)))
        print(f"\nToken count: {len(ids)}")
    elif args.command == "decode":
        tokenizer = BPETokenizer.load(args.tokenizer)
        print(tokenizer.decode(int(x) for x in args.ids))
    elif args.command == "compare-gpt2":
        try:
            import tiktoken
        except ImportError as exc:
            raise SystemExit("Install optional comparison dependency: pip install tiktoken") from exc
        tokenizer = BPETokenizer.load(args.tokenizer)
        text = args.input.read_text(encoding="utf-8")
        ours = tokenizer.encode(text)
        gpt2 = tiktoken.get_encoding("gpt2")
        theirs = gpt2.encode(text, allowed_special=set())
        # Compare byte strings, not token IDs: IDs are specific to each vocabulary.
        our_vocab = set(tokenizer.vocab)
        gpt2_vocab = set(gpt2.decode_single_token_bytes(i) for i in range(gpt2.n_vocab))
        overlap = len(our_vocab & gpt2_vocab)
        union = len(our_vocab | gpt2_vocab)
        print(f"Our token count:       {len(ours)}")
        print(f"GPT-2 token count:     {len(theirs)}")
        print(f"Our vocabulary size:   {len(our_vocab)}")
        print(f"GPT-2 vocabulary size: {len(gpt2_vocab)}")
        print(f"Exact byte-token overlap: {overlap}")
        print(f"Jaccard similarity:    {overlap / union:.4f}")
        print("Note: this compares token byte strings; it does not imply matching token IDs or merge ranks.")

if __name__ == "__main__":
    main()
