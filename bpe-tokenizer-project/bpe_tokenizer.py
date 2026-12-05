
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import json
import re


# Split text into words, numbers, punctuation and whitespace.
def pre_tokenize(text: str) -> list[str]:
    pattern = r"\s+|[A-Za-z]+|[0-9]+|[^A-Za-z0-9\s]+"
    return re.findall(pattern, text)


@dataclass
class BPETokenizer:
    merges: list[tuple[bytes, bytes]]

    max_token_length: int = 64

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 500,
        min_frequency: int = 2,
        max_token_length: int = 64
    ) -> "BPETokenizer":

        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")

        pieces = [
            [bytes([b]) for b in piece.encode("utf-8")]
            for piece in pre_tokenize(text)
        ]

        merges = []

        while 256 + len(merges) < vocab_size:

            counts = Counter()

            for sequence in pieces:
                counts.update(zip(sequence, sequence[1:]))

            if not counts:
                break

            pair, frequency = counts.most_common(1)[0]

            if frequency < min_frequency:
                break

            left, right = pair
            merged = left + right

            if len(merged) > max_token_length:
                counts[pair] = 0

                # Select the next eligible pair.
                eligible = [
                    (p, f) for p, f in counts.items()
                    if f >= min_frequency and len(p[0] + p[1]) <= max_token_length
                ]

                if not eligible:
                    break

                pair = max(eligible, key=lambda item: item[1])[0]
                left, right = pair
                merged = left + right

            new_pieces = []

            for sequence in pieces:
                output = []
                i = 0

                while i < len(sequence):
                    if (
                        i + 1 < len(sequence)
                        and sequence[i] == left
                        and sequence[i + 1] == right
                    ):
                        output.append(merged)
                        i += 2
                    else:
                        output.append(sequence[i])
                        i += 1

                new_pieces.append(output)

            pieces = new_pieces
            merges.append((left, right))

        return cls(merges, max_token_length)

    @property
    def vocab(self) -> list[bytes]:
        vocab = [bytes([i]) for i in range(256)]

        for left, right in self.merges:
            vocab.append(left + right)

        return vocab

    def encode_bytes(self, data: bytes) -> list[int]:
        tokens = [
            [bytes([b]) for b in piece]
            for piece in [data]
        ][0]

        for left, right in self.merges:
            merged = left + right
            output = []
            i = 0

            while i < len(tokens):
                if (
                    i + 1 < len(tokens)
                    and tokens[i] == left
                    and tokens[i + 1] == right
                ):
                    output.append(merged)
                    i += 2
                else:
                    output.append(tokens[i])
                    i += 1

            tokens = output

        lookup = {token: i for i, token in enumerate(self.vocab)}
        return [lookup[token] for token in tokens]

    def encode(self, text: str) -> list[int]:
        result = []

        for piece in pre_tokenize(text):
            result.extend(
                self.encode_bytes(piece.encode("utf-8"))
            )

        return result

    def decode(self, ids: Iterable[int]) -> str:
        vocab = self.vocab
        data = b"".join(vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {
            "format": "simple-byte-bpe-v2",
            "max_token_length": self.max_token_length,
            "merges": [
                [left.hex(), right.hex()]
                for left, right in self.merges
            ]
        }

        Path(path).write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        if payload.get("format") != "simple-byte-bpe-v2":
            raise ValueError("Unsupported tokenizer format. Train a new V2 tokenizer.")

        merges = [
            (bytes.fromhex(a), bytes.fromhex(b))
            for a, b in payload["merges"]
        ]

        return cls(
            merges,
            payload.get("max_token_length", 64)
        )
