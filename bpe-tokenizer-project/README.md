# From-scratch Byte-Level BPE Tokenizer

A learning project that implements byte-pair encoding (BPE) in plain Python. It starts with
256 byte tokens, repeatedly merges the most frequent adjacent pair, provides a CLI, tests
round-trip correctness with `pytest`, and optionally compares token counts and vocabulary
overlap with OpenAI's GPT-2 tokenizer using `tiktoken`.

## 1. Setup (Windows PowerShell)

```powershell
cd path\to\bpe-tokenizer-project
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run commands using
`.\.venv\Scripts\python.exe -m pip ...` and
`.\.venv\Scripts\python.exe -m pytest`.

## 2. Prepare a 1 MB training corpus

Use any UTF-8 `.txt` file around 1 MB. Check its size:

```powershell
(Get-Item .\data\corpus.txt).Length
```

If you do not have one, create a text file by collecting your own notes, public-domain
text, or project documentation until it is roughly 1,000,000 bytes. The tokenizer reads
the entire file as UTF-8. Avoid treating 1 MB as 1 million characters: UTF-8 characters
can occupy multiple bytes.

## 3. Train

```powershell
python cli.py train .\data\corpus.txt --vocab-size 1000 --min-frequency 2 --out tokenizer.json
```

The initial vocabulary has 256 byte tokens. A requested vocabulary size of 1000 allows
up to 744 learned merges. Training stops early if no pair meets `min-frequency`.

## 4. Encode and decode

```powershell
python cli.py encode tokenizer.json .\data\corpus.txt
python cli.py decode tokenizer.json 104 101 108 108 111
```

The encode command prints token IDs. Decode accepts IDs separated by spaces.

## 5. Run tests

```powershell
pytest -q
```

## 6. Compare against GPT-2

```powershell
python cli.py compare-gpt2 tokenizer.json .\data\corpus.txt
```

This prints token counts for the same input and exact overlap between the two vocabularies,
comparing token byte strings rather than numeric IDs. GPT-2's vocabulary is obtained using
`tiktoken.get_encoding("gpt2")`.

## How BPE works

1. Convert the corpus to UTF-8 bytes; each byte is initially its own token.
2. Count adjacent token pairs.
3. Merge the most frequent pair everywhere it occurs.
4. Repeat until the target vocabulary size is reached or pair frequency falls below the threshold.
5. At inference time, apply the learned merges in the same order.

## Important limitations

This is an educational baseline, not a drop-in GPT-2 reproduction. GPT-2 uses a specific
pre-tokenization pattern, byte-to-Unicode mapping, and published merge ranks. This project
trains on one continuous byte stream and uses a simple repeated full-sequence scan, so
training can be slow on a 1 MB corpus at large vocabulary sizes. Start with
`--vocab-size 400` or `600`, then increase it. The GPT-2 comparison is a fair byte-token
set/count comparison, not a claim that the algorithms or token IDs are identical.

## Suggested experiment

Train with vocabulary sizes 400, 600, and 1000. Record:
- number of tokens produced for the same test text,
- compression ratio = UTF-8 byte length / token count,
- exact vocabulary overlap and Jaccard similarity against GPT-2.

A smaller token count means the tokenizer represents that particular text more compactly;
it does not automatically mean it is a better general-purpose tokenizer.
