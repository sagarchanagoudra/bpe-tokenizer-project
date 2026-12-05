import pytest
from bpe_tokenizer import BPETokenizer

def test_round_trip_ascii():
    text = "hello hello world!"
    tokenizer = BPETokenizer.train(text, vocab_size=280, min_frequency=2)
    assert tokenizer.decode(tokenizer.encode(text)) == text

def test_round_trip_unicode():
    text = "ECE 🚀 नमस्ते café"
    tokenizer = BPETokenizer.train(text, vocab_size=300, min_frequency=2)
    assert tokenizer.decode(tokenizer.encode(text)) == text

def test_empty_text():
    tokenizer = BPETokenizer.train("abc", vocab_size=256)
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""

def test_vocab_size_validation():
    with pytest.raises(ValueError):
        BPETokenizer.train("abc", vocab_size=100)

def test_save_load(tmp_path):
    text = "banana bandana banana"
    tokenizer = BPETokenizer.train(text, vocab_size=280, min_frequency=2)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text)) == text
