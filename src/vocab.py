import os
import pickle
import re
from collections import Counter
import nltk

# Ensure punkt tokenizer is downloaded when available
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    try:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
    except Exception:
        pass


class Vocabulary:
    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold
        # Special tokens
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}

    def __len__(self):
        return len(self.itos)

    def tokenizer(self, text):
        text = str(text).lower()
        try:
            return nltk.tokenize.word_tokenize(text)
        except LookupError:
            return re.findall(r"\w+|[^\w\s]", text)

    def build_vocab(self, sentence_list):
        frequencies = Counter()
        idx = 4

        for sentence in sentence_list:
            for word in self.tokenizer(sentence):
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text):
        tokenized_text = self.tokenizer(text)
        return [
            self.stoi.get(token, self.stoi["<UNK>"])
            for token in tokenized_text
        ]


def build_and_save_vocab(captions_file="data/captions.txt", output_path="data/vocab.pkl"):
    import pandas as pd

    df = pd.read_csv(captions_file)
    freq_threshold = 5 if len(df) >= 100 else 1
    vocab = Vocabulary(freq_threshold=freq_threshold)
    vocab.build_vocab(df["caption"].tolist())

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(vocab, f)
    return vocab


if __name__ == "__main__":
    import sys

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)

    from src.vocab import build_and_save_vocab as _build_and_save_vocab

    captions_path = os.path.join(base_dir, "data", "captions.txt")
    vocab_path = os.path.join(base_dir, "data", "vocab.pkl")
    vocab = _build_and_save_vocab(captions_path, vocab_path)
    print(f"Saved vocabulary to {vocab_path} (size: {len(vocab)})")
