"""Preprocessing pipeline for the EN->ZH NMT task.

Pipeline (each decision justified in the README):
  1. Text cleaning: strip, collapse whitespace, drop empty / overlong pairs.
  2. Script normalization: traditional Chinese converted to simplified (OpenCC).
  3. Filtering: source <= max_src_len words, target <= max_tgt_len chars,
     length-ratio sanity check, deduplication.
  4. Tokenization: EN -> BPE subwords (tokenizers library, vocab 12k);
     ZH -> character level (Chinese characters are morphemes; character-level
     vocabulary is small and has no OOV problem at test time).
  5. Encoding: <bos>/<eos> on the target side, ids written to disk together
     with the vocabularies and the raw reference texts (needed for BLEU).
  6. Split: train / validation / test.

Usage:
    python src/preprocess.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

PAIRS_TSV = RAW_DIR / "en_zh.tsv"

EN_VOCAB_SIZE = 12000
MAX_SRC_LEN = 48     # EN words
MAX_TGT_LEN = 64     # ZH characters
MIN_LEN = 2
MAX_RATIO = 3.0      # zh chars / en words upper bound
VAL_SIZE = 0.015
TEST_SIZE = 0.015
SEED = 42

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = range(4)

SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return SPACE_RE.sub(" ", text).strip()


def zh_len(text: str) -> int:
    return len(SPACE_RE.sub("", text))


def try_opencc():
    """Import OpenCC if available (optional dependency)."""
    try:
        from opencc import OpenCC

        return OpenCC("t2s")
    except ImportError:
        print("[warn] opencc not installed; keeping traditional characters")
        return None


def clean_pairs(pairs: pd.DataFrame, cc) -> pd.DataFrame:
    pairs = pairs.copy()
    # Lowercasing the English side shrinks the vocabulary and lets the BPE
    # budget concentrate on real subword patterns instead of case variants.
    pairs["en"] = pairs["en"].map(normalize_text).str.lower()
    pairs["zh"] = pairs["zh"].map(normalize_text)
    if cc is not None:
        pairs["zh"] = pairs["zh"].map(cc.convert)

    pairs = pairs[
        pairs["en"].str.len().gt(0) & pairs["zh"].str.len().gt(0)
    ]
    pairs["en_words"] = pairs["en"].str.split().str.len()
    pairs["zh_chars"] = pairs["zh"].map(zh_len)

    n_before = len(pairs)
    pairs = pairs[
        (pairs["en_words"] >= MIN_LEN)
        & (pairs["en_words"] <= MAX_SRC_LEN)
        & (pairs["zh_chars"] >= MIN_LEN)
        & (pairs["zh_chars"] <= MAX_TGT_LEN)
        & (pairs["zh_chars"] / pairs["en_words"] <= MAX_RATIO)
    ]
    pairs = pairs.drop_duplicates(subset=["en", "zh"])
    print(
        f"[clean] kept {len(pairs):,} / {n_before:,} pairs "
        f"({len(pairs) / n_before:.1%})"
    )
    return pairs.reset_index(drop=True)


def train_en_tokenizer(train_en: list[str], path: Path) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=EN_VOCAB_SIZE,
        special_tokens=SPECIALS,
        lowercase=True,
    )
    tokenizer.train_from_iterator(train_en, trainer)
    tokenizer.save(str(path))
    print(
        f"[tokenizer] EN BPE vocab={tokenizer.get_vocab_size():,} "
        f"-> {path.name}"
    )
    return tokenizer


def build_zh_vocab(train_zh: list[str]) -> dict[str, int]:
    chars = sorted({ch for s in train_zh for ch in SPACE_RE.sub("", s)})
    vocab = {tok: i for i, tok in enumerate(SPECIALS)}
    for ch in chars:
        vocab[ch] = len(vocab)
    print(f"[tokenizer] ZH char-level vocab={len(vocab):,}")
    return vocab


def encode(text: str, tokenizer_or_vocab, side: str, with_specials: bool):
    if side == "en":
        enc = tokenizer_or_vocab.encode(text, add_special_tokens=False)
        ids = enc.ids
    else:
        chars = SPACE_RE.sub("", text)
        vocab = tokenizer_or_vocab
        ids = [vocab.get(ch, UNK_ID) for ch in chars]
    if with_specials:
        ids = [BOS_ID] + ids + [EOS_ID]
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)

    print(f"[load] {PAIRS_TSV}")
    pairs = pd.read_csv(PAIRS_TSV, sep="\t", dtype=str)
    cc = try_opencc()
    pairs = clean_pairs(pairs, cc)

    # ---- split ----
    n = len(pairs)
    test_n = int(n * TEST_SIZE)
    val_n = int(n * VAL_SIZE)
    train = pairs.iloc[: n - val_n - test_n].reset_index(drop=True)
    val = pairs.iloc[n - val_n - test_n : n - test_n].reset_index(drop=True)
    test = pairs.iloc[n - test_n :].reset_index(drop=True)
    print(
        f"[split] train={len(train):,} val={len(val):,} test={len(test):,}"
    )

    # ---- vocabularies ----
    en_tok_path = PROC_DIR / "en_tokenizer.json"
    en_tokenizer = train_en_tokenizer(train["en"].tolist(), en_tok_path)
    zh_vocab = build_zh_vocab(train["zh"].tolist())

    # ---- encode every split ----
    def encode_split(df: pd.DataFrame, with_specials: bool) -> dict:
        src = [encode(t, en_tokenizer, "en", False) for t in df["en"]]
        tgt = [encode(t, zh_vocab, "zh", True) for t in df["zh"]]
        return {
            "src": src,
            "tgt": tgt,
            "src_text": df["en"].tolist(),
            "tgt_text": df["zh"].tolist(),
        }

    print("[encode] ...")
    data = {
        "train": encode_split(train, with_specials=True),
        "val": encode_split(val, with_specials=True),
        "test": encode_split(test, with_specials=True),
    }

    out_path = PROC_DIR / "encoded_data.pt"
    torch.save(data, out_path)
    with open(PROC_DIR / "zh_vocab.json", "w", encoding="utf-8") as f:
        json.dump(zh_vocab, f, ensure_ascii=False)

    print(f"[save] {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print("[done] preprocessing complete")


if __name__ == "__main__":
    main()
