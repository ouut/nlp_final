"""Data exploration for the EN->ZH Tatoeba dataset.

Computes corpus statistics (sizes, vocabulary, sentence lengths) and saves
figures used in the project report.

Usage:
    python src/explore_data.py
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")  # headless: only save figures to disk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRS_TSV = PROJECT_ROOT / "data" / "raw" / "en_zh.tsv"
FIG_DIR = PROJECT_ROOT / "figures"

# macOS CJK-capable fonts so Chinese labels render correctly.
plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "PingFang SC", "Hiragino Sans GB", "STHeiti",
]
plt.rcParams["axes.unicode_minus"] = False

SPACE_RE = re.compile(r"\s+")


def zh_len(text: str) -> int:
    """Number of Chinese characters (spaces ignored)."""
    return len(SPACE_RE.sub("", text))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(PAIRS_TSV, sep="\t", dtype=str)
    pairs["en_words"] = pairs["en"].str.split().str.len()
    pairs["zh_chars"] = pairs["zh"].map(zh_len)

    print(f"=== Corpus statistics ===")
    print(f"sentence pairs:        {len(pairs):,}")
    print(f"unique EN sentences:   {pairs['en'].nunique():,}")
    print(f"unique ZH sentences:   {pairs['zh'].nunique():,}")

    en_tokens = pairs["en"].str.split().explode()
    en_vocab = en_tokens.nunique()
    print(f"EN vocabulary (words): {en_vocab:,}")

    zh_chars = pairs["zh"].map(lambda s: SPACE_RE.sub("", s)).sum()
    zh_counter = Counter(zh_chars)
    print(f"ZH vocabulary (chars): {len(zh_counter):,}")

    print(f"\n=== Sentence lengths ===")
    for col, label in (("en_words", "EN words"), ("zh_chars", "ZH chars")):
        s = pairs[col]
        print(
            f"{label:10s} mean={s.mean():.1f} median={s.median():.0f} "
            f"min={s.min()} max={s.max()}"
        )

    ratio = pairs["zh_chars"] / pairs["en_words"]
    print(f"ZH chars / EN words ratio: mean={ratio.mean():.2f}")

    print(f"\n=== Sample pairs ===")
    for _, row in pairs.sample(5, random_state=42).iterrows():
        print(f"  EN: {row['en']}")
        print(f"  ZH: {row['zh']}")
        print()

    # ---- Figure 1: sentence length distributions ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(pairs["en_words"], bins=40, color="#4C78A8", edgecolor="white")
    axes[0].set_title("English sentence length (words)")
    axes[0].set_xlabel("words")
    axes[0].set_ylabel("count")
    axes[1].hist(pairs["zh_chars"], bins=40, color="#F58518", edgecolor="white")
    axes[1].set_title("Chinese sentence length (characters)")
    axes[1].set_xlabel("characters")
    axes[1].set_ylabel("count")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_length_distributions.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: top-20 most frequent Chinese characters ----
    top_chars = zh_counter.most_common(20)
    chars, counts = zip(*top_chars)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(chars, counts, color="#72B7B2")
    ax.set_title("Top-20 most frequent Chinese characters")
    ax.set_xlabel("character")
    ax.set_ylabel("frequency")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_top_chars.png", dpi=150)
    plt.close(fig)

    # ---- Figure 3: EN length vs ZH length ----
    fig, ax = plt.subplots(figsize=(6, 5))
    sample = pairs.sample(min(len(pairs), 8000), random_state=42)
    ax.scatter(
        sample["en_words"], sample["zh_chars"], s=3, alpha=0.35, color="#54A24B"
    )
    ax.set_title("EN word count vs ZH character count")
    ax.set_xlabel("EN words")
    ax.set_ylabel("ZH chars")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_length_scatter.png", dpi=150)
    plt.close(fig)

    print(f"\n[save] figures written to {FIG_DIR}/")


if __name__ == "__main__":
    main()
