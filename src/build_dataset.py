"""Build the EN->ZH parallel dataset from Tatoeba official exports.

The Tatoeba Project publishes full dumps of all sentences and their
translation links. This script extracts English--Mandarin sentence pairs
from the raw dumps and writes a clean TSV file (en<TAB>zh) used by every
downstream stage.

Usage:
    python src/build_dataset.py
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SENTENCES_TARBALL = RAW_DIR / "sentences.tar.bz2"
LINKS_TARBALL = RAW_DIR / "links.tar.bz2"
SENTENCES_CSV = RAW_DIR / "sentences.csv"
LINKS_CSV = RAW_DIR / "links.csv"
OUT_TSV = RAW_DIR / "en_zh.tsv"

TATOEBA_DOWNLOADS = "https://downloads.tatoeba.org/exports"

EN_LANGS = {"eng", "en"}
# Mandarin is the main Chinese variety on Tatoeba; legacy codes included for
# coverage. Non-Mandarin varieties (yue, wuu, lzh) are deliberately excluded
# to keep the target language consistent.
ZH_LANGS = {"cmn", "zh", "zho"}


def download_if_missing() -> None:
    """Download the Tatoeba dumps if the local tarballs were deleted."""
    for tarball in (SENTENCES_TARBALL, LINKS_TARBALL):
        if tarball.exists():
            print(f"[skip] {tarball.name} already present")
            continue
        url = f"{TATOEBA_DOWNLOADS}/{tarball.name}"
        print(f"[download] {url} ...")
        with urllib.request.urlopen(url, timeout=120) as resp:
            with open(tarball, "wb") as f:
                shutil.copyfileobj(resp, f)
        print(f"[download] saved {tarball.name} "
              f"({tarball.stat().st_size / 1e6:.0f} MB)")


def extract_tarballs() -> None:
    """Extract the two Tatoeba dumps into data/raw."""
    for tarball, member in (
        (SENTENCES_TARBALL, "sentences.csv"),
        (LINKS_TARBALL, "links.csv"),
    ):
        if RAW_DIR.joinpath(member).exists():
            print(f"[skip] {member} already extracted")
            continue
        print(f"[extract] {tarball.name} -> {member}")
        with tarfile.open(tarball, "r:bz2") as tf:
            tf.extract(member, RAW_DIR)


def build_pairs() -> pd.DataFrame:
    """Join sentences and links, keep EN->ZH pairs, deduplicate."""
    print("[load] sentences.csv ...")
    sentences = pd.read_csv(
        SENTENCES_CSV,
        sep="\t",
        header=None,
        names=["id", "lang", "text"],
        dtype={"id": "int64", "lang": "category"},
    )
    print(f"  total sentences: {len(sentences):,}")

    print("[load] links.csv ...")
    links = pd.read_csv(
        LINKS_CSV,
        sep="\t",
        header=None,
        names=["id1", "id2"],
        dtype="int64",
    )
    print(f"  total links: {len(links):,}")

    # Attach language/text of both link ends.
    joined = links.merge(
        sentences, left_on="id1", right_on="id", suffixes=("", "_s1")
    ).merge(
        sentences, left_on="id2", right_on="id", suffixes=("_s1", "_s2")
    )
    joined = joined[["lang_s1", "text_s1", "lang_s2", "text_s2"]]

    en_first = joined[
        joined["lang_s1"].isin(EN_LANGS) & joined["lang_s2"].isin(ZH_LANGS)
    ][["text_s1", "text_s2"]].rename(
        columns={"text_s1": "en", "text_s2": "zh"}
    )
    zh_first = joined[
        joined["lang_s2"].isin(EN_LANGS) & joined["lang_s1"].isin(ZH_LANGS)
    ][["text_s2", "text_s1"]].rename(
        columns={"text_s2": "en", "text_s1": "zh"}
    )
    pairs = pd.concat([en_first, zh_first], ignore_index=True)

    pairs["en"] = pairs["en"].str.strip()
    pairs["zh"] = pairs["zh"].str.strip()
    pairs = pairs[
        pairs["en"].str.len().gt(0) & pairs["zh"].str.len().gt(0)
    ]
    pairs = pairs.drop_duplicates(subset=["en", "zh"]).reset_index(drop=True)
    print(f"[pairs] {len(pairs):,} unique EN<->ZH sentence pairs")
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true",
        help="rebuild en_zh.tsv even if it already exists",
    )
    args = parser.parse_args()

    if OUT_TSV.exists() and not args.force:
        print(f"[skip] {OUT_TSV} already exists (use --force to rebuild)")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_if_missing()
    extract_tarballs()
    pairs = build_pairs()
    pairs.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"[save] {OUT_TSV}")


if __name__ == "__main__":
    main()
