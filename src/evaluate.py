"""Evaluation and error analysis for the EN->ZH translation model.

* Decodes the test set with greedy and beam search, reports corpus BLEU
  (character-level tokenization for Chinese).
* Ranks translations by sentence-level chrF, extracts diagnostic features
  (repetition, untranslated source words, length ratios) and writes a
  categorized error-analysis report with the worst 25 examples.

Usage:
    python src/evaluate.py [--checkpoint models/best.pt]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
import torch
from tokenizers import Tokenizer

from model import Transformer
from train import BOS_ID, EOS_ID, collate, decode_ids_to_zh

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = PROJECT_ROOT / "figures"

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "PingFang SC", "Hiragino Sans GB", "STHeiti",
]
plt.rcParams["axes.unicode_minus"] = False

LATIN_RE = re.compile(r"[A-Za-z]{2,}")


def load_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    state = ckpt["model_state"]
    # See app.py: the positional-encoding length must match the checkpoint.
    max_len = ckpt.get("max_len") or state["pos_enc.pe"].shape[1]
    model = Transformer(
        ckpt["src_vocab"], ckpt["tgt_vocab"], cfg["d_model"], cfg["n_layers"],
        cfg["n_heads"], cfg["d_ff"], cfg["dropout"], max_len=max_len,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg, ckpt["epoch"]


def translate_split(
    model: Transformer,
    data: list[dict],
    device: torch.device,
    cfg: dict,
    id2char: dict[int, str],
    beam: bool,
) -> list[str]:
    hyps = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(data), cfg["batch_size"]):
            batch = data[i : i + cfg["batch_size"]]
            src, _, src_mask, _ = collate(batch)
            src, src_mask = src.to(device), src_mask.to(device)
            for j in range(src.size(0)):
                if beam:
                    ids = model.beam_search(
                        src[j : j + 1], src_mask[j : j + 1],
                        cfg["max_decode_len"], BOS_ID, EOS_ID, 0,
                        beam_size=cfg["beam_size"],
                    )[0].tolist()
                else:
                    ids = model.greedy_decode(
                        src[j : j + 1], src_mask[j : j + 1],
                        cfg["max_decode_len"], BOS_ID, EOS_ID,
                    )[0].tolist()
                hyps.append(decode_ids_to_zh(ids, id2char))
    return hyps


def features(src: str, ref: str, hyp: str) -> dict:
    """Diagnostic features used to categorize translation errors."""
    src_words = len(src.split())
    ref_chars = len(ref.replace(" ", ""))
    hyp_chars = len(hyp.replace(" ", ""))
    # Repeated bigrams within the hypothesis (repetition / loop detection).
    bigrams = [hyp[i : i + 2] for i in range(max(hyp_chars - 1, 0))]
    rep = max(Counter(bigrams).values(), default=0)
    return {
        "src_len": src_words,
        "ref_len": ref_chars,
        "hyp_len": hyp_chars,
        "len_ratio": hyp_chars / max(ref_chars, 1),
        "repetition": rep,
        "untranslated": bool(LATIN_RE.search(hyp)),
    }


def categorize(f: dict, src_len_quantile: float) -> str:
    """Heuristic error category (refined manually in the report)."""
    if f["untranslated"]:
        return "untranslated words"
    if f["repetition"] >= 3:
        return "repetition"
    if f["len_ratio"] < 0.5:
        return "missing information"
    if f["src_len"] >= src_len_quantile:
        return "long sentence"
    return "semantic / word order"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(MODEL_DIR / "best.pt"))
    parser.add_argument("--max-examples", type=int, default=25)
    parser.add_argument("--beam-sample", type=int, default=300,
                        help="number of test sentences decoded with beam "
                             "search (greedy runs on the full test set)")
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"[device] {device}")

    model, cfg, epoch = load_checkpoint(Path(args.checkpoint), device)
    print(f"[model] {args.checkpoint} (trained {epoch} epochs)")

    data = torch.load(PROC_DIR / "encoded_data.pt", weights_only=False)
    zh_vocab = json.loads((PROC_DIR / "zh_vocab.json").read_text(encoding="utf-8"))
    id2char = {i: ch for ch, i in zh_vocab.items()}
    test_data = [
        {"src": s, "tgt": t, "src_text": st, "tgt_text": tt}
        for s, t, st, tt in zip(
            data["test"]["src"], data["test"]["tgt"],
            data["test"]["src_text"], data["test"]["tgt_text"],
        )
    ]
    refs = [b["tgt_text"] for b in test_data]
    print(f"[data] test set: {len(test_data):,} sentences")

    # ---- greedy vs beam ----
    # Greedy on the full test set; beam search (slower) on a sample, with
    # greedy re-scored on the same sample so the comparison is fair.
    t0 = time.time()
    greedy = translate_split(model, test_data, device, cfg, id2char, beam=False)
    greedy_bleu = sacrebleu.corpus_bleu(greedy, [refs], tokenize="zh").score
    print(f"[greedy] BLEU={greedy_bleu:.2f} on {len(test_data):,} sentences "
          f"({time.time() - t0:.0f}s)")

    n_sample = min(args.beam_sample, len(test_data))
    sample_data, sample_refs = test_data[:n_sample], refs[:n_sample]
    greedy_sample = sacrebleu.corpus_bleu(
        greedy[:n_sample], [sample_refs], tokenize="zh"
    ).score
    print(f"[greedy] BLEU={greedy_sample:.2f} on the {n_sample}-sentence sample")

    t0 = time.time()
    beam = translate_split(model, sample_data, device, cfg, id2char, beam=True)
    beam_bleu = sacrebleu.corpus_bleu(beam, [sample_refs], tokenize="zh").score
    print(f"[beam]   BLEU={beam_bleu:.2f} on the {n_sample}-sentence sample "
          f"({time.time() - t0:.0f}s)")

    # ---- sentence-level scores + features ----
    src_len_q90 = float(
        np.quantile([len(b["src_text"].split()) for b in test_data], 0.9)
    )

    scored = []
    for b, hyp in zip(sample_data, beam):
        f = features(b["src_text"], b["tgt_text"], hyp)
        chrf = sacrebleu.sentence_chrf(hyp, [b["tgt_text"]]).score
        scored.append(
            {
                "src": b["src_text"],
                "ref": b["tgt_text"],
                "hyp": hyp,
                "chrf": chrf,
                "category": categorize(f, src_len_q90),
                **f,
            }
        )
    scored.sort(key=lambda r: r["chrf"])

    # ---- save predictions ----
    pred_path = OUT_DIR / "test_predictions.tsv"
    with open(pred_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["src", "ref", "hyp", "chrf", "category", "src_len",
                        "ref_len", "hyp_len", "len_ratio", "repetition",
                        "untranslated"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(scored)
    print(f"[save] {pred_path}")

    # ---- error analysis report ----
    n = args.max_examples
    worst = scored[:n]
    cat_counts = Counter(r["category"] for r in scored)
    total = len(scored)

    report = OUT_DIR / "error_analysis.md"
    with open(report, "w", encoding="utf-8") as f:
        f.write("# Error Analysis: EN -> ZH Translation\n\n")
        f.write(
            f"Model: `{args.checkpoint}` | analysis sample: {total:,} "
            f"sentences (beam) | full-test greedy BLEU={greedy_bleu:.2f} | "
            f"sample beam BLEU={beam_bleu:.2f}\n\n"
        )
        f.write("## Error category distribution (all test sentences)\n\n")
        f.write("| Category | Count | Share |\n|---|---|---|\n")
        for cat, count in cat_counts.most_common():
            f.write(f"| {cat} | {count:,} | {count / total:.1%} |\n")
        f.write("\n## Worst translations (by sentence-level chrF)\n\n")
        f.write(
            "| # | chrF | Category | Source (EN) | Reference (ZH) | "
            "Prediction (ZH) |\n|---|---|---|---|---|---|\n"
        )
        for i, r in enumerate(worst, 1):
            f.write(
                f"| {i} | {r['chrf']:.1f} | {r['category']} | "
                f"{r['src'][:60]} | {r['ref'][:40]} | {r['hyp'][:40]} |\n"
            )
        f.write(
            "\n## Failure modes\n\n"
            "Detailed discussion of each category, possible causes, and "
            "improvements is provided in the project README.\n"
        )
    print(f"[save] {report}")

    # ---- figures ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    srclens = [r["src_len"] for r in scored]
    chrfs = [r["chrf"] for r in scored]
    axes[0].scatter(srclens, chrfs, s=4, alpha=0.35, color="#54A24B")
    axes[0].set_xlabel("source length (EN words)")
    axes[0].set_ylabel("sentence chrF")
    axes[0].set_title("chrF vs source length")
    cats = list(cat_counts.keys())
    axes[1].bar(
        cats, [cat_counts[c] for c in cats], color="#F58518"
    )
    axes[1].set_title("Error categories (all test sentences)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_error_analysis.png", dpi=150)
    plt.close(fig)
    print(f"[save] {FIG_DIR / '05_error_analysis.png'}")

    print(
        f"\n[done] greedy={greedy_bleu:.2f} beam={beam_bleu:.2f} | "
        f"worst {n} examples in {report}"
    )


if __name__ == "__main__":
    main()
