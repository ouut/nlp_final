"""Training pipeline for the EN->ZH Transformer NMT model.

Implements a from-scratch training loop: Adam with the Noam warmup schedule,
label-smoothed cross-entropy, gradient clipping, teacher forcing, periodic
validation (loss + BLEU on a sample), checkpointing, and training curves.

Usage:
    python src/train.py                  # defaults
    python src/train.py --epochs 30 --batch-size 32
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import Transformer

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = PROJECT_ROOT / "figures"

BOS_ID, EOS_ID = 2, 3
VAL_BLEU_SAMPLE = 200
VAL_EVERY = 1
EARLY_STOP_PATIENCE = 10


@dataclass
class Config:
    """Hyperparameters for the small EN->ZH translation model."""

    d_model: int = 256
    n_layers: int = 3
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    label_smoothing: float = 0.1
    warmup_steps: int = 4000
    lr_peak: float = 1.0
    grad_clip: float = 1.0
    batch_size: int = 64
    epochs: int = 40
    max_decode_len: int = 64
    beam_size: int = 4
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def noam_lr(step: int, d_model: int, warmup: int, peak: float) -> float:
    """Noam (Vaswani et al., 2017) learning-rate schedule."""
    return peak * (d_model ** -0.5) * min(
        step ** -0.5, step * warmup ** -1.5
    )


def causal_mask(tgt_len: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones(tgt_len, tgt_len, device=device)).unsqueeze(0).unsqueeze(0)


def collate(batch: list[dict]) -> tuple[torch.Tensor, ...]:
    """Pad a batch of variable-length (src, tgt) pairs and build masks."""
    src_max = max(len(b["src"]) for b in batch)
    tgt_max = max(len(b["tgt"]) for b in batch)
    src = torch.zeros(len(batch), src_max, dtype=torch.long)
    tgt = torch.zeros(len(batch), tgt_max, dtype=torch.long)
    for i, b in enumerate(batch):
        src[i, : len(b["src"])] = torch.tensor(b["src"])
        tgt[i, : len(b["tgt"])] = torch.tensor(b["tgt"])
    src_mask = (src != 0).unsqueeze(1).unsqueeze(2)     # [b,1,1,slen]
    tgt_mask = causal_mask(tgt_max - 1, src.device)
    return src, tgt, src_mask, tgt_mask


def label_smoothed_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    eps: float,
    ignore_index: int = 0,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    nll = F.nll_loss(
        log_probs, targets, ignore_index=ignore_index, reduction="sum"
    )
    smooth = log_probs.sum(-1).masked_fill(targets == ignore_index, 0.0).sum()
    vocab = logits.size(-1)
    return (1 - eps) * nll - eps / vocab * smooth


def decode_ids_to_zh(ids: list[int], id2char: dict[int, str]) -> str:
    """Convert a token-id sequence to a Chinese string (chars joined).

    Skips <pad>/<bos>/<unk> specials and stops at <eos>.
    """
    chars = []
    for tok in ids:
        if tok == EOS_ID:
            break
        if tok in (0, 1, BOS_ID):  # <pad>, <unk>, <bos>
            continue
        chars.append(id2char.get(tok, ""))
    return "".join(chars)


def translate_batch(
    model: Transformer,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    device: torch.device,
) -> list[list[int]]:
    model.eval()
    with torch.no_grad():
        ys = model.greedy_decode(src, src_mask, max_len, BOS_ID, EOS_ID)
    return ys.tolist()


def validate(
    model: Transformer,
    val_data: list[dict],
    device: torch.device,
    cfg: Config,
    id2char: dict[int, str],
) -> tuple[float, float]:
    """Validation loss on the full val set + BLEU on a fixed sample."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_data), cfg.batch_size):
            batch = val_data[i : i + cfg.batch_size]
            src, tgt, src_mask, tgt_mask = collate(batch)
            src, tgt = src.to(device), tgt.to(device)
            src_mask, tgt_mask = src_mask.to(device), tgt_mask.to(device)
            logits = model(src, tgt[:, :-1], src_mask, tgt_mask)
            loss = label_smoothed_loss(
                logits.reshape(-1, logits.size(-1)),
                tgt[:, 1:].reshape(-1),
                cfg.label_smoothing,
            )
            total_loss += loss.item()
            total_tokens += (tgt[:, 1:] != 0).sum().item()

    sample = val_data[:VAL_BLEU_SAMPLE]
    hyps, refs = [], []
    for i in range(0, len(sample), cfg.batch_size):
        batch = sample[i : i + cfg.batch_size]
        src, _, src_mask, _ = collate(batch)
        src, src_mask = src.to(device), src_mask.to(device)
        for ids in translate_batch(model, src, src_mask, cfg.max_decode_len, device):
            hyps.append(decode_ids_to_zh(ids, id2char))
        refs.extend(b["tgt_text"] for b in batch)

    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="zh").score
    return total_loss / max(total_tokens, 1), bleu


def plot_curves(history: dict[str, list[float]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss (per token)")
    axes[0].set_title("Training and validation loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["val_bleu"], color="#72B7B2")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("BLEU (val sample)")
    axes[1].set_title("Validation BLEU")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--resume", action="store_true",
                        help="continue from models/last.pt")
    args = parser.parse_args()

    cfg = Config()
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size

    set_seed(cfg.seed)
    device = torch.device(
        "mps"
        if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    print(f"[device] {device}")

    # ---- resume state (model weights + history) ----
    resume_ckpt, history, start_epoch, best_bleu, global_step = None, None, 0, -1.0, 0
    log_csv = OUT_DIR / "training_log.csv"
    if args.resume:
        resume_ckpt = torch.load(
            MODEL_DIR / "last.pt", map_location=device, weights_only=False
        )
        start_epoch = resume_ckpt["epoch"]
        best_bleu = resume_ckpt["best_bleu"]
        print(f"[resume] last.pt (epoch {start_epoch}, best_bleu={best_bleu:.2f})")
        if log_csv.exists():
            import pandas as pd

            hist_df = pd.read_csv(log_csv)
            history = {
                "epoch": hist_df["epoch"].tolist(),
                "train_loss": hist_df["train_loss"].tolist(),
                "val_loss": hist_df["val_loss"].tolist(),
                "val_bleu": hist_df["val_bleu"].tolist(),
            }

    # ---- load preprocessed data ----
    data = torch.load(PROC_DIR / "encoded_data.pt", weights_only=False)
    zh_vocab = json.loads((PROC_DIR / "zh_vocab.json").read_text(encoding="utf-8"))
    id2char = {i: ch for ch, i in zh_vocab.items()}
    en_tokenizer = Tokenizer.from_file(str(PROC_DIR / "en_tokenizer.json"))
    src_vocab_size = en_tokenizer.get_vocab_size()
    tgt_vocab_size = len(zh_vocab)
    print(
        f"[data] train={len(data['train']['src']):,} val={len(data['val']['src']):,} "
        f"src_vocab={src_vocab_size} tgt_vocab={tgt_vocab_size}"
    )

    train_data = [
        {"src": s, "tgt": t}
        for s, t in zip(data["train"]["src"], data["train"]["tgt"])
    ]
    val_data = [
        {"src": s, "tgt": t, "tgt_text": r}
        for s, t, r in zip(
            data["val"]["src"], data["val"]["tgt"], data["val"]["tgt_text"]
        )
    ]
    del data

    # ---- model / optimizer / loss ----
    model_max_len = max(cfg.max_decode_len, 96) + 2
    model = Transformer(
        src_vocab_size, tgt_vocab_size, cfg.d_model, cfg.n_layers,
        cfg.n_heads, cfg.d_ff, cfg.dropout, max_len=model_max_len,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params / 1e6:.1f}M parameters")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9
    )

    MODEL_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    steps_per_epoch = (len(train_data) + cfg.batch_size - 1) // cfg.batch_size

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        global_step = start_epoch * steps_per_epoch
        print(f"[resume] lr continues from step {global_step:,}")

    if history is None:
        history = {"epoch": [], "train_loss": [], "val_loss": [], "val_bleu": []}
    best_epoch = (
        history["epoch"][int(np.argmax(history["val_bleu"]))]
        if history["epoch"] else -1
    )
    patience = 0

    with open(log_csv, "a" if args.resume else "w", newline="") as f:
        writer = csv.writer(f)
        if not args.resume:
            writer.writerow(
                ["epoch", "train_loss", "val_loss", "val_bleu", "lr", "epoch_seconds"]
            )

    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        model.train()
        epoch_start = time.time()
        random.shuffle(train_data)
        total_loss, total_tokens = 0.0, 0

        for i in range(0, len(train_data), cfg.batch_size):
            batch = train_data[i : i + cfg.batch_size]
            src, tgt, src_mask, tgt_mask = collate(batch)
            src, tgt = src.to(device), tgt.to(device)
            src_mask, tgt_mask = src_mask.to(device), tgt_mask.to(device)

            global_step += 1
            lr = noam_lr(global_step, cfg.d_model, cfg.warmup_steps, cfg.lr_peak)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            logits = model(src, tgt[:, :-1], src_mask, tgt_mask)
            loss = label_smoothed_loss(
                logits.reshape(-1, logits.size(-1)),
                tgt[:, 1:].reshape(-1),
                cfg.label_smoothing,
            )
            n_tokens = (tgt[:, 1:] != 0).sum().item()
            (loss / n_tokens).backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            total_loss += loss.item()
            total_tokens += n_tokens

        train_loss = total_loss / max(total_tokens, 1)
        val_loss, val_bleu = validate(model, val_data, device, cfg, id2char)
        epoch_time = time.time() - epoch_start

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_bleu"].append(val_bleu)

        print(
            f"[epoch {epoch:02d}/{cfg.epochs}] train_loss={train_loss:.3f} "
            f"val_loss={val_loss:.3f} val_bleu={val_bleu:.1f} "
            f"lr={lr:.5f} {epoch_time:.0f}s"
        )
        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, f"{train_loss:.4f}", f"{val_loss:.4f}",
                 f"{val_bleu:.2f}", f"{lr:.6f}", f"{epoch_time:.1f}"]
            )

        # ---- checkpointing ----
        checkpoint = {
            "model_state": model.state_dict(),
            "config": asdict(cfg),
            "src_vocab": src_vocab_size,
            "tgt_vocab": tgt_vocab_size,
            "max_len": model_max_len,
            "epoch": epoch,
            "best_bleu": max(best_bleu, val_bleu),
        }
        torch.save(checkpoint, MODEL_DIR / "last.pt")
        if val_bleu > best_bleu:
            best_bleu, best_epoch, patience = val_bleu, epoch, 0
            torch.save(checkpoint, MODEL_DIR / "best.pt")
            print(f"  [checkpoint] new best (BLEU={best_bleu:.1f})")
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"[stop] no improvement for {patience} epochs")
                break

    plot_curves(history, FIG_DIR / "04_training_curves.png")
    print(
        f"[done] best val BLEU={best_bleu:.1f} at epoch {best_epoch}; "
        f"checkpoints in {MODEL_DIR}/"
    )


if __name__ == "__main__":
    main()
