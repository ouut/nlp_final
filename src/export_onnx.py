"""Export the trained Transformer to ONNX for browser (WASM) deployment.

ONNX graphs are static, so the model is split into two single-step graphs:

  encoder.onnx : src tokens + src mask  ->  encoder memory   (run once)
  decoder.onnx : tgt tokens + memory + masks -> next-token logits
                 (run once per autoregressive step)

The autoregressive loop (greedy / beam search) lives in JavaScript
(docs/translate.js). Tokenizer vocabulary/merges and the ZH id->char map
are exported as plain JSON so the JS side needs no extra libraries.

Usage:
    python src/export_onnx.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer

from model import Transformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"

OPSET = 17


class EncoderWrapper(nn.Module):
    def __init__(self, model: Transformer):
        super().__init__()
        self.model = model

    def forward(self, src, src_mask):
        return self.model.encode(src, src_mask)


class DecoderWrapper(nn.Module):
    def __init__(self, model: Transformer):
        super().__init__()
        self.model = model

    def forward(self, tgt, memory, src_mask, tgt_mask):
        # decode() returns pre-projection hidden states; apply the output
        # projection so the exported graph produces vocabulary logits.
        out = self.model.decode(tgt, memory, src_mask, tgt_mask)
        return self.model.output_proj(out)


def load_model(checkpoint: Path) -> tuple[Transformer, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    state = ckpt["model_state"]
    max_len = ckpt.get("max_len") or state["pos_enc.pe"].shape[1]
    model = Transformer(
        ckpt["src_vocab"], ckpt["tgt_vocab"], cfg["d_model"], cfg["n_layers"],
        cfg["n_heads"], cfg["d_ff"], cfg["dropout"], max_len=max_len,
    )
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def export_graphs(model: Transformer, cfg: dict) -> None:
    onnx_dir = DOCS_DIR / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    d_model = cfg["d_model"]

    # ---- encoder: [1, seq] -> [1, seq, d_model] ----
    seq = 8
    src = torch.zeros((1, seq), dtype=torch.long)
    src_mask = torch.ones((1, 1, 1, seq), dtype=torch.float)
    torch.onnx.export(
        EncoderWrapper(model).eval(),
        (src, src_mask),
        str(onnx_dir / "encoder.onnx"),
        input_names=["src", "src_mask"],
        output_names=["memory"],
        dynamic_axes={
            "src": {1: "seq"},
            "src_mask": {3: "seq"},
            "memory": {1: "seq"},
        },
        opset_version=OPSET,
        dynamo=False,  # legacy exporter: single-file model, stable dynamic axes
    )
    print(f"[export] {onnx_dir / 'encoder.onnx'}")

    # ---- decoder: [1,t] + [1,seq,d] + masks -> [1,t,vocab] ----
    t = 6
    tgt = torch.zeros((1, t), dtype=torch.long)
    memory = torch.zeros((1, seq, d_model), dtype=torch.float)
    tgt_mask = torch.tril(torch.ones(t, t)).unsqueeze(0).unsqueeze(0)
    torch.onnx.export(
        DecoderWrapper(model).eval(),
        (tgt, memory, src_mask, tgt_mask),
        str(onnx_dir / "decoder.onnx"),
        input_names=["tgt", "memory", "src_mask", "tgt_mask"],
        output_names=["logits"],
        dynamic_axes={
            # batch dims are dynamic too: beam search runs beam_size
            # hypotheses in one decoder call.
            "tgt": {0: "batch", 1: "t"},
            "memory": {0: "batch", 1: "seq"},
            "src_mask": {0: "batch", 3: "seq"},
            "tgt_mask": {0: "batch", 2: "t", 3: "t"},
            "logits": {0: "batch", 1: "t"},
        },
        opset_version=OPSET,
        dynamo=False,  # legacy exporter: single-file model, stable dynamic axes
    )
    print(f"[export] {onnx_dir / 'decoder.onnx'}")


def export_tokenizer_assets() -> None:
    """Export BPE vocab+merges and the ZH id->char map as plain JSON."""
    assets = DOCS_DIR / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    # The tokenizers library saves the standard HuggingFace tokenizer.json
    # format; parse it directly (stable, version-independent).
    tok_json = json.loads(
        (PROC_DIR / "en_tokenizer.json").read_text(encoding="utf-8")
    )
    vocab = tok_json["model"]["vocab"]
    # merges are "a b" strings in the classic format, but newer tokenizers
    # versions may store them as [a, b] lists already -- handle both.
    merges = [
        m.split() if isinstance(m, str) else list(m)
        for m in tok_json["model"]["merges"]
    ]
    with open(assets / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump({"vocab": vocab, "merges": merges}, f, ensure_ascii=False)
    print(f"[export] {assets / 'tokenizer.json'} "
          f"(vocab={len(vocab):,}, merges={len(merges):,})")

    zh_vocab = json.loads(
        (PROC_DIR / "zh_vocab.json").read_text(encoding="utf-8")
    )
    id2char = [None] * len(zh_vocab)
    for ch, i in zh_vocab.items():
        id2char[i] = ch
    with open(assets / "zh_chars.json", "w", encoding="utf-8") as f:
        json.dump(id2char, f, ensure_ascii=False)
    print(f"[export] {assets / 'zh_chars.json'} ({len(id2char):,} ids)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(MODEL_DIR / "best.pt"))
    args = parser.parse_args()

    model, cfg = load_model(Path(args.checkpoint))
    print(f"[model] {args.checkpoint} | d_model={cfg['d_model']} "
          f"layers={cfg['n_layers']}")
    export_graphs(model, cfg)
    export_tokenizer_assets()
    print("[done] docs/ is ready for GitHub Pages")


if __name__ == "__main__":
    main()
