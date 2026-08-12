"""Bisect: is the JS beam mismatch caused by fp differences between
onnxruntime and torch, or by a beam-logic difference?

Runs torch beam vs onnxruntime beam (both in Python, identical beam
algorithm) and reports whether they agree.
"""
import sys

sys.path.insert(0, "src")
import json

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import Transformer
from train import BOS_ID, EOS_ID, decode_ids_to_zh

SENTENCES = [
    "The weather is nice today.",
    "What is your name?",
]
MAX_LEN, BEAM = 64, 4
LP = 0.6


def load_torch_model():
    ckpt = torch.load("models/best.pt", map_location="cpu", weights_only=False)
    cfg, state = ckpt["config"], ckpt["model_state"]
    max_len = ckpt.get("max_len") or state["pos_enc.pe"].shape[1]
    m = Transformer(ckpt["src_vocab"], ckpt["tgt_vocab"], cfg["d_model"],
                    cfg["n_layers"], cfg["n_heads"], cfg["d_ff"],
                    cfg["dropout"], max_len=max_len)
    m.load_state_dict(state)
    m.eval()
    return m


def torch_beam(model, ids):
    src = torch.tensor([ids])
    sm = torch.ones(1, 1, 1, len(ids))
    return model.beam_search(src, sm, MAX_LEN, BOS_ID, EOS_ID, 0,
                             beam_size=BEAM)[0].tolist()


def ort_beam(enc, dec, ids, tie_order="stable"):
    """Beam search over the ONNX sessions.

    tie_order: 'quicksort' (numpy argsort, like the earlier reference) or
    'stable' (stable descending, original index order for ties -- the
    tie-break rule used by docs/translate.js).
    """
    src = np.array([ids], dtype=np.int64)
    src_mask = np.ones((1, 1, 1, len(ids)), dtype=np.float32)
    memory = enc.run(None, {"src": src, "src_mask": src_mask})[0]
    bsz = BEAM
    beams = [[BOS_ID] for _ in range(bsz)]
    scores = np.full(bsz, -np.inf, dtype=np.float32)
    scores[0] = 0.0
    finished = np.zeros(bsz, dtype=bool)
    for step in range(MAX_LEN):
        t = len(beams[0])
        tgt = np.array(beams, dtype=np.int64)
        tm = np.tril(np.ones((1, 1, t, t), dtype=np.float32))
        logits = dec.run(None, {
            "tgt": tgt,
            "memory": np.repeat(memory, bsz, axis=0),
            "src_mask": np.repeat(src_mask, bsz, axis=0),
            "tgt_mask": tm,
        })[0][:, -1]  # [bsz, vocab]
        log_probs = F.log_softmax(torch.from_numpy(logits), dim=-1).numpy()
        log_probs = log_probs.astype(np.float32)
        log_probs[finished] = -np.inf
        log_probs[np.arange(bsz), 0] = np.where(finished, 0.0,
                                                log_probs[np.arange(bsz), 0])
        lp = ((5.0 + step) / 6.0) ** LP
        cand = (scores[:, None] + log_probs) / lp
        flat = cand.reshape(-1)
        if tie_order == "stable":
            idx = np.lexsort((np.arange(flat.size), -flat))[:bsz]
        else:
            idx = np.argsort(flat)[::-1][:bsz]
        prev = idx // log_probs.shape[1]
        tok = idx % log_probs.shape[1]
        beams = [beams[p] + [int(tk)] for p, tk in zip(prev, tok)]
        scores = flat[idx] * lp
        finished = finished[prev] | (tok == EOS_ID)
        if finished.all():
            break
    return beams[int(scores.argmax())]


def main():
    torch_model = load_torch_model()
    tok = Tokenizer.from_file("data/processed/en_tokenizer.json")
    zh = json.load(open("data/processed/zh_vocab.json", encoding="utf-8"))
    id2char = {i: c for c, i in zh.items()}
    enc = ort.InferenceSession("docs/onnx/encoder.onnx",
                               providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession("docs/onnx/decoder.onnx",
                               providers=["CPUExecutionProvider"])
    for s in SENTENCES:
        ids = tok.encode(s.strip().lower(), add_special_tokens=False).ids
        tb = torch_beam(torch_model, ids)
        oq = ort_beam(enc, dec, ids, tie_order="quicksort")
        os_ = ort_beam(enc, dec, ids, tie_order="stable")
        print(f"| {s}")
        print(f"   torch topk : {decode_ids_to_zh(tb, id2char)}")
        print(f"   ort  quick  : {decode_ids_to_zh(oq, id2char)} "
              f"{'== torch' if oq == tb else '!= torch'}")
        print(f"   ort  stable : {decode_ids_to_zh(os_, id2char)} "
              f"{'== torch' if os_ == tb else '!= torch'}")


if __name__ == "__main__":
    main()
