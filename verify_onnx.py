"""Verify the exported ONNX graphs reproduce the torch model exactly.

Runs greedy decoding end-to-end through onnxruntime (encoder + decoder
step) and compares every generated token with the PyTorch model.
"""
import sys

sys.path.insert(0, "src")
import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

from model import Transformer
from train import BOS_ID, EOS_ID, decode_ids_to_zh

SENTENCES = [
    "I like to read books.",
    "The weather is nice today.",
    "He doesn't know what to do.",
    "What is your name?",
]

MAX_LEN = 64


def load_torch_model():
    ckpt = torch.load("models/best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    state = ckpt["model_state"]
    max_len = ckpt.get("max_len") or state["pos_enc.pe"].shape[1]
    model = Transformer(
        ckpt["src_vocab"], ckpt["tgt_vocab"], cfg["d_model"], cfg["n_layers"],
        cfg["n_heads"], cfg["d_ff"], cfg["dropout"], max_len=max_len,
    )
    model.load_state_dict(state)
    model.eval()
    return model


def onnx_greedy(sess_enc, sess_dec, src_ids):
    src = np.array([src_ids], dtype=np.int64)
    src_mask = np.ones((1, 1, 1, len(src_ids)), dtype=np.float32)
    memory = sess_enc.run(None, {"src": src, "src_mask": src_mask})[0]
    ys = [BOS_ID]
    for _ in range(MAX_LEN):
        t = len(ys)
        tgt = np.array([ys], dtype=np.int64)
        tgt_mask = np.tril(np.ones((1, 1, t, t), dtype=np.float32))
        logits = sess_dec.run(
            None,
            {"tgt": tgt, "memory": memory,
             "src_mask": src_mask, "tgt_mask": tgt_mask},
        )[0]
        next_tok = int(logits[0, -1].argmax())
        ys.append(next_tok)
        if next_tok == EOS_ID:
            break
    return ys


def main():
    torch_model = load_torch_model()
    tok = Tokenizer.from_file("data/processed/en_tokenizer.json")
    zh_vocab = __import__("json").load(
        open("data/processed/zh_vocab.json", encoding="utf-8")
    )
    id2char = {i: ch for ch, i in zh_vocab.items()}

    sess_enc = ort.InferenceSession(
        "docs/onnx/encoder.onnx", providers=["CPUExecutionProvider"]
    )
    sess_dec = ort.InferenceSession(
        "docs/onnx/decoder.onnx", providers=["CPUExecutionProvider"]
    )
    print(f"encoder inputs: {[i.name for i in sess_enc.get_inputs()]}")
    print(f"decoder inputs: {[i.name for i in sess_dec.get_inputs()]}")

    all_ok = True
    for s in SENTENCES:
        ids = tok.encode(s.strip().lower(), add_special_tokens=False).ids
        src = torch.tensor([ids], dtype=torch.long)
        src_mask = torch.ones(1, 1, 1, len(ids))
        with torch.no_grad():
            torch_ys = torch_model.greedy_decode(
                src, src_mask, MAX_LEN, BOS_ID, EOS_ID
            )[0].tolist()
        onnx_ys = onnx_greedy(sess_enc, sess_dec, ids)
        match = torch_ys == onnx_ys
        all_ok &= match
        print(f"{'OK ' if match else 'MISMATCH'} | {s}")
        print(f"   torch: {decode_ids_to_zh(torch_ys, id2char)}")
        print(f"   onnx : {decode_ids_to_zh(onnx_ys, id2char)}")
        if not match:
            print(f"   torch ids: {torch_ys}")
            print(f"   onnx  ids: {onnx_ys}")

    print("\nALL MATCH" if all_ok else "\nMISMATCH FOUND")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
