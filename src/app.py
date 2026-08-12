"""Interactive inference application: EN -> ZH neural machine translation.

Loads the trained Transformer and serves a Gradio web UI. The user types an
English sentence, the model translates it (beam search) in real time without
retraining.

Usage:
    conda run -n nlp_project python src/app.py
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import gradio as gr
import torch
from tokenizers import Tokenizer

from model import Transformer
from train import BOS_ID, EOS_ID, decode_ids_to_zh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

MAX_DECODE_LEN = 64
BEAM_SIZE = 4
BACK_TRANSLATE_TIMEOUT = 8  # seconds; demo stays responsive offline too


def _http_get_json(url: str) -> dict:
    """GET a URL and parse JSON, with a browser-ish User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=BACK_TRANSLATE_TIMEOUT) as resp:
        return json.loads(resp.read().decode())


def google_back_translate(text: str) -> str:
    """ZH->EN via the keyless Google Translate web endpoint."""
    url = (
        "https://translate.googleapis.com/translate_a/single"
        f"?client=gtx&sl=zh-CN&tl=en&dt=t&q={urllib.parse.quote(text)}"
    )
    data = _http_get_json(url)
    return "".join(seg[0] for seg in data[0])


def mymemory_back_translate(text: str) -> str:
    """ZH->EN via the free MyMemory API (fallback)."""
    url = (
        "https://api.mymemory.translated.net/get"
        f"?q={urllib.parse.quote(text)}&langpair=zh-CN%7Cen"
    )
    data = _http_get_json(url)
    return data["responseData"]["translatedText"]


def back_translate(text: str) -> str:
    """Third-party back-translation with provider fallback."""
    for fn in (google_back_translate, mymemory_back_translate):
        try:
            return fn(text)
        except Exception:
            continue
    return "(back-translation failed: network unavailable)"


def load_assets(checkpoint: Path, device: torch.device):
    """Load model weights, EN tokenizer and ZH vocabulary."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    state = ckpt["model_state"]
    # The positional-encoding buffer has a fixed length; derive it from the
    # checkpoint (explicit field if present, otherwise from the buffer shape)
    # so loading always matches the architecture the model was trained with.
    max_len = ckpt.get("max_len") or state["pos_enc.pe"].shape[1]
    model = Transformer(
        ckpt["src_vocab"], ckpt["tgt_vocab"], cfg["d_model"], cfg["n_layers"],
        cfg["n_heads"], cfg["d_ff"], cfg["dropout"], max_len=max_len,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    en_tokenizer = Tokenizer.from_file(str(PROC_DIR / "en_tokenizer.json"))
    zh_vocab = json.loads((PROC_DIR / "zh_vocab.json").read_text(encoding="utf-8"))
    id2char = {i: ch for ch, i in zh_vocab.items()}
    return model, en_tokenizer, id2char


def make_translator(model, en_tokenizer, id2char, device):
    def translate(sentence: str) -> str:
        if not sentence.strip():
            return "Please enter an English sentence."
        ids = en_tokenizer.encode(
            sentence.strip().lower(), add_special_tokens=False
        ).ids
        src = torch.tensor([ids], dtype=torch.long, device=device)
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)

        t0 = time.time()
        with torch.no_grad():
            hyp = model.beam_search(
                src, src_mask, MAX_DECODE_LEN, BOS_ID, EOS_ID, 0,
                beam_size=BEAM_SIZE,
            )[0].tolist()
        elapsed = time.time() - t0
        translation = decode_ids_to_zh(hyp, id2char)
        # Back-translate with a free third-party service so viewers can
        # compare the round trip against the original sentence at a glance.
        back = back_translate(translation)
        return (
            f"Our Transformer (EN -> ZH):\n{translation}\n\n"
            f"Third-party back-translation (Google / MyMemory):\n{back}\n\n"
            f"({elapsed * 1000:.0f} ms, beam={BEAM_SIZE})"
        )

    return translate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(MODEL_DIR / "best.pt"))
    parser.add_argument("--share", action="store_true",
                        help="create a public Gradio link")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[device] {device}")
    model, en_tokenizer, id2char = load_assets(Path(args.checkpoint), device)
    translate = make_translator(model, en_tokenizer, id2char, device)

    # Vertical (top-to-bottom) mobile-friendly layout: full-width blocks,
    # no fixed widths, generous text areas.
    css = """
    .gradio-container { max-width: 100% !important; }
    #app { max-width: 860px; margin: 0 auto; width: 100%; }
    """
    with gr.Blocks(css=css, title="EN → ZH Neural Machine Translation") as demo:
        gr.Markdown("# EN → ZH Neural Machine Translation")
        gr.Markdown(
            "Transformer (encoder–decoder) trained from scratch on the "
            "Tatoeba en-zh corpus. NLP Final Project — AIG230NAA."
        )
        with gr.Column(elem_id="app"):
            source = gr.Textbox(
                lines=4, placeholder="Type an English sentence...",
                label="English", autofocus=True,
            )
            button = gr.Button("Translate", variant="primary")
            target = gr.Textbox(
                label="Translation (with back-translation for comparison)",
                lines=12,
            )
            gr.Examples(
                examples=[
                    "I like to read books.",
                    "The weather is nice today.",
                    "He doesn't know what to do.",
                ],
                inputs=source,
            )
        button.click(translate, inputs=source, outputs=target)
        source.submit(translate, inputs=source, outputs=target)

    print("[app] starting Gradio interface at http://127.0.0.1:7860")
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
