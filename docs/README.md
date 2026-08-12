# Browser (WASM) demo of the EN → ZH Transformer

This folder is a self-contained static site: the trained model, exported to
ONNX, runs entirely in the browser via [onnxruntime-web](https://onnx.ai/onnxruntime/)
(WebAssembly / WebGPU). No server, no Python, no API keys.

## Run locally

```bash
cd docs
python3 -m http.server 8000
# open http://localhost:8000
```

## Deploy to GitHub Pages

1. Push this repository to GitHub (any repo).
2. Settings → Pages → Source: **Deploy from a branch** → branch `main`,
   folder **`/docs`**.
3. Done — the site is served at `https://<user>.github.io/<repo>/`.
   All asset paths are relative, so it works under any base path.

## How it works

```
docs/
├── index.html            # the demo page (mobile-friendly, vertical layout)
├── translate.js          # BPE tokenizer + beam search + ZH decoding (pure JS)
├── onnx/
│   ├── encoder.onnx      # src tokens -> encoder memory (run once)
│   └── decoder.onnx      # tgt tokens + memory -> next-token logits (per step)
└── assets/
    ├── tokenizer.json    # EN BPE vocab + merges (12,000 tokens)
    └── zh_chars.json     # ZH id -> character map
```

ONNX graphs are static, so the model is split into two single-step graphs
and the autoregressive loop (beam search, width 4, length penalty 0.6) runs
in JavaScript — the same architecture transformers.js uses for
encoder–decoder models. Re-export with:

```bash
conda run -n nlp_project python src/export_onnx.py
```

## Verification

The browser pipeline was verified end-to-end against the PyTorch model
(see `verify_onnx.py`, `verify_beam.py` at the repo root):

- ONNX graphs reproduce the torch model exactly (greedy + beam, native
  onnxruntime).
- The JS BPE encoder reproduces the Python `tokenizers` output exactly.
- Greedy decoding through onnxruntime-web (WASM) matches torch token-for-
  token.
- Beam search is a faithful port; the only observed differences are
  ulp-level float32 tie-flips between the WASM kernels and native CPU on
  near-tie candidates — outputs are equally valid translations.

## Notes

- Back-translation (Google gtx endpoint, MyMemory fallback) is used purely
  for display; the translation itself runs 100% locally.
- Model size ~38 MB fp32 — the first page load downloads it; the session is
  then cached by the browser.
