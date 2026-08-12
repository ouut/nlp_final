# EN → ZH Neural Machine Translation with a Transformer

**NLP Final Project (Option 1) — AIG230NAA, Seneca Polytechnic**

A complete end-to-end neural machine translation system: an encoder–decoder
Transformer implemented from scratch in PyTorch, trained on Tatoeba English→
Chinese sentence pairs, evaluated with BLEU, and served through two
inference applications.

- 🖥️ **Live browser demo (WASM):** <https://ouut.github.io/nlp_final/>
- 🎬 **Demonstration video:** <https://www.youtube.com/watch?v=JU7dxHotZsw>
- 📄 **Project report** (methodology, results, error analysis):
  [report.md](report.md)

---

## Deliverables

| # | Required | Provided |
|---|---|---|
| 1 | Source code | `src/` (all pipeline stages, see manifest below) |
| 2 | Trained model | `models/best.pt` (36.5 MB checkpoint, includes full hyperparameter config) |
| 3 | Project report | [report.md](report.md) |
| 4 | Demonstration video | <https://www.youtube.com/watch?v=JU7dxHotZsw> |

## 1. Install dependencies & set up the environment

Requires [conda](https://docs.conda.io/) (Python 3.12). One command creates
the `nlp_project` environment with every dependency pinned in
`environment.yml`:

```bash
conda env create -f environment.yml
```

## 2. Train the model (optional — weights are included)

`models/best.pt` already contains the trained weights, so training is only
needed to reproduce the pipeline from scratch. Full pipeline:

```bash
# 1) Build the dataset from the Tatoeba exports (auto-downloads if missing)
conda run -n nlp_project python src/build_dataset.py

# 2) Data exploration (statistics + figures/01-03)
conda run -n nlp_project python src/explore_data.py

# 3) Preprocessing (tokenizers, vocabularies, splits)
conda run -n nlp_project python src/preprocess.py

# 4) Train (~40 min on Apple MPS; 39 epochs, early stopping)
conda run -n nlp_project python src/train.py

# 5) Evaluate + error analysis (BLEU, outputs/error_analysis.md)
conda run -n nlp_project python src/evaluate.py
```

## 3. Load the trained model & run the inference application

The Gradio app loads `models/best.pt` (no retraining), translates any
sentence with beam search, and shows a third-party back-translation for
comparison:

```bash
conda run -n nlp_project python src/app.py
# open http://127.0.0.1:7860
```

The same model also runs **entirely in the browser** (no Python) at
<https://ouut.github.io/nlp_final/> — see `docs/README.md` for how that
deployment works and how to re-export it (`src/export_onnx.py`).

## 4. File manifest

All files in the submission package. *(git)* = committed to GitHub;
regenerable files show the command that rebuilds them.

### Root

| File | Size | Purpose |
|---|---|---|
| `README.md` | 16 KB | This guide: setup, training, inference, file manifest |
| `report.md` | 12 KB | Project report: methodology, results, error analysis |
| `environment.yml` | 1 KB | Conda environment definition (recreate with `conda env create -f environment.yml`) |
| `demo_video_script.md` | 4 KB | Screen-recording script used for the demo video |
| `verify_onnx.py` | 8 KB | Verifies the ONNX exports reproduce the torch model exactly |
| `verify_beam.py` | 8 KB | Verifies beam-search parity (torch vs onnxruntime, tie-break analysis) |
| `.gitignore` | 1 KB | Excludes raw dumps and regenerable artifacts |

### `src/` — source code (all pipeline stages)

| File | Size | Purpose | Produces |
|---|---|---|---|
| `build_dataset.py` | 8 KB | Downloads Tatoeba dumps, joins sentences+links, extracts EN↔ZH pairs | `data/raw/en_zh.tsv` |
| `explore_data.py` | 4 KB | Corpus statistics and visualizations | `figures/01–03` |
| `preprocess.py` | 8 KB | Cleaning, OpenCC script normalization, EN BPE + ZH char vocab, splits, encoding | `data/processed/*` |
| `model.py` | 12 KB | Transformer (encoder–decoder) from scratch: positional encoding, multi-head attention, pre-LN blocks, weight tying, greedy + beam search | — |
| `train.py` | 16 KB | Training loop: Noam schedule, label smoothing, gradient clipping, early stopping, checkpoints, curves | `models/*.pt`, `figures/04`, `outputs/training_log.csv` |
| `evaluate.py` | 12 KB | Test-set BLEU (greedy vs beam) + sentence-level chrF + categorized error analysis | `outputs/test_predictions.tsv`, `outputs/error_analysis.md`, `figures/05` |
| `app.py` | 8 KB | Gradio inference app (beam search + third-party back-translation) | — |
| `export_onnx.py` | 8 KB | ONNX export (encoder + single-step decoder) + JS tokenizer/vocab assets | `docs/onnx/*`, `docs/assets/*` |

### `data/`

| File | Size | Purpose | Regenerable with |
|---|---|---|---|
| `raw/en_zh.tsv` *(git)* | 5.9 MB | **77,504 English↔Mandarin sentence pairs** — the training corpus | `build_dataset.py --force` |
| `raw/sentences.csv` | 720 MB | All 13.5M Tatoeba sentences (intermediate, gitignored) | `build_dataset.py` |
| `raw/links.csv` | 433 MB | All 28.4M translation links (intermediate, gitignored) | `build_dataset.py` |
| `raw/sentences.tar.bz2`, `raw/links.tar.bz2` | 208+142 MB | Raw Tatoeba downloads (intermediate, gitignored) | auto-downloaded by `build_dataset.py` |
| `processed/encoded_data.pt` | 12 MB | Encoded train/val/test tensors (73,713 / 1,139 / 1,139) | `preprocess.py` |
| `processed/en_tokenizer.json` | 792 KB | English BPE tokenizer (12,000-token vocab + merges) | `preprocess.py` |
| `processed/zh_vocab.json` | 48 KB | Chinese character vocabulary (3,680 entries, char→id) | `preprocess.py` |

### `models/` — trained model (Deliverable #2)

| File | Size | Purpose |
|---|---|---|
| `best.pt` *(git)* | 36.5 MB | Final trained weights (epoch 29, val BLEU 25.31) + full hyperparameter config — **this is the checkpoint used for inference** |
| `last.pt` *(git)* | 36.5 MB | Last-epoch snapshot (epoch 39); supports `train.py --resume` |

### `figures/` — report visualizations

| File | Size | Purpose |
|---|---|---|
| `01_length_distributions.png` | 40 KB | EN word / ZH char length histograms |
| `02_top_chars.png` | 32 KB | Top-20 most frequent Chinese characters |
| `03_length_scatter.png` | 36 KB | EN word count vs ZH char count |
| `04_training_curves.png` | 72 KB | Train/val loss + validation BLEU per epoch |
| `05_error_analysis.png` | 68 KB | Error category distribution + chrF vs source length |

### `outputs/` — evaluation & error-analysis artifacts

| File | Size | Purpose |
|---|---|---|
| `training_log.csv` | 4 KB | Per-epoch metrics (loss, val BLEU, LR, timing) |
| `test_predictions.tsv` | 60 KB | Full test-set predictions with chrF and diagnostic features |
| `error_analysis.md` | 12 KB | 25 worst translations, error categories, root causes, improvements |

### `docs/` — browser (WASM) deployment, live at <https://ouut.github.io/nlp_final/>

| File | Size | Purpose |
|---|---|---|
| `index.html` | 12 KB | Demo page (mobile-friendly, loading progress bar, back-translation) |
| `translate.js` | 8 KB | Pure-JS BPE tokenizer + beam search + ZH decoding |
| `README.md` | 4 KB | How the WASM deployment works + GitHub Pages steps |
| `.nojekyll` | 0 B | Prevents Jekyll processing on GitHub Pages |
| `onnx/encoder.onnx` | 21.9 MB | Encoder graph (src tokens → memory) |
| `onnx/decoder.onnx` | 16.6 MB | Single-step decoder graph (tgt + memory → logits) |
| `assets/tokenizer.json` | 388 KB | BPE vocab + merges for the JS tokenizer |
| `assets/zh_chars.json` | 28 KB | ZH id→char map for the JS decoder |

## 5. Packaging notes

- **Include in the submission:** `src/`, `models/`, `report.md`, this
  README, `figures/`, `outputs/`, `docs/`, `environment.yml`,
  `data/processed/` (so training/eval/app run out of the box), and
  `data/raw/en_zh.tsv`.
- **Exclude:** the multi-GB raw dumps (`data/raw/*.csv`, `*.tar.bz2`) —
  they are regenerable and `.gitignore` already covers them.
- **Reproduce everything from scratch:** `build_dataset.py` →
  `preprocess.py` → `train.py` → `evaluate.py` (details in §2).
