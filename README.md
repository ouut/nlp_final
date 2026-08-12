# EN → ZH Neural Machine Translation with a Transformer

**NLP Final Project (Option 1) — AIG230NAA, Seneca Polytechnic**

A complete end-to-end neural machine translation system: an encoder–decoder
Transformer implemented from scratch in PyTorch, trained on Tatoeba English→
Chinese sentence pairs, evaluated with BLEU, and served through an
interactive web application.

---

## 1. Quickstart

```bash
# 1) Create the environment (one-time)
conda env create -f environment.yml

# 2) Build the dataset from the Tatoeba exports
conda run -n nlp_project python src/build_dataset.py

# 3) Explore + preprocess (tokenizers, vocabularies, splits)
conda run -n nlp_project python src/explore_data.py
conda run -n nlp_project python src/preprocess.py

# 4) Train (40 epochs max, early stopping; ~1–2 min/epoch on Apple MPS)
conda run -n nlp_project python src/train.py

# 5) Evaluate + error analysis
conda run -n nlp_project python src/evaluate.py

# 6) Launch the interactive inference app
conda run -n nlp_project python src/app.py
# open http://127.0.0.1:7860
```

Pre-trained weights are included at `models/best.pt`, so steps 2–4 are only
needed to reproduce the pipeline from scratch.

## 2. Project structure

```
nlp_final/
├── environment.yml          # conda environment definition
├── README.md                # this report
├── data/
│   ├── raw/                 # Tatoeba exports + extracted en_zh.tsv
│   └── processed/           # encoded_data.pt, en_tokenizer.json, zh_vocab.json
├── src/
│   ├── build_dataset.py     # extract EN↔ZH pairs from Tatoeba dumps
│   ├── explore_data.py      # corpus statistics + figures
│   ├── preprocess.py        # cleaning, tokenization, splits, encoding
│   ├── model.py             # Transformer from scratch (encoder–decoder)
│   ├── train.py             # training loop, Noam schedule, checkpoints
│   ├── evaluate.py          # BLEU + error analysis
│   └── app.py               # Gradio inference application
├── models/                  # trained checkpoints (best.pt, last.pt)
├── figures/                 # exploration, training curves, error analysis
└── outputs/                 # training log, predictions, error report
```

## 3. Data collection & exploration

The dataset is the [Tatoeba Project](https://tatoeba.org) — a community
collection of sentences and translations. The official exports
(`sentences.csv` + `links.csv`, ~13.5M sentences, ~28.4M links) were joined
on the translation links to extract **77,504 unique English↔Mandarin
sentence pairs**.

Key statistics (see `figures/01–03`):

| Statistic | Value |
|---|---|
| Sentence pairs | 77,504 |
| English vocabulary (words) | 32,364 |
| Chinese vocabulary (characters) | 5,063 |
| EN sentence length (mean / median) | 6.9 / 6 words |
| ZH sentence length (mean / median) | 11.2 / 10 chars |
| ZH chars / EN words ratio | 1.69 |

Observations: sentences are short conversational utterances (the corpus is
user-contributed everyday speech, not news text); the ZH/EN length ratio of
~1.7 reflects the morphological density of Chinese; a handful of extreme
outliers (one "sentence" of 21k characters) motivates the length filters in
preprocessing.

## 4. Preprocessing pipeline

Every decision below is a deliberate choice:

1. **Cleaning** — whitespace normalization, empty-pair removal.
2. **English lowercasing** — shrinks the vocabulary and lets the BPE budget
   concentrate on real subword patterns rather than case variants.
3. **Script normalization** — traditional Chinese converted to simplified
   with OpenCC, unifying the mixed-script Tatoeba data and shrinking the
   character vocabulary from 5,063 to 3,680.
4. **Length filtering** — pairs outside [2, 48] EN words / [2, 64] ZH chars,
   or with a ZH/EN ratio above 3.0, are dropped (removes the outlier
   sentences seen in exploration; keeps 98% of the data).
5. **Tokenization** —
   - *English:* BPE with a 12,000-token vocabulary trained on the training
     split only (no leakage), via the HuggingFace `tokenizers` library.
   - *Chinese:* **character-level**. Chinese characters are morphemes, so a
     character vocabulary is small, needs no segmentation tool, and has no
     out-of-vocabulary problem at inference time. This is a standard design
     choice for compact EN→ZH systems.
6. **Encoding** — target sequences wrapped in `<bos>`/`<eos>`; attention
   masks built from padding; sequences padded per batch (dynamic padding).
7. **Splits** — train 73,713 / validation 1,139 / test 1,139 (98/1/1),
   with a fixed seed for reproducibility.

## 5. Model architecture

The Transformer (Vaswani et al., 2017) is implemented from scratch using
only low-level PyTorch modules — no `nn.Transformer` layers, no high-level
trainers:

- Sinusoidal **positional encodings**
- **Multi-head attention** (8 heads) with scaled dot-product scoring
- **Encoder**: 3 blocks of self-attention + position-wise FFN (ReLU,
  `d_ff=1024`), pre-LN residual connections
- **Decoder**: 3 blocks of *causal* self-attention + *cross-attention* over
  the encoder memory + FFN
- **Weight tying** between the target embedding and the output projection
- Decoding: greedy and **beam search** (width 4, length penalty 0.6)

Hyperparameters: `d_model=256`, 3 layers, 8 heads, `d_ff=1024`,
`dropout=0.1`, ~9.5M parameters. The compact size is a deliberate fit for
the corpus size (~74k pairs) and single-machine training.

## 6. Training

- **Optimizer**: Adam (β₁=0.9, β₂=0.98, ε=10⁻⁹) with the **Noam warmup
  schedule** (warmup 4,000 steps) — the schedule from the original paper.
- **Loss**: label-smoothed cross-entropy (ε=0.1), padding ignored.
- **Regularization**: dropout 0.1, gradient clipping (max norm 1.0),
  early stopping on validation BLEU (patience 10).
- **Teacher forcing** during training; validation BLEU computed with greedy
  decoding on a fixed 200-sentence sample every epoch.
- Training curves: `figures/04_training_curves.png`; per-epoch metrics in
  `outputs/training_log.csv`.

**Results.** Training ran for 39 epochs (~61 s/epoch on Apple MPS, ~40 min
total). Train loss fell from 5.57 to 1.58; validation BLEU rose from 3.8
(epoch 1) to a plateau around 24–25, peaking at **25.31 at epoch 29**.
Early stopping (patience 10 on validation BLEU) terminated the run; the
epoch-29 checkpoint is saved as `models/best.pt`. The mild divergence of
train/val loss in the final epochs indicates light overfitting — expected
for a 9.5M-parameter model on ~74k pairs.

## 7. Evaluation

Test-set BLEU is computed with **sacrebleu** using character-level
tokenization for Chinese (`tokenize='zh'`), the standard protocol for
Chinese MT evaluation. Greedy and beam decoding are compared.

**Results** (1,139-sentence test set; beam on a 300-sentence sample):

| Decoding | BLEU |
|---|---|
| Greedy, full test set | **30.46** |
| Greedy, 300-sentence sample | 33.54 |
| Beam search (width 4), 300-sentence sample | **36.24** |

Beam search improves BLEU by **+2.7** over greedy on the same sample,
confirming the value of the search strategy. As an external reference
point, the AMTA 2022 game-translation study reports BLEU 27–37 for
commercial systems (Google Translate, DeepL) on a much harder out-of-domain
test set — our score sits in a comparable band on everyday Tatoeba text.

## 8. Error analysis

The 25 lowest-chrF translations on the test set are examined in
`outputs/error_analysis.md`, categorized by automatic diagnostic features
(repetition loops, untranslated source words, truncation, length) and
discussed in terms of: incorrect word order, repeated words, missing
information, unknown vocabulary, and long-sentence degradation.
See `figures/05_error_analysis.png` for the category distribution and the
chrF-vs-length scatter.

**Findings.** Semantic/word-order errors dominate (85% of the sample —
the catch-all for subtle failures), followed by long-sentence degradation
(8.7%), repetition loops (3.7%), untranslated words (2.3%), and missing
information (0.3%). The most instructive failure modes: polysemy
disambiguation ("metals contract" → 合同 instead of 收缩), collapse of
argument structure in long clauses, decoder repetition loops ("国国国国"),
and proper nouns left untransliterated. Full per-example discussion, root
causes, and concrete improvements (data scale, capacity, n-gram
repetition penalties, chrF/human evaluation) are in
`outputs/error_analysis.md`.

## 9. Inference application

`src/app.py` is a Gradio web application: it loads the saved checkpoint,
tokenizes any user sentence, generates a translation with beam search (no
retraining), and displays it in real time with the inference latency
(~100–150 ms/sentence on Apple MPS). The UI also shows a **third-party
back-translation** (keyless Google Translate endpoint, MyMemory fallback) of
the model's output, so viewers can verify the round trip against the
original sentence at a glance.

## 10. Development notes: two decoding bugs

Two non-trivial bugs were found and fixed during development — both live in
the generation path (training itself was unaffected):

1. **Batch-dimension bug in attention projection.** In beam search the
   decoder queries come from `beam_size` hypotheses while keys/values come
   from a *single* source sequence, so projecting k/v with the query's
   batch size silently reshaped the memory tensor
   (`[1, 12, 256]` → `[4, 3, 8, 32]`), scrambling it and crashing the
   attention mask broadcast. Fix: each projection uses its own tensor's
   batch dimension, and the memory/mask are expanded to the beam width
   (each beam attends to the same encoded source).
2. **Missing output projection in decoding.** `decode()` returns pre-
   projection hidden states (d_model dims), but greedy/beam decoding
   treated them as vocabulary logits, so `argmax` ran over 256 hidden
   dimensions and generated the same handful of low-id characters in loops
   ("不...产产产..."). Teacher forcing masked this because `forward()`
   applies the projection. Fix: `output_proj` is applied to the decoder
   output before scoring tokens. After the fix, the same checkpoint
   translated *"I like to read books."* → *"我喜欢读书。"*.

This mirrors a real production lesson: **validate the inference path
early** — a model can train perfectly while its generation code is broken.

## 11. Reproducibility

- Fixed seeds (`seed=42`) for shuffling and splits.
- `environment.yml` pins the conda environment; the trained checkpoint
  stores the full hyperparameter config.
- All intermediate artifacts (tokenizer, vocabulary, encoded data) are saved
  under `data/processed/`.

## 12. Submission checklist

Required deliverables and where they live:

1. **Source code** — `src/` (all pipeline stages)
2. **Trained model** — `models/best.pt` (38 MB checkpoint, includes config)
3. **Project report** — this README
4. **Demonstration video** — record following `demo_video_script.md`

## 13. Browser (WASM) demo

The trained model is also deployed as a static site in `docs/` — exported to
ONNX (encoder + single-step decoder graphs, `src/export_onnx.py`) and run
fully client-side with onnxruntime-web (WebAssembly/WebGPU), including a
pure-JS BPE tokenizer and beam search (`docs/translate.js`). Verified
token-for-token against the PyTorch model (`verify_onnx.py`,
`verify_beam.py`). Deploy: GitHub → Settings → Pages → `/docs`. See
`docs/README.md`.

Packaging tips: exclude the large raw Tatoeba dumps
(`data/raw/sentences.csv`, `data/raw/links.csv`, `*.tar.bz2`) from the
submission — the dataset can be rebuilt from the exports with
`python src/build_dataset.py`. Keep `data/processed/` so training,
evaluation, and the app all run out of the box.

## 13. Rubric mapping

| Criterion | Where |
|---|---|
| Data collection & exploration | §3, `src/build_dataset.py`, `src/explore_data.py`, `figures/01–03` |
| Data preprocessing | §4, `src/preprocess.py` |
| Transformer model development | §5, `src/model.py` |
| Training pipeline | §6, `src/train.py`, `figures/04` |
| Evaluation & baseline comparison | §7, `src/evaluate.py` |
| Error analysis | §8, `outputs/error_analysis.md`, `figures/05` |
| Inference application | §9, `src/app.py` |
| Code quality | PEP8-style modules, docstrings, typed signatures |
