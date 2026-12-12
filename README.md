# 🍼 Baby Cry Detector

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Weights_on_Hugging_Face-yellow)](https://huggingface.co/MahziarHT/CNN-BiLSTM-cry-detector)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Inference](https://img.shields.io/badge/inference-ONNX_Runtime-005CED)](https://onnxruntime.ai/)

A small, honest binary cry detector: **CNN-BiLSTM on mel-spectrograms** (architecture
based on [DeepInfant](https://github.com/skytells-research/DeepInfant), retrained from
scratch) that listens to 7-second windows of audio and predicts **cry vs. non-cry**.

What makes the evaluation trustworthy: the train/test split is **subject-wise** —
no baby and no source clip appears in both sides — and duplicate recordings were
removed before splitting. Ships with fp32 **and** INT8 quantized ONNX weights
(~20 MB). The INT8 build targets small/embedded devices (e.g. Raspberry Pi Zero 2 W):
**it has been validated on desktop CPU only** and still needs on-device validation
before relying on embedded use.

## 🤗 What is on Hugging Face — one model, two weight files

Everything lives in a single Hugging Face repo:
**[MahziarHT/CNN-BiLSTM-cry-detector](https://huggingface.co/MahziarHT/CNN-BiLSTM-cry-detector)**.
It is **one detector** released at
two precisions of the same network — not two different models. Audio is linked,
never re-hosted:

| file | size | what it is | accuracy |
|---|---|---|---|
| `model_int8.onnx` (recommended, embedded) | 20.0 MB | production weights, INT8-quantized | 90.0% on the 150-clip export check |
| `model_fp32.onnx` | 75.6 MB | full-precision weights | 89.3% on the same export check |
| `labels.json` | <1 KB | metadata: class order, alarm threshold 0.6, mel recipe | — (not a model) |

The "export check" accuracies above prove the exported files reproduce the trained
model on 150 held-out clips. The **headline test accuracy is 88.7%** — see Results.

## 📊 Results — the three questions, kept separate

All headline numbers come from the **subject-wise held-out test split (177 clips)**,
evaluated once, with no tuning on the test set. Every number is traceable in
`results/eval_results.json`.

### 1) Can it tell crying from non-crying? (binary accuracy — the main result)

| model / split | test accuracy | test macro-F1 |
|---|---|---|
| binary (seed 42) | **88.7%** | 88.6% |
| binary (seed 1) | 80.2% | 80.2% |
| binary (seed 2) | 71.2% | 70.8% |
| binary — mean ± sd over 3 seeds | 80.0% ± 8.8 | 79.9% ± 8.9 |

### 2) How sensitive is it to real cries — and how often does it cry wolf? (alarm behaviour)

At the documented alarm operating point (threshold 0.6, stored in `labels.json`),
binary model (seed 42), subject-wise test split:

- **Sensitivity (recall on real cries): 97.3%** — of all true cry windows, this share triggers an alarm
- **Precision when alarming: 91.1%** — of all alarms, this share is a real cry
- **False-alarm rate: 6.8%** — share of non-cry windows wrongly flagged

These three are the numbers that matter if you use the model as a baby alarm.

### 3) Can it tell WHY the baby cries? (cry-type classification — research only)

Six classes: belly_pain, burping, cold_hot, discomfort, hungry, noise.

| model / split | test accuracy | test macro-F1 |
|---|---|---|
| sixcls CNN (seed 3) | 43.2% | 39.7% |
| AST (research comparison) | 47.7% | 44.0% |
| majority baseline | 19.3% | — |

Well above chance, but far from deployment — the `cold_hot` class has near-zero
recall. This task is **limited by labeled data, not by the architecture** (see
Limitations). The AST numbers are an internal research comparison only; **the AST
model itself is not published on Hugging Face** — its results live in
`results/eval_results.json`.

INT8 inference latency on desktop CPU: **23.6 ms** per 7-second window.

## 🔎 How this compares with DeepInfant

The architecture of this model follows [DeepInfant](https://github.com/skytells-research/DeepInfant)
(Skytells AI Research, Apache-2.0), retrained from scratch — we do not use its weights.
DeepInfant advertises **89%** accuracy for its V2 model (75–78% for its older
variants), on an evaluation split it does not document, and ships Apple-only CoreML
weights.

We therefore make **no superiority claim**. What we claim is different in kind:

1. **Documented protocol** — subject-wise split with duplicate removal, three seeds,
   the test set touched exactly once, every number traceable in
   `results/eval_results.json`.
2. **Portable, validated weights** — cross-platform ONNX (not Apple-only), with a
   numerically validated INT8 export (99.3% argmax agreement, max logit diff 3.3e-06).
3. **A documented alarm operating point** (threshold 0.6: sensitivity 97.3%,
   false-alarm rate 6.8%) that you can actually deploy against.

To our knowledge, infant-cry detectors that publish open weights *together with* a
complete, reproducible, subject-wise evaluation protocol are rare — transparency,
not a leaderboard number, is the selling point of this release.

## ⚠️ Limitations & future work

- **Cry-type classification needs more data, not a bigger model.** The dataset has
  few labeled clips per cry reason (the `cold_hot` class has near-zero recall), so
  6-class performance (43.2% accuracy) is far from deployment. More recordings per
  cry reason, more babies, and noisier real-home conditions are the main lever for
  improvement.
- **Desktop-only INT8 validation** — on-device (Raspberry Pi Zero 2 W) validation is
  future work; the README deliberately keeps the honest claim until then.
- **Binary by design** — the released model answers "is this a cry?", not "why".

## 🧠 Architecture

```mermaid
flowchart LR
    A["16 kHz mono audio<br/>7 s windows"] --> B["log-mel spectrogram<br/>80 bands, per-file norm"]
    B --> C["CNN blocks<br/>Conv + BatchNorm + ReLU"]
    C --> D["BiLSTM<br/>temporal modeling"]
    D --> E["FC + softmax<br/>cry vs non-cry"]
```

Training/export pipeline: subject-wise split → training with three seeds
(model selection on validation only) → threshold sweep (19 points) → ONNX export
→ INT8 quantization → numerical validation against the original model
(99.3% argmax agreement, max logit diff 3.3e-06).

## 🚀 Quickstart

```bash
pip install -r requirements.txt
python code/infer_onnx.py test.wav            # INT8 by default
python code/infer_onnx.py test.wav --weights fp32
```

Streaming microphone demo (optional):

```bash
pip install sounddevice
python code/realtime.py
```

<!-- Tip: record a short GIF of realtime.py (e.g. with ScreenToGif) and embed it here:
![realtime demo](docs/demo.gif) -->

## 🔁 Reproduce

```bash
python run_publish_pipeline.py --steps subject_split,retrain,thresholds,export
```

The pipeline replays the exact configurations, logs every step to
`publish_prep/z_report.txt`, and writes the release files
(`README`, `MODEL_CARD.md`, `NOTICE`, `eval_results.json`, `requirements.txt`).

## 📁 Repository layout

```
code/infer_onnx.py           # ONNX inference (file mode, sliding window)
code/realtime.py             # optional mic streaming demo
code/evaluate.py             # re-run test evaluation on your own clips
results/eval_results.json    # every number behind the claims
NOTICE / LICENSE / requirements.txt
```

## 📚 Dataset & licenses

- **Single source:** [Baby Crying Sounds Dataset](https://www.kaggle.com/datasets/mennaahmed23/baby-crying-sounds-dataset/data)
  (Kaggle, mennaahmed23) — the only dataset used for training and evaluation.
- **Deduplicated by us:** the Kaggle release contains augmented duplicate recordings;
  all duplicate/overlapping copies were removed before splitting (456 removed,
  857 unique clips kept), so near-duplicate leakage cannot inflate the accuracy.
- **Classes:** the released model is binary (cry vs non-cry; the non-cry side is the
  dataset's noise class). The six-class research evaluation covers belly_pain,
  burping, cold_hot, discomfort, hungry, noise.
- **Upstream credit:** the class structure and file naming trace to the
  [donate-a-cry corpus](https://github.com/gveres/donateacry-corpus) (ODbL 1.0 / DbCL 1.0) —
  credited as the original upstream source.
- The Kaggle page states no license (described as CC BY-NC 4.0 in Héritier et al. 2025;
  "unspecified" in arXiv:2608.08989) — therefore **audio is linked, never re-hosted**;
  full details in `NOTICE`.

## 📖 Citation

If you use this model or code, please cite:

```bibtex
@software{hosseini_tabar_2026_baby_cry_detector,
  author  = {Hosseini Tabar, Mahziar},
  title   = {Baby Cry Detector: a subject-wise evaluated CNN-BiLSTM cry detector with INT8 ONNX weights},
  year    = {2026},
  url     = {https://github.com/MahziarHT/baby-cry-detector}
}
```

The model architecture is based on DeepInfant (retrained from scratch on the
public Kaggle baby-cry dataset, not using DeepInfant's weights):

```bibtex
@article{DeepInfant,
  title   = {DeepInfant: A Deep Learning Model for Infant Cry Classification and Analysis},
  author  = {{Skytells AI Research}},
  year    = {2025},
  note    = {Apache License 2.0. \url{https://github.com/skytells-research/DeepInfant}}
}
```

## 🙏 Acknowledgments

- [DeepInfant](https://github.com/skytells-research/DeepInfant) (Skytells AI Research,
  Apache-2.0) — the base CNN-LSTM architecture this model re-implements
- [Baby Crying Sounds Dataset](https://www.kaggle.com/datasets/mennaahmed23/baby-crying-sounds-dataset/data)
  (Kaggle, mennaahmed23) — the training data
- [donate-a-cry corpus](https://github.com/gveres/donateacry-corpus) — upstream origin
  of the dataset's class taxonomy
- [Audio Spectrogram Transformer](https://github.com/YuanGongND/ast) (BSD-3-Clause) —
  research comparison model

> ⚠️ This project is a study/support tool and is **not a medical device**; it must not
> be used as the sole means of supervising an infant.
