# 🍼 Baby Cry Detector

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Weights_on_Hugging_Face-yellow)](<HF-MODEL-URL>)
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

## 🤗 Trained model (weights)

Weights are hosted on Hugging Face — **audio is linked, never re-hosted**:

| artifact | size | accuracy (150 val clips) | link |
|---|---|---|---|
| `model_int8.onnx` (recommended, embedded) | 20 MB | 90.0% | <HF-MODEL-URL>/blob/main/model_int8.onnx |
| `model_fp32.onnx` | 75.6 MB | 89.3% | <HF-MODEL-URL>/blob/main/model_fp32.onnx |
| `labels.json` (incl. alarm operating point) | — | — | <HF-MODEL-URL>/blob/main/labels.json |

## 📊 Results (held-out test, evaluated once, no tuning on test)

| model / split | test accuracy | test macro-F1 |
|---|---|---|
| binary (seed 42) | **88.7%** | 88.6% |
| binary (seed 1) | 80.2% | 80.2% |
| binary (seed 2) | 71.2% | 70.8% |
| sixcls (seed 3) | 43.2% | 39.7% |
| ast (seed −) | 47.7% | 44.0% |
| binary — mean ± sd over 3 seeds | 80.0% ± 8.8 | 79.9% ± 8.9 |

At the documented alarm operating point (threshold 0.6): precision 91.1%,
recall 97.3%, false-alarm rate 6.8% on the subject-wise test split. INT8 inference
latency on desktop CPU: **22 ms** per 7-second window. Every number behind these
claims is in `results/eval_results.json`.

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
NOTICE / LICENSE / requirements.txt / requirements-dev.txt
```

## 📚 Data & licenses

Datasets are **linked, not re-hosted** (see `NOTICE` for each source and license):

- [donate-a-cry corpus](https://github.com/gveres/donateacry-corpus) — ODbL 1.0 / DbCL 1.0
- [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) — noise class
- complementary classes (laugh / noise / silence) from public sources listed in `NOTICE`

## 📖 Citation

If you use this model or code, please cite:

```bibtex
@software{hosseinii_tabar_2026_baby_cry_detector,
  author  = {Hosseini Tabar, Mahziar},
  title   = {Baby Cry Detector: a subject-wise evaluated CNN-BiLSTM cry detector with INT8 ONNX weights},
  year    = {2026},
  url     = {https://github.com/MahziarHT/baby-cry-detector}
}
```

The model architecture is based on DeepInfant (retrained from scratch on
donate-a-cry, not using its weights):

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
- [donate-a-cry corpus](https://github.com/gveres/donateacry-corpus) — cry classes
- [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) — noise class
- [Audio Spectrogram Transformer](https://github.com/YuanGongND/ast) (BSD-3-Clause) —
  research comparison model

> ⚠️ This project is a study/support tool and is **not a medical device**; it must not
> be used as the sole means of supervising an infant.
