#!/usr/bin/env python3
"""Cry / non-cry inference with the ONNX weights (fp32 or INT8).

Usage:
    python infer_onnx.py path/to/audio.wav
    python infer_onnx.py path/to/audio.wav --weights int8 --threshold 0.50
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_audio(path, sr):
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y


def mel_librosa(y, pc):
    import librosa
    mp = dict(pc.get("mel_params") or {})
    for k, dflt in (("n_fft", 1024), ("hop_length", 256), ("n_mels", 80),
                    ("fmin", 20.0), ("fmax", None), ("log", "ln"),
                    ("htk", False), ("std", False)):
        if mp.get(k) is None:
            mp[k] = pc.get(k, dflt)
    m = librosa.feature.melspectrogram(
        y=y, sr=int(pc.get("sr", 16000)), n_fft=int(mp["n_fft"]),
        hop_length=int(mp["hop_length"]), n_mels=int(mp["n_mels"]),
        fmin=float(mp["fmin"]), fmax=(float(mp["fmax"]) if mp.get("fmax") else None),
        power=2.0, htk=bool(mp["htk"]))
    if mp["log"] == "log10":
        m = np.log10(m + 1e-6)
    elif mp["log"] == "db":
        m = librosa.power_to_db(m, ref=np.max)
    else:
        m = np.log(m + 1e-6)
    if bool(mp.get("std")):
        m = (m - m.mean()) / (m.std() + 1e-8)
    return m.astype(np.float32)


def build_mel_fn(pc):
    if pc.get("mel_source_fn") and (HERE / "mel_source.py").exists():
        try:
            sys.path.insert(0, str(HERE))
            mod = __import__("mel_source")
            fn = getattr(mod, pc["mel_source_fn"])
            mode = pc.get("mel_mode", "wave")
            if mode == "wave_sr":
                return lambda y: np.asarray(fn(y, pc["sr"]), dtype=np.float32)
            return lambda y: np.asarray(fn(y), dtype=np.float32)
        except Exception as e:
            print("[warn] mel_source.py unusable (%s); librosa fallback" % e, file=sys.stderr)
    return lambda y: mel_librosa(y, pc)


def windows(y, dur_s, hop_s, sr):
    want = int(sr * dur_s)
    hop = int(sr * hop_s)
    if len(y) <= want:
        yield np.pad(y, (0, max(0, want - len(y))))
        return
    for i in range(0, len(y) - want + 1, hop):
        yield y[i:i + want]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--weights", choices=["fp32", "int8"], default="int8")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--hop", type=float, default=3.5, help="window hop in seconds")
    a = ap.parse_args()

    pc = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
    labels = pc["class_names"]
    cry_idx = pc.get("cry_column_index", 1 if "cry" in labels and labels[1] == "cry" else 0)
    thr = a.threshold if a.threshold is not None else pc.get("alarm_threshold", 0.5)
    mel_fn = build_mel_fn(pc)

    import onnxruntime as ort
    w = "model_int8.onnx" if a.weights == "int8" else "model_fp32.onnx"
    sess = ort.InferenceSession(str(HERE / w), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    y = load_audio(a.audio, pc.get("sr", 16000))
    best = -1.0
    for i, win in enumerate(windows(y, pc.get("dur", 7.0), a.hop, pc.get("sr", 16000))):
        m = mel_fn(win)
        x = m[None, None] if m.ndim == 2 else m[None]
        logits = sess.run(None, {inp_name: x})[0][0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        p_cry = float(probs[cry_idx])
        print(f"window {i}: cry_prob={p_cry:.3f} -> {'CRY' if p_cry >= thr else 'non-cry'}")
        best = max(best, p_cry)
    alarm = best >= thr
    print(f"RESULT: max_cry_prob={best:.3f} threshold={thr} -> {'CRY ALARM' if alarm else 'no cry'}")
    sys.exit(1 if alarm else 0)


if __name__ == "__main__":
    main()
