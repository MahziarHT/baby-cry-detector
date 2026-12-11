#!/usr/bin/env python3
"""Optional microphone streaming demo (Ctrl+C to stop).
Requires: pip install sounddevice"""
import json
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PC = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))

try:
    import sounddevice as sd
except ImportError:
    raise SystemExit("pip install sounddevice  # then rerun")

import librosa
import onnxruntime as ort

SR = PC.get("sr", 16000)
DUR = PC.get("dur", 7.0)
HOP = 1.5
THR = PC.get("alarm_threshold", 0.5)
CRY = PC.get("cry_column_index", 0)

sess = ort.InferenceSession(str(HERE / "model_int8.onnx"), providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name


def mel(y):
    mp = dict(PC.get("mel_params") or {})
    for k, dflt in (("n_fft", 1024), ("hop_length", 256), ("n_mels", 80),
                    ("fmin", 20.0), ("fmax", None), ("log", "ln"),
                    ("htk", False), ("std", False)):
        if mp.get(k) is None:
            mp[k] = PC.get(k, dflt)
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=int(mp["n_fft"]),
                                       hop_length=int(mp["hop_length"]),
                                       n_mels=int(mp["n_mels"]),
                                       fmin=float(mp["fmin"]),
                                       fmax=(float(mp["fmax"]) if mp.get("fmax") else None),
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


buf = deque(maxlen=int(SR * DUR))
window = int(SR * HOP)


def callback(indata, frames, t, status):
    buf.extend(indata[:, 0])
    if len(buf) >= window:
        y = np.asarray(buf, dtype=np.float32)
        want = int(SR * DUR)
        if len(y) < want:
            y = np.pad(y, (0, want - len(y)))
        x = mel(y[:want])[None, None]
        logits = sess.run(None, {inp: x})[0][0]
        p = np.exp(logits - logits.max())
        p = p / p.sum()
        tag = "CRY ALARM" if p[CRY] >= THR else "ok"
        print(f"cry_prob={p[CRY]:.3f}  {tag}", flush=True)
        buf.clear()


print("listening... Ctrl+C to stop")
with sd.InputStream(samplerate=SR, channels=1, blocksize=window, callback=callback):
    while True:
        pass
