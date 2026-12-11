#!/usr/bin/env python3
"""Re-evaluate the released ONNX model on a folder tree of wav files:
data_dir/<class_name>/*.wav"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--weights", choices=["fp32", "int8"], default="int8")
    ap.add_argument("--max-files", type=int, default=400)
    a = ap.parse_args()

    pc = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
    labels = pc["class_names"]
    cry_idx = pc.get("cry_column_index", 0)
    import librosa
    import onnxruntime as ort
    w = "model_int8.onnx" if a.weights == "int8" else "model_fp32.onnx"
    sess = ort.InferenceSession(str(HERE / w), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    files = sorted(Path(a.data_dir).glob("**/*.wav"))[:a.max_files]
    tp = fp = tn = fn = 0
    for p in files:
        y, _ = librosa.load(str(p), sr=pc.get("sr", 16000), mono=True)
        want = int(pc.get("sr", 16000) * pc.get("dur", 7.0))
        if len(y) < want:
            y = np.pad(y, (0, want - len(y)))
        m = mel_librosa(y[:want], pc)
        x = m[None, None] if m.ndim == 2 else m[None]
        logits = sess.run(None, {inp: x.astype(np.float32)})[0][0]
        pred_cry = int(np.argmax(logits)) == cry_idx
        true_cry = p.parent.name not in ("noise", "silence", "laugh")
        if pred_cry and true_cry:
            tp += 1
        elif pred_cry:
            fp += 1
        elif true_cry:
            fn += 1
        else:
            tn += 1
    n = max(1, tp + fp + tn + fn)
    print(f"n={n} acc={(tp+tn)/n:.4f} cry_recall={tp/max(1,tp+fn):.4f} "
          f"cry_precision={tp/max(1,tp+fp):.4f} noncry_recall={tn/max(1,tn+fp):.4f}")


if __name__ == "__main__":
    main()
