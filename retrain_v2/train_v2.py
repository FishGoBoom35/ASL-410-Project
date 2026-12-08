"""Retrain the v2 ASL model.

Run from the repo root (with .venv activated):
    python retrain_v2/train_v2.py "/path/to/ASL Data Collection"

Folder layout expected:  <data>/ASL_<NAME>/<Word>/<clip>.mp4|.mov
Steps:
  1. Run MediaPipe on each video once and cache the hand landmarks in retrain_v2/landmarks/
     (already-cached clips are skipped, so adding new videos only processes the new ones).
  2. Test: train on all signers but one, test on the one left out (repeat for each signer).
  3. Calibrate the confidence scores from that test.
  4. Train on everything (plus mirrored copies) and save final_model_v2/asl_extratrees_v2.joblib
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend_live"))
import preprocessing_v2 as v2  # noqa: E402

LANDMARKER = ROOT / "models" / "hand_landmarker.task"
CACHE = ROOT / "retrain_v2" / "landmarks"
OUT = ROOT / "final_model_v2" / "asl_extratrees_v2.joblib"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def make_model():
    return ExtraTreesClassifier(n_estimators=500, n_jobs=-1, random_state=42)


def cache_landmarks(data_dir):
    CACHE.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in Path(data_dir).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    print(f"Found {len(videos)} videos")
    for i, path in enumerate(videos, 1):
        signer = path.parent.parent.name.replace("ASL_", "")
        word = path.parent.name.strip().lower()
        dest = CACHE / f"{signer}__{word}__{path.stem}.npz"
        if dest.exists():
            continue
        d = v2.extract_hands(path, LANDMARKER)
        np.savez_compressed(dest, frames=d["frames"], hand_idx=d["hand_idx"], label=d["label"],
                            score=d["score"], xyz=d["xyz"], n_frames=d["n_frames"])
        print(f"[{i}/{len(videos)}] {dest.stem}: {len(d['frames'])} hand detections")


def load():
    X, Xm, y, g = [], [], [], []
    for f in sorted(CACHE.glob("*.npz")):
        signer, word, _ = f.stem.split("__")
        d = dict(np.load(f))
        if len(d["frames"]) == 0:
            print("skipped (no hands):", f.stem)
            continue
        X.append(v2.features(d)); Xm.append(v2.features(d, mirror=True)); y.append(word); g.append(signer)
    return np.array(X), np.array(Xm), np.array(y), np.array(g)


def main(data_dir=None):
    if data_dir:
        cache_landmarks(data_dir)
    X, Xm, y, g = load()
    classes = np.unique(y)
    print(f"{len(y)} clips, {len(classes)} words, signers: {sorted(set(map(str, g)))}")

    # Leave one signer out
    P = np.zeros((len(y), len(classes)))
    for s in np.unique(g):
        tr, te = g != s, g == s
        m = make_model().fit(np.vstack([X[tr], Xm[tr]]), np.concatenate([y[tr], y[tr]]))
        P[te] = (m.predict_proba(X[te]) + m.predict_proba(Xm[te])) / 2
        print(f"  tested on {s}: accuracy {(classes[P[te].argmax(1)] == y[te]).mean():.2f}")

    # Calibrate: find the temperature that makes confidence match how often it's right
    idx = np.searchsorted(classes, y)

    def sharpen(P, T):
        Q = np.clip(P, 1e-6, 1) ** (1 / T)
        return Q / Q.sum(1, keepdims=True)

    T = minimize_scalar(lambda T: -np.log(sharpen(P, T)[np.arange(len(y)), idx]).mean(),
                        bounds=(0.05, 2), method="bounded").x
    Q = sharpen(P, T)
    ok, conf = classes[Q.argmax(1)] == y, Q.max(1)
    print(f"New-signer accuracy {ok.mean():.2f}, temperature {T:.3f}")
    for t in (0.5, 0.6, 0.7):
        print(f"  cutoff {t}: accepts {(conf >= t).mean():.2f} of signs, {ok[conf >= t].mean():.2f} right")

    model = make_model().fit(np.vstack([X, Xm]), np.concatenate([y, y]))
    OUT.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "classes": [str(c) for c in model.classes_], "temperature": float(T),
                 "pipeline": "preprocessing_v2", "n_segments": v2.N_SEGMENTS, "n_features": X.shape[1],
                 "sklearn_version": sklearn.__version__}, OUT, compress=3)
    print("Saved", OUT)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
