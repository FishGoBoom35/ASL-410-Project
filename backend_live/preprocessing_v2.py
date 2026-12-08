"""Version 2 of the ASL feature pipeline (used for training AND by backend_live).

Changes from preprocessing.py:
  * Hands go into fixed slots by MediaPipe's Left/Right label, not detection order,
    so "hand 0" means the same hand in every frame and every clip.
  * Movement features: 5 snapshots from the start to the end of the sign (these replace
    the old mean/std/min/max summary, which lost the order of the movement), the wrist
    path over time and hand speed, so the model can tell an upward motion from a downward one.
  * Distance between the two hands.
  * mirror=True flips a clip left<->right (used to add mirrored training copies,
    so the model works whether or not a camera mirrors the picture).
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

N_LANDMARKS = 21
N_FRAMES = 30          # every clip is resampled to this many frames
N_SEGMENTS = 5         # snapshots from start to end
N_PATH = 10            # points along the wrist path
MIN_PRESENT = 0.3      # a hand seen in fewer frames than this is treated as unused
SLOT = {"Left": 0, "Right": 1}


# ---------------------------------------------------------------- extraction
def extract_hands(video_path, model_path="models/hand_landmarker.task"):
    """Run MediaPipe on a video. Returns a dict of arrays, one row per detected hand:
    frames, hand_idx, label ('Left'/'Right'), score, xyz (N, 21, 3), n_frames."""
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = video.get(cv2.CAP_PROP_FPS)
    if not fps or fps > 240:  # webm from browsers often reports nonsense fps
        fps = 30
    frames, slots, labels, scores, xyz = [], [], [], [], []
    n = 0
    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as det:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = det.detect_for_video(img, int(n * 1000 / fps))
            for i, hand in enumerate(res.hand_landmarks):
                cat = res.handedness[i][0]
                frames.append(n)
                slots.append(i)
                labels.append(cat.category_name)
                scores.append(cat.score)
                xyz.append([(p.x, p.y, p.z) for p in hand])
            n += 1
    video.release()
    return {
        "frames": np.array(frames, dtype=np.int32),
        "hand_idx": np.array(slots, dtype=np.int8),
        "label": np.array(labels),
        "score": np.array(scores, dtype=np.float32),
        "xyz": np.array(xyz, dtype=np.float32).reshape(-1, N_LANDMARKS, 3),
        "n_frames": n,
    }


# ------------------------------------------------------------------ cleaning
def to_slots(d, mirror=False):
    """Detections -> (T, 2, 21, 3) array with slot 0 = 'Left', slot 1 = 'Right'.
    NaN where a hand wasn't seen. Frames before the first / after the last detection
    are dropped. mirror=True flips the clip horizontally (x -> 1-x, Left <-> Right)."""
    frames, labels, xyz = d["frames"], d["label"], d["xyz"].astype(float)
    if len(frames) == 0:
        raise ValueError("No hands detected in this clip.")

    first, last = frames.min(), frames.max()
    arr = np.full((last - first + 1, 2, N_LANDMARKS, 3), np.nan)
    for f in np.unique(frames):
        idx = np.where(frames == f)[0][:2]
        slots = [SLOT.get(str(labels[i]), 0) for i in idx]
        if len(idx) == 2 and slots[0] == slots[1]:
            # Both hands got the same label: the one further left in the image is 'Left'
            order = np.argsort([xyz[i, 0, 0] for i in idx])
            slots = [0, 1] if order[0] == 0 else [1, 0]
        for i, s in zip(idx, slots):
            arr[f - first, s] = xyz[i]

    if mirror:
        arr[..., 0] = 1.0 - arr[..., 0]
        arr = arr[:, ::-1].copy()  # a mirrored left hand looks like a right hand
    return arr


def fill_gaps(arr):
    """Interpolate short gaps; a hand seen in < MIN_PRESENT of frames is zeroed.
    Returns (filled array, presence fraction per slot)."""
    out = arr.copy()
    t = np.arange(len(out))
    present_frac = np.zeros(2)
    for h in range(2):
        present = ~np.isnan(out[:, h, 0, 0])
        present_frac[h] = present.mean()
        if present_frac[h] < MIN_PRESENT:
            out[:, h] = 0.0
            continue
        flat = out[:, h].reshape(len(out), -1)
        for c in range(flat.shape[1]):
            flat[:, c] = np.interp(t, t[present], flat[present, c])
        out[:, h] = flat.reshape(len(out), N_LANDMARKS, 3)
    return out, present_frac


def per_frame(arr, present_frac):
    """(T, 2, 21, 3) -> (T, F): hand shape relative to wrist (scaled by hand size),
    wrist position, and the vector between the two wrists."""
    T = len(arr)
    rel = arr - arr[:, :, 0:1, :]
    size = np.linalg.norm(arr[:, :, 9, :2] - arr[:, :, 0, :2], axis=-1)
    size = np.where(size > 1e-6, size, 1.0)
    rel = rel / size[:, :, None, None]
    wrist = arr[:, :, 0, :2]
    both = present_frac.min() >= MIN_PRESENT
    between = (wrist[:, 1] - wrist[:, 0]) if both else np.zeros((T, 2))
    return np.concatenate([rel.reshape(T, -1), wrist.reshape(T, -1), between], axis=1)


def resample(seq, n):
    if len(seq) == 1:
        return np.repeat(seq, n, axis=0)
    old, new = np.linspace(0, 1, len(seq)), np.linspace(0, 1, n)
    return np.stack([np.interp(new, old, seq[:, i]) for i in range(seq.shape[1])], axis=1)


# ------------------------------------------------------------------ features
def features(d, mirror=False):
    """One clip's detections -> 1-D feature vector."""
    arr, present_frac = fill_gaps(to_slots(d, mirror=mirror))
    seq = resample(per_frame(arr, present_frac), N_FRAMES)            # (30, F)

    # Average of each feature over 5 stretches of the sign (start ... end). In testing this
    # beat the old mean/std/min/max summary, which loses the order of the movement.
    segments = np.concatenate([s.mean(0) for s in np.array_split(seq, N_SEGMENTS)])

    wrist = resample(arr[:, :, 0, :2].reshape(len(arr), -1), N_PATH)  # (10, 4)
    path = (wrist - wrist[0]).ravel()                                 # movement from the start
    step = np.diff(resample(arr[:, :, 0, :2].reshape(len(arr), -1), N_FRAMES), axis=0)
    speed = np.concatenate([np.abs(step).mean(0), np.abs(step).max(0)])
    net = wrist[-1] - wrist[0]

    return np.concatenate([segments, path, speed, net, present_frac]).astype(np.float32)


def video_features(video_path, model_path="models/hand_landmarker.task"):
    """For the backend: video file -> dict with the clip's features, the mirrored clip's
    features, hands detected and frames. Returns None if no hands were seen."""
    d = extract_hands(video_path, model_path)
    if len(d["frames"]) == 0:
        return None
    return {
        "features": features(d),
        "mirrored": features(d, mirror=True),
        "hands_detected": int(d["hand_idx"].max()) + 1,
        "frames": int(d["n_frames"]),
    }


def predict_proba(bundle, info):
    """Average the model's guess for the clip and its mirror image (so a mirrored webcam
    doesn't matter), then apply the calibration so confidence ~ chance of being right."""
    model = bundle["model"]
    p = (model.predict_proba(info["features"][None])[0] + model.predict_proba(info["mirrored"][None])[0]) / 2
    q = np.clip(p, 1e-6, 1) ** (1 / bundle["temperature"])
    return q / q.sum()
