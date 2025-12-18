import json
import numpy as np
import argparse
from pathlib import Path

POSE_UPPER_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26]
HAND_IDX = list(range(21))

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

def load_frames(p):
    with open(p, "r", encoding="utf-8") as f:
        j = json.load(f)
    return j.get("data", [])

def get_lm(landmarks, idx):
    if landmarks is None:
        return None
    if idx < len(landmarks):
        return landmarks[idx]
    return None

def flatten_no_face(frame):
    vec = []

    def parse(landmarks, indices, use_visibility=False):
        nonlocal vec
        if landmarks is None:
            landmarks = []
        for idx in indices:
            if idx < len(landmarks):
                lm = landmarks[idx]
                vec.extend([float(lm.get("x", 0.0)), float(lm.get("y", 0.0)), float(lm.get("z", 0.0))])
                if use_visibility:
                    vec.append(float(lm.get("visibility", 0.0)))
            else:
                vec.extend([0.0, 0.0, 0.0])
                if use_visibility:
                    vec.append(0.0)

    parse(frame.get("pose"), POSE_UPPER_IDX, use_visibility=True)  # 11*4=44
    parse(frame.get("left_hand"), HAND_IDX, use_visibility=False)  # 21*3=63
    parse(frame.get("right_hand"), HAND_IDX, use_visibility=False) # 21*3=63
    return np.array(vec, dtype=np.float32)  # D=170

def shoulder_scale(frame):
    pose = frame.get("pose")
    l = get_lm(pose, LEFT_SHOULDER)
    r = get_lm(pose, RIGHT_SHOULDER)
    if l is None or r is None:
        return None
    dx = float(l.get("x", 0.0)) - float(r.get("x", 0.0))
    dy = float(l.get("y", 0.0)) - float(r.get("y", 0.0))
    dz = float(l.get("z", 0.0)) - float(r.get("z", 0.0))
    return float(np.sqrt(dx*dx + dy*dy + dz*dz))

def hand_mean_x(frame, which="left_hand"):
    hand = frame.get(which)
    if not hand or len(hand) == 0:
        return None
    xs = [float(pt.get("x", 0.0)) for pt in hand if isinstance(pt, dict)]
    if len(xs) == 0:
        return None
    return float(np.mean(xs))

def zero_ratio(vec, eps=1e-12):
    return float(np.mean(np.abs(vec) < eps))

def summarize(name, frames, max_frames=None):
    if max_frames is not None:
        frames = frames[:max_frames]

    if len(frames) == 0:
        print(f"[{name}] No frames.")
        return

    feats = []
    zratios = []
    scales = []
    lx = []
    rx = []

    for fr in frames:
        v = flatten_no_face(fr)
        feats.append(v)
        zratios.append(zero_ratio(v))
        s = shoulder_scale(fr)
        if s is not None:
            scales.append(s)
        l = hand_mean_x(fr, "left_hand")
        r = hand_mean_x(fr, "right_hand")
        if l is not None:
            lx.append(l)
        if r is not None:
            rx.append(r)

    feats = np.stack(feats, axis=0)  # (T, D)

    print(f"\n===== [{name}] =====")
    print(f"Frames: {len(frames)} | D: {feats.shape[1]}")
    print(f"Feature mean/std: mean={feats.mean():.6f}, std={feats.std():.6f}")
    print(f"Zero ratio (avg): {np.mean(zratios):.4f}  (higher => landmark 누락/0패딩 많음)")

    if len(scales) > 0:
        print(f"Shoulder scale: mean={np.mean(scales):.6f}, std={np.std(scales):.6f}, min={np.min(scales):.6f}, max={np.max(scales):.6f}")
    else:
        print("Shoulder scale: (no valid frames)")

    if len(lx) > 0 and len(rx) > 0:
        print(f"Hand mean x: left={np.mean(lx):.4f}, right={np.mean(rx):.4f}")
        # left가 항상 right보다 작아야 “일반적인 좌표계”에 가까움(항상은 아니지만 강한 힌트)
        if np.mean(lx) > np.mean(rx):
            print("!! Suspect LEFT/RIGHT swapped or mirrored (left_mean_x > right_mean_x)")
    else:
        print("Hand mean x: insufficient hand frames")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="reference json (training-style), e.g. aidata/keypoints/.../안녕하세요.json")
    ap.add_argument("--b", required=True, help="target json (your recorded), e.g. output_keypoints.json")
    ap.add_argument("--max_frames", type=int, default=None)
    args = ap.parse_args()

    A = load_frames(args.a)
    B = load_frames(args.b)

    summarize("A(reference)", A, args.max_frames)
    summarize("B(recorded)", B, args.max_frames)

if __name__ == "__main__":
    main()
