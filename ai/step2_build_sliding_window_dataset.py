import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

# =====================================================
# STEP2: Build sliding-window dataset for sign spotting
# - Consistent with STEP4 inference (same flatten + normalization)
# - Default: use_face = False (D=170)
# - Sequence-level shoulder center/scale normalization (median)
# =====================================================

# -----------------------------
# CONFIG (override with CLI)
# -----------------------------
DEFAULT_KEYPOINT_ROOT = "./aidata/keypoints"
DEFAULT_WORD_TO_UNIT_PATH = "./aidata/word_to_unit.json"
DEFAULT_UNIT_TO_CLASS_ID_PATH = "./aidata/unit_to_class_id.json"
DEFAULT_OUT_DIR = "./aidata/dataset_output"

DEFAULT_WINDOW_SIZE = 64
DEFAULT_STRIDE = 16
DEFAULT_VALID_RATIO_START = 0.15
DEFAULT_VALID_RATIO_END = 0.85

# -----------------------------
# LANDMARK INDICES (must match inference)
# -----------------------------
POSE_UPPER_IDX = [0, 11, 12, 13, 14, 15, 16]  # 23개 중 유효한 인덱스만 (23, 24, 25, 26 제거)
HAND_IDX = list(range(21))
FACE_MIN_IDX = [61, 146, 91, 181, 84, 17, 33, 133, 362, 263, 70, 63, 300, 293, 1]

L_SHO, R_SHO = 11, 12
EPS = 1e-6


def _get_lm(landmarks, idx):
    if landmarks is None or idx >= len(landmarks):
        return None
    lm = landmarks[idx]
    return lm if isinstance(lm, dict) else None


def compute_shoulder_stats(frames):
    """Return (center_xyz, scale) using median across valid frames."""
    centers, scales = [], []
    for fr in frames:
        pose = fr.get("pose")
        l = _get_lm(pose, L_SHO)
        r = _get_lm(pose, R_SHO)
        if l is None or r is None:
            continue
        lx, ly, lz = l.get("x"), l.get("y"), l.get("z")
        rx, ry, rz = r.get("x"), r.get("y"), r.get("z")
        if None in (lx, ly, lz, rx, ry, rz):
            continue
        cx, cy, cz = (lx + rx) / 2.0, (ly + ry) / 2.0, (lz + rz) / 2.0
        sc = float(np.sqrt((lx - rx) ** 2 + (ly - ry) ** 2 + (lz - rz) ** 2))
        if sc < EPS:
            continue
        centers.append([cx, cy, cz])
        scales.append(sc)

    if not scales:
        # normalization disabled fallback
        return np.array([0.0, 0.0, 0.0], dtype=np.float32), 1.0

    center = np.median(np.array(centers, dtype=np.float32), axis=0)
    scale = float(np.median(np.array(scales, dtype=np.float32)))
    if scale < EPS:
        scale = 1.0
    return center, scale


def apply_center_scale(frames, center, scale, use_face=False):
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    inv = 1.0 / max(scale, EPS)

    def norm_list(lms):
        if lms is None:
            return
        for lm in lms:
            if not isinstance(lm, dict):
                continue
            if "x" in lm: lm["x"] = (lm["x"] - cx) * inv
            if "y" in lm: lm["y"] = (lm["y"] - cy) * inv
            if "z" in lm: lm["z"] = (lm["z"] - cz) * inv

    for fr in frames:
        norm_list(fr.get("pose"))
        norm_list(fr.get("left_hand"))
        norm_list(fr.get("right_hand"))
        if use_face:
            norm_list(fr.get("face"))


def flatten_frame(frame, use_face=False):
    """Fixed-dim vector. If use_face=False => D=154 (28+63+63), True => D=199 (28+63+63+45)."""
    vec = []

    def parse(landmarks, indices, use_visibility=False):
        if landmarks is None:
            landmarks = []
        for idx in indices:
            if idx < len(landmarks):
                lm = landmarks[idx]
                vec.extend([
                    float(lm.get("x", 0.0)),
                    float(lm.get("y", 0.0)),
                    float(lm.get("z", 0.0)),
                ])
                if use_visibility:
                    vec.append(float(lm.get("visibility", 0.0)))
            else:
                vec.extend([0.0, 0.0, 0.0])
                if use_visibility:
                    vec.append(0.0)

    parse(frame.get("pose"), POSE_UPPER_IDX, use_visibility=True)  # 7 * 4 = 28
    parse(frame.get("left_hand"), HAND_IDX, use_visibility=False)  # 21 * 3 = 63
    parse(frame.get("right_hand"), HAND_IDX, use_visibility=False) # 21 * 3 = 63
    if use_face:
        parse(frame.get("face"), FACE_MIN_IDX, use_visibility=False) # 15 * 3 = 45

    return np.array(vec, dtype=np.float32)


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_unit_to_class(path):
    raw = _load_json(path)
    # values may come as strings
    out = {}
    for k, v in raw.items():
        out[k] = int(v)
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoint_root", default=DEFAULT_KEYPOINT_ROOT)
    ap.add_argument("--word_to_unit", default=DEFAULT_WORD_TO_UNIT_PATH)
    ap.add_argument("--unit_to_class", default=DEFAULT_UNIT_TO_CLASS_ID_PATH)
    ap.add_argument("--out_dir", default=DEFAULT_OUT_DIR)

    ap.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    ap.add_argument("--valid_ratio_start", type=float, default=DEFAULT_VALID_RATIO_START)
    ap.add_argument("--valid_ratio_end", type=float, default=DEFAULT_VALID_RATIO_END)

    ap.add_argument("--use_face", action="store_true", help="If set, include face subset (D=215). Default off (D=170).")

    args = ap.parse_args()

    # sanity
    if not (0.0 <= args.valid_ratio_start < args.valid_ratio_end <= 1.0):
        print("[ERROR] valid_ratio_start/end must satisfy 0<=start<end<=1")
        sys.exit(1)

    word_to_unit = _load_json(args.word_to_unit)
    unit_to_class = _load_unit_to_class(args.unit_to_class)

    if "NONE" not in unit_to_class:
        print("[ERROR] unit_to_class_id.json must contain 'NONE'")
        sys.exit(1)
    none_class_id = unit_to_class["NONE"]

    keypoint_dirs = sorted(Path(args.keypoint_root).glob("keypoints_data_part_*"))

    if not keypoint_dirs:
        print("[ERROR] keypoints_data_part_* not found under", args.keypoint_root)
        sys.exit(1)

    X, y, meta = [], [], []

    n_used_files = 0
    skipped_short = 0
    skipped_missing_map = 0

    for part_dir in keypoint_dirs:
        for json_path in part_dir.glob("*.json"):
            word = json_path.stem
            if word not in word_to_unit:
                skipped_missing_map += 1
                continue

            sign_unit = word_to_unit[word]
            if sign_unit not in unit_to_class:
                skipped_missing_map += 1
                continue

            class_id = unit_to_class[sign_unit]

            data = _load_json(json_path)
            frames = data.get("data", [])
            if not isinstance(frames, list) or len(frames) < args.window_size:
                skipped_short += 1
                continue

            # ======== IMPORTANT ========
            # Sequence-level normalization (median shoulder center/scale)
            center, scale = compute_shoulder_stats(frames)
            apply_center_scale(frames, center, scale, use_face=args.use_face)
            # ===========================

            seq = np.stack([flatten_frame(fr, use_face=args.use_face) for fr in frames], axis=0)  # (T, D)
            T = seq.shape[0]

            valid_start = int(args.valid_ratio_start * T)
            valid_end = int(args.valid_ratio_end * T)

            for start in range(0, T - args.window_size + 1, args.stride):
                end = start + args.window_size
                window = seq[start:end]

                if start >= valid_start and end <= valid_end:
                    label = class_id
                    label_type = "SIGN_UNIT"
                else:
                    label = none_class_id
                    label_type = "NONE"

                X.append(window)
                y.append(label)
                meta.append({
                    "word": word,
                    "sign_unit": sign_unit,
                    "class_id": int(label),
                    "label_type": label_type,
                    "frame_start": int(start),
                    "frame_end": int(end),
                    "center_xyz": [float(center[0]), float(center[1]), float(center[2])],
                    "scale": float(scale),
                    "source": str(json_path)
                })

            n_used_files += 1

    if not X:
        print("[ERROR] No samples produced. Check mappings and keypoint_root.")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = np.stack(X, axis=0).astype(np.float32)   # (N, W, D)
    y = np.array(y, dtype=np.int64)

    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    config = {
        "window_size": args.window_size,
        "stride": args.stride,
        "valid_ratio_start": args.valid_ratio_start,
        "valid_ratio_end": args.valid_ratio_end,
        "use_face": bool(args.use_face),
        "feature_dim": int(X.shape[-1]),
        "normalization": "median_shoulder_center_scale",
        "keypoint_root": args.keypoint_root,
        "n_used_files": int(n_used_files),
        "skipped_short": int(skipped_short),
        "skipped_missing_map": int(skipped_missing_map),
        "num_classes_in_mapping": int(len(unit_to_class)),
    }
    with open(out_dir / "dataset_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("===== STEP 2 COMPLETED =====")
    print(f"Samples           : {len(X)}")
    print(f"Used json files    : {n_used_files}")
    print(f"Skipped short      : {skipped_short}")
    print(f"Skipped unmapped   : {skipped_missing_map}")
    print(f"Window size        : {args.window_size}")
    print(f"Stride             : {args.stride}")
    print(f"Use face           : {args.use_face}")
    print(f"Feature dim (D)    : {X.shape[-1]}")
    print(f"Classes (mapping)  : {len(unit_to_class)}")
    print(f"Saved to           : {out_dir}")


if __name__ == "__main__":
    main()
