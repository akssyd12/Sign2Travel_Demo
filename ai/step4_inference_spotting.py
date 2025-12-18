import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn


# =====================================================
# STEP4: Inference (real-time style spotting)
# - Loads keypoints JSON (from MP4) and runs sliding-window prediction
# - SAME normalization + flatten as STEP2
# - Auto in_dim from checkpoint
# =====================================================

POSE_UPPER_IDX = [0, 11, 12, 13, 14, 15, 16]  # 23개 중 유효한 인덱스만 (23, 24, 25, 26 제거)
HAND_IDX = list(range(21))
FACE_MIN_IDX = [61, 146, 91, 181, 84, 17, 33, 133, 362, 263, 70, 63, 300, 293, 1]
L_SHO, R_SHO = 11, 12
EPS = 1e-6


class SpottingCNN(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, D, W)
        x = self.net(x).squeeze(-1)
        return self.fc(x)


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_lm(landmarks, idx):
    if landmarks is None or idx >= len(landmarks):
        return None
    lm = landmarks[idx]
    return lm if isinstance(lm, dict) else None


def compute_shoulder_stats(frames):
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


def build_unit_to_words(word_to_unit):
    unit_to_words = defaultdict(list)
    for w, u in word_to_unit.items():
        unit_to_words[u].append(w)
    for u in unit_to_words:
        unit_to_words[u] = sorted(unit_to_words[u])
    return unit_to_words


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoint_json", default="/home/t25331/v0.5src/ai/aidata/output_keypoints.json", help="input keypoints json path")
    # ap.add_argument("--keypoint_json", default="/home/t25331/v0.5src/ai/aidata/keypoints/keypoints_data_part_2/안녕하세요.json", help="input keypoints json path")
    ap.add_argument("--model_path", default="./aidata/spotting_cnn.pth")
    ap.add_argument("--word_to_unit", default="./aidata/word_to_unit.json")
    ap.add_argument("--unit_to_class", default="./aidata/unit_to_class_id.json")

    ap.add_argument("--window_size", type=int, default=64)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--conf_th", type=float, default=0.60, help="confidence threshold (lowered from 0.70 for better recall)")
    ap.add_argument("--min_run", type=int, default=1, help="min consecutive windows to accept a unit (lowered from 2 for better recall)")
    ap.add_argument("--cooldown", type=int, default=2, help="windows to skip after emitting a token")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--print_debug", action="store_true")
    ap.add_argument("--topk", type=int, default=1, help="if debug, print topk classes")
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}") if torch.cuda.device_count() > args.gpu else torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    word_to_unit = _load_json(args.word_to_unit)
    unit_to_words = build_unit_to_words(word_to_unit)

    unit_to_class_raw = _load_json(args.unit_to_class)
    unit_to_class = {k: int(v) for k, v in unit_to_class_raw.items()}
    class_to_unit = {v: k for k, v in unit_to_class.items()}
    none_cls = unit_to_class.get("NONE", 0)

    ckpt = torch.load(args.model_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
        in_dim = int(ckpt.get("in_dim", 154))  # 기본값: 154 (28+63+63, face 없음)
        num_classes = int(ckpt.get("num_classes", max(class_to_unit.keys()) + 1))
    else:
        state = ckpt
        w0 = next(iter(state.values()))
        in_dim = int(w0.shape[1]) if hasattr(w0, "shape") and len(w0.shape) >= 2 else 154
        num_classes = max(class_to_unit.keys()) + 1

    use_face = (in_dim == 199)  # face 포함 시: 199 (28+63+63+45)

    model = SpottingCNN(in_dim=in_dim, num_classes=num_classes).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    data = _load_json(args.keypoint_json)
    frames = data.get("data", [])
    if not isinstance(frames, list) or len(frames) < args.window_size:
        print("===== STEP 4 RESULT =====")
        print("SIGN_UNIT: []")
        print("WORDS: []")
        print("WORDS_ALL: []")
        print(f"[INFO] too short frames={len(frames)} | window={args.window_size}")
        return

    # IMPORTANT: same normalization as step2
    center, scale = compute_shoulder_stats(frames)
    apply_center_scale(frames, center, scale, use_face=use_face)

    seq = np.stack([flatten_frame(fr, use_face=use_face) for fr in frames], axis=0)  # (T, D)
    T, D = seq.shape
    if D != in_dim:
        raise RuntimeError(f"Feature dim mismatch: got D={D}, expected in_dim={in_dim}. Check use_face setting.")

    emitted_units = []
    run_unit = None
    run_len = 0
    cooldown = 0
    
    # 통계 정보 수집
    total_windows = 0
    none_count = 0
    low_conf_count = 0
    valid_count = 0
    max_conf = 0.0
    max_conf_unit = None

    for start in range(0, T - args.window_size + 1, args.stride):
        end = start + args.window_size
        window = seq[start:end]
        total_windows += 1

        x = torch.from_numpy(window[None, ...]).float().to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)
            conf, cls = torch.max(probs, dim=0)

        conf_v = float(conf.item())
        cls_v = int(cls.item())
        unit = "NONE" if cls_v == none_cls else class_to_unit.get(cls_v, f"CLASS_{cls_v}")
        
        # 통계 업데이트
        if conf_v > max_conf:
            max_conf = conf_v
            max_conf_unit = unit

        if args.print_debug:
            if args.topk > 1:
                topv, topi = torch.topk(probs, k=min(args.topk, probs.numel()))
                top_list = [(float(v.item()), ("NONE" if int(i.item()) == none_cls else class_to_unit.get(int(i.item()), f"CLASS_{int(i.item())}")))
                            for v, i in zip(topv, topi)]
                print(f"[DEBUG] {start:04d}-{end:04d} top{len(top_list)}={top_list}")
            else:
                print(f"[DEBUG] conf={conf_v:.4f}, pred={unit} ({start:04d}-{end:04d})")

        if cooldown > 0:
            cooldown -= 1
            continue

        if cls_v == none_cls:
            none_count += 1
            run_unit, run_len = None, 0
            continue
            
        if conf_v < args.conf_th:
            low_conf_count += 1
            run_unit, run_len = None, 0
            continue

        valid_count += 1
        if unit == run_unit:
            run_len += 1
        else:
            run_unit, run_len = unit, 1

        if run_len >= args.min_run:
            emitted_units.append(unit)
            cooldown = args.cooldown
            run_unit, run_len = None, 0

    collapsed = []
    for u in emitted_units:
        if not collapsed or collapsed[-1] != u:
            collapsed.append(u)

    units = collapsed
    words = [unit_to_words.get(u, [u])[0] for u in units]
    words_all = [unit_to_words.get(u, [u]) for u in units]

    print("===== STEP 4 RESULT =====")
    print("SIGN_UNIT:", units)
    print("WORDS:", words)
    print("WORDS_ALL:", words_all)
    print(f"[INFO] use_face={use_face} | in_dim={in_dim} | device={device} | center={center.tolist()} | scale={scale:.6f}")
    print(f"\n[STATS] Total windows: {total_windows}")
    print(f"        - NONE predictions: {none_count} ({none_count/max(total_windows,1)*100:.1f}%)")
    print(f"        - Low confidence (<{args.conf_th}): {low_conf_count} ({low_conf_count/max(total_windows,1)*100:.1f}%)")
    print(f"        - Valid predictions: {valid_count} ({valid_count/max(total_windows,1)*100:.1f}%)")
    print(f"        - Max confidence: {max_conf:.4f} (unit: {max_conf_unit})")
    if len(units) == 0:
        print(f"\n[WARNING] No units emitted. Possible reasons:")
        print(f"          1. All windows predicted as NONE")
        print(f"          2. All confidences < {args.conf_th}")
        print(f"          3. No consecutive {args.min_run} windows with same unit")
        print(f"          Try: --conf_th 0.5 --min_run 1 --print_debug")


if __name__ == "__main__":
    main()
