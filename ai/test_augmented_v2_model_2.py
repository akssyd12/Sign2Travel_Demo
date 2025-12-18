import os
import sys
import json
import cv2
import argparse
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from tqdm import tqdm

# ==========================================
# 1. 설정 및 상수
# ==========================================
MODEL_PATH = "best_model_augmented_v2.pth"
CLASSES_PATH = "aidata/dataset_augmented_v2/classes.npy"

SEQ_LEN = 150       # 학습 데이터 시퀀스 길이
INPUT_DIM = 228     # Face(78) + Pose(24) + Left(63) + Right(63)
HIDDEN_DIM = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 인덱스 정의 (train_augmented_v2.py와 동일)
LEFT_EYE_MIN = [33, 159, 145, 133]
RIGHT_EYE_MIN = [263, 386, 374, 362]
RIGHT_EYEBROW_MIN = [70, 63, 105]
LEFT_EYEBROW_MIN = [336, 296, 334]
NOSE_CENTER_MIN = [1, 0]
MOUTH_MIN = [61, 291, 13, 14, 78, 95, 88, 178, 87, 317]

FACE_MIN_IDX = sorted(list(set(
    LEFT_EYE_MIN + RIGHT_EYE_MIN +
    RIGHT_EYEBROW_MIN + LEFT_EYEBROW_MIN +
    NOSE_CENTER_MIN + MOUTH_MIN
)))  # 26개

POSE_UPPER_IDX = list(range(11, 17))  # 11~16 (6개)
HAND_ALL_IDX = list(range(21))

# ==========================================
# 2. 모델 정의 (train_augmented_v2.py와 동일)
# ==========================================
class SignLanguageBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, seq_len):
        super(SignLanguageBiLSTM, self).__init__()
        self.feature_extract = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(seq_len),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.lstm1 = nn.LSTM(input_size=512, hidden_size=256, num_layers=1, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(input_size=256 * 2, hidden_size=128, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        x = self.feature_extract(x)
        out, _ = self.lstm1(x)
        out, (hidden, cell) = self.lstm2(out)
        hidden_forward = hidden[-2, :, :]
        hidden_backward = hidden[-1, :, :]
        cat_hidden = torch.cat((hidden_forward, hidden_backward), dim=1)
        x = self.dropout(cat_hidden)
        x = self.fc(x)
        return x

# ==========================================
# 3. DataPipeline
# ==========================================
class DataPipeline:
    def __init__(self, hands_mode="zero", max_gap=5, min_hand_ratio=0.2):
        self.face_idx = FACE_MIN_IDX
        self.pose_idx = POSE_UPPER_IDX
        self.hand_idx = HAND_ALL_IDX

        self.hands_mode = hands_mode
        self.max_gap = max_gap
        self.min_hand_ratio = min_hand_ratio

    # ---------- helpers ----------
    def _pick_landmarks(self, frame_data: dict, keys):
        for k in keys:
            if k in frame_data and frame_data[k] is not None:
                return frame_data[k]
        return None

    def _build_index_map_if_possible(self, landmarks):
        if not isinstance(landmarks, list) or len(landmarks) == 0:
            return None
        if not isinstance(landmarks[0], dict):
            return None

        idx_keys = ["index", "idx", "id", "landmark_index", "lm_index"]
        index_map = {}
        hit = 0
        for pt in landmarks:
            if not isinstance(pt, dict):
                continue
            for ik in idx_keys:
                if ik in pt:
                    try:
                        ii = int(pt[ik])
                        index_map[ii] = pt
                        hit += 1
                        break
                    except:
                        pass

        if hit >= max(3, len(landmarks) // 2):
            return index_map
        return None

    def _get_coords(self, landmarks, idx):
        """
        다양한 포맷 지원:
        - dict: {"11": {...}} 또는 {11: {...}}
        - list: 풀 포맷(33/468/21)
        - list: index field 포함(list of dict with 'index')
        - pose 축약 포맷: len==23 이고 원본 pose 11~33만 저장된 경우 (idx>=11 -> idx-11로 매핑)
        """
        if not landmarks:
            return 0.0, 0.0, 0.0, 1.0

        pt = None

        if isinstance(landmarks, dict):
            pt = landmarks.get(str(idx)) or landmarks.get(idx)

        elif isinstance(landmarks, list):
            index_map = self._build_index_map_if_possible(landmarks)
            if index_map is not None:
                pt = index_map.get(idx)
            else:
                # ✅ 핵심: pose가 23개(11~33만 저장)인 경우 보정
                if len(landmarks) == 23 and idx >= 11:
                    mapped = idx - 11
                    if 0 <= mapped < len(landmarks):
                        pt = landmarks[mapped]
                else:
                    if idx < len(landmarks):
                        pt = landmarks[idx]

        if not pt:
            return 0.0, 0.0, 0.0, 1.0

        if isinstance(pt, dict):
            return (
                float(pt.get("x", 0.0)),
                float(pt.get("y", 0.0)),
                float(pt.get("z", 0.0)),
                float(pt.get("visibility", 1.0)),
            )

        if hasattr(pt, "x"):
            return pt.x, pt.y, pt.z, getattr(pt, "visibility", 1.0)

        return 0.0, 0.0, 0.0, 1.0

    # ---------- hands quality ----------
    @staticmethod
    def _hand_is_good(hand):
        if hand is None:
            return False
        if not isinstance(hand, list) or len(hand) == 0:
            return False
        for p in hand:
            if isinstance(p, dict) and (p.get("x", 0) != 0 or p.get("y", 0) != 0 or p.get("z", 0) != 0):
                return True
        return False

    @staticmethod
    def hand_missing_ratio(frames):
        l_miss = r_miss = 0
        for fr in frames:
            lh = fr.get("left_hand") or fr.get("left_hand_landmarks")
            rh = fr.get("right_hand") or fr.get("right_hand_landmarks")
            if not DataPipeline._hand_is_good(lh):
                l_miss += 1
            if not DataPipeline._hand_is_good(rh):
                r_miss += 1
        n = max(1, len(frames))
        return l_miss / n, r_miss / n

    # ---------- hands fill strategies ----------
    def _ensure_hand_key(self, fr, side, hand):
        # 표준 키로 강제 저장
        fr[side] = hand

    def forward_fill_hands(self, frames):
        last_l, last_r = None, None
        for fr in frames:
            lh = fr.get("left_hand") or fr.get("left_hand_landmarks")
            rh = fr.get("right_hand") or fr.get("right_hand_landmarks")

            if self._hand_is_good(lh):
                last_l = lh
            elif last_l is not None:
                self._ensure_hand_key(fr, "left_hand", last_l)

            if self._hand_is_good(rh):
                last_r = rh
            elif last_r is not None:
                self._ensure_hand_key(fr, "right_hand", last_r)

        return frames

    def copy_nearest_hands(self, frames):
        # 사실상 ffill과 유사하지만, 시작 구간은 backward fill도 같이 해줌
        frames = self.forward_fill_hands(frames)

        # backward fill
        next_l, next_r = None, None
        for fr in reversed(frames):
            lh = fr.get("left_hand") or fr.get("left_hand_landmarks")
            rh = fr.get("right_hand") or fr.get("right_hand_landmarks")

            if self._hand_is_good(lh):
                next_l = lh
            elif next_l is not None:
                self._ensure_hand_key(fr, "left_hand", next_l)

            if self._hand_is_good(rh):
                next_r = rh
            elif next_r is not None:
                self._ensure_hand_key(fr, "right_hand", next_r)

        return frames

    def wrist_fallback(self, frames):
        # 손이 없으면 pose wrist(15/16)로 hand[0]만 채우기
        for fr in frames:
            pose = fr.get("pose_landmarks") or fr.get("pose")
            # left
            lh = fr.get("left_hand") or fr.get("left_hand_landmarks")
            if not self._hand_is_good(lh):
                x, y, z, _ = self._get_coords(pose, 15)
                if x != 0.0 or y != 0.0 or z != 0.0:
                    hand = [{"x": x, "y": y, "z": z}] + [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(20)]
                    self._ensure_hand_key(fr, "left_hand", hand)

            # right
            rh = fr.get("right_hand") or fr.get("right_hand_landmarks")
            if not self._hand_is_good(rh):
                x, y, z, _ = self._get_coords(pose, 16)
                if x != 0.0 or y != 0.0 or z != 0.0:
                    hand = [{"x": x, "y": y, "z": z}] + [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(20)]
                    self._ensure_hand_key(fr, "right_hand", hand)

        return frames

    def interp_hands(self, frames):
        """
        ✅ 짧은 결측(max_gap 이하)만 선형 보간
        - 손이 거의 없는 영상은(유효비율 < min_hand_ratio) 보간 안 함 (가짜 신호 방지)
        """
        n = len(frames)
        if n == 0:
            return frames

        # 손 유효 비율 체크
        def hand_valid_ratio(side_key):
            good = 0
            for fr in frames:
                h = fr.get(side_key)
                if self._hand_is_good(h):
                    good += 1
            return good / n

        # side별 처리
        for side in ["left_hand", "right_hand"]:
            # 입력 키도 허용
            # 표준 키로 정리
            for fr in frames:
                if side not in fr:
                    alt = fr.get(side + "_landmarks")
                    if alt is not None:
                        fr[side] = alt

            ratio = hand_valid_ratio(side)
            if ratio < self.min_hand_ratio:
                # 손이 너무 없으면 보간 자체를 하지 않는다
                continue

            # 21개 포인트 각각 x,y,z 보간
            # 먼저 시계열 배열 만들기 (n,21,3) + mask(n)
            arr = np.zeros((n, 21, 3), dtype=np.float32)
            mask = np.zeros((n,), dtype=bool)

            for t, fr in enumerate(frames):
                h = fr.get(side)
                if self._hand_is_good(h) and len(h) >= 21:
                    mask[t] = True
                    for i in range(21):
                        p = h[i]
                        if isinstance(p, dict):
                            arr[t, i, 0] = float(p.get("x", 0.0))
                            arr[t, i, 1] = float(p.get("y", 0.0))
                            arr[t, i, 2] = float(p.get("z", 0.0))

            # 결측 구간 찾아서 max_gap 이하만 보간
            t = 0
            while t < n:
                if mask[t]:
                    t += 1
                    continue
                start = t
                while t < n and not mask[t]:
                    t += 1
                end = t - 1  # missing [start..end]
                gap = end - start + 1

                # 앞/뒤에 유효 프레임이 있어야 보간 가능
                left = start - 1
                right = end + 1
                if gap <= self.max_gap and left >= 0 and right < n and mask[left] and mask[right]:
                    # 선형 보간
                    for k in range(gap):
                        alpha = (k + 1) / (gap + 1)
                        arr[start + k] = (1 - alpha) * arr[left] + alpha * arr[right]
                        mask[start + k] = True

            # arr를 frames에 다시 반영
            for t, fr in enumerate(frames):
                if not mask[t]:
                    continue
                hand = [{"x": float(arr[t, i, 0]), "y": float(arr[t, i, 1]), "z": float(arr[t, i, 2])} for i in range(21)]
                fr[side] = hand

        return frames

    # ---------- parse frame ----------
    def parse_frame_data(self, frame_data):
        feats = []

        face_list = self._pick_landmarks(frame_data, ["face_landmarks", "face"])
        pose_list = self._pick_landmarks(frame_data, ["pose_landmarks", "pose"])
        left_list = self._pick_landmarks(frame_data, ["left_hand_landmarks", "left_hand", "leftHand"])
        right_list = self._pick_landmarks(frame_data, ["right_hand_landmarks", "right_hand", "rightHand"])

        # 손이 아예 없으면 None -> _get_coords에서 0 반환
        # (hands_mode에서 이미 frame 자체를 보정했을 수도 있음)

        # Face: 26*3=78
        for i in self.face_idx:
            x, y, z, _ = self._get_coords(face_list, i)
            feats.extend([x, y, z])

        # Pose: 6*4=24
        for i in self.pose_idx:
            x, y, z, vis = self._get_coords(pose_list, i)
            feats.extend([x, y, z, vis])

        # Left hand: 21*3=63
        for i in self.hand_idx:
            x, y, z, _ = self._get_coords(left_list, i)
            feats.extend([x, y, z])

        # Right hand: 21*3=63
        for i in self.hand_idx:
            x, y, z, _ = self._get_coords(right_list, i)
            feats.extend([x, y, z])

        vec = np.array(feats, dtype=np.float32)
        if len(vec) != 228:
            print(f"⚠️ 경고: 추출된 벡터 차원이 228이 아닙니다: {len(vec)}")
        return vec

    # ---------- normalize_sequence (원본 유지) ----------
    def normalize_sequence(self, x):
        T_origin = x.shape[0]

        if T_origin > SEQ_LEN:
            indices = np.linspace(0, T_origin - 1, SEQ_LEN, dtype=int)
            x = x[indices]
        elif T_origin < SEQ_LEN:
            pad = np.zeros((SEQ_LEN - T_origin, x.shape[1]), dtype=np.float32)
            x = np.vstack([x, pad])

        T, D = x.shape

        face_dim = 26 * 3  # 78
        pose_dim = 6 * 4   # 24
        pose_start = face_dim
        pose_coords_end = pose_start + 6 * 3

        pose_coords = x[:, pose_start:pose_coords_end].reshape(T, 6, 3)

        left_shoulder = pose_coords[:, 0, :]
        right_shoulder = pose_coords[:, 1, :]

        shoulder_valid = np.any(left_shoulder != 0, axis=1) & np.any(right_shoulder != 0, axis=1)

        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=1, keepdims=True)
        shoulder_width[shoulder_width == 0] = 1.0

        for t in range(T):
            if not shoulder_valid[t]:
                face_coords = x[t, :face_dim].reshape(-1, 3)
                mask = np.any(face_coords != 0, axis=1)
                if np.any(mask):
                    shoulder_center[t] = np.mean(face_coords[mask], axis=0)
                if t > 0:
                    shoulder_width[t] = shoulder_width[t - 1]
                else:
                    shoulder_width[t] = 1.0

        face_coords = x[:, :face_dim].reshape(T, 26, 3)
        face_centered = face_coords - shoulder_center[:, np.newaxis, :]
        face_norm = face_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)

        pose_centered = pose_coords - shoulder_center[:, np.newaxis, :]
        pose_norm = pose_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)
        pose_visibility = x[:, pose_coords_end:pose_start + pose_dim]
        pose_norm_with_vis = np.concatenate([pose_norm.reshape(T, 18), pose_visibility], axis=1)

        left_hand = x[:, pose_start + pose_dim:pose_start + pose_dim + 21 * 3].reshape(T, 21, 3)
        right_hand = x[:, pose_start + pose_dim + 21 * 3:].reshape(T, 21, 3)

        left_hand_centered = left_hand - shoulder_center[:, np.newaxis, :]
        right_hand_centered = right_hand - shoulder_center[:, np.newaxis, :]
        left_hand_norm = left_hand_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)
        right_hand_norm = right_hand_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)

        x_norm = np.concatenate([
            face_norm.reshape(T, 78),
            pose_norm_with_vis,
            left_hand_norm.reshape(T, 63),
            right_hand_norm.reshape(T, 63),
        ], axis=1)

        return torch.FloatTensor(x_norm).unsqueeze(0).to(DEVICE)

# ==========================================
# 4. IO / Inference
# ==========================================
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
        print("❌ 모델 또는 클래스 파일이 없습니다.")
        sys.exit(1)
    classes = np.load(CLASSES_PATH, allow_pickle=True)
    model = SignLanguageBiLSTM(INPUT_DIM, HIDDEN_DIM, len(classes), SEQ_LEN).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"✅ 모델 로드 완료: {len(classes)}개 클래스")
    return model, classes

def load_json_frames(json_path):
    if not os.path.isabs(json_path):
        json_path = os.path.abspath(json_path)

    if not os.path.exists(json_path):
        print(f"❌ 파일 없음: {json_path}")
        print(f"   현재 작업 디렉토리: {os.getcwd()}")
        print(f"   ❌ 파일을 찾을 수 없습니다.")
        return None, None

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "data" in data:
        print("   ℹ️ 'data' 키 감지 -> 내부 데이터로 진입")
        data = data["data"]
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except:
                pass

    frames = []
    if isinstance(data, list):
        frames = data
        print(f"   ℹ️ List Sequence 감지: {len(frames)} 프레임")
    elif isinstance(data, dict):
        digit_keys = [k for k in data.keys() if str(k).isdigit()]
        if digit_keys:
            sorted_keys = sorted(digit_keys, key=lambda x: int(x))
            frames = [data[k] for k in sorted_keys]
            print(f"   ℹ️ Dict Sequence (Digit Keys) 감지: {len(frames)} 프레임")
        elif "frames" in data and isinstance(data["frames"], list):
            frames = data["frames"]
            print(f"   ℹ️ 'frames' Key 감지: {len(frames)} 프레임")
        else:
            # 단일 프레임 형태
            frames = [data]
            print(f"   ℹ️ 단일 프레임 감지")

    if not frames:
        print("❌ 유효한 프레임 데이터를 찾을 수 없습니다.")
        return None, None

    return frames, json_path

def apply_hands_mode(frames, pipeline: DataPipeline):
    lm, rm = DataPipeline.hand_missing_ratio(frames)
    print(f"   🖐️ hand missing ratio (raw)    | left={lm:.2%}, right={rm:.2%}")

    mode = pipeline.hands_mode
    if mode == "zero":
        return frames  # 그대로 두면 parse에서 0 처리됨

    # 손 키 자체가 없을 수 있으니 표준 키로 정리
    for fr in frames:
        if "left_hand" not in fr and "left_hand_landmarks" in fr:
            fr["left_hand"] = fr["left_hand_landmarks"]
        if "right_hand" not in fr and "right_hand_landmarks" in fr:
            fr["right_hand"] = fr["right_hand_landmarks"]

    if mode == "fill":
        frames = pipeline.forward_fill_hands(frames)
        lm2, rm2 = DataPipeline.hand_missing_ratio(frames)
        print(f"   🖐️ hand missing ratio (filled) | left={lm2:.2%}, right={rm2:.2%}")
        return frames

    if mode == "copy":
        frames = pipeline.copy_nearest_hands(frames)
        lm2, rm2 = DataPipeline.hand_missing_ratio(frames)
        print(f"   🖐️ hand missing ratio (copied) | left={lm2:.2%}, right={rm2:.2%}")
        return frames

    if mode == "wrist":
        frames = pipeline.wrist_fallback(frames)
        lm2, rm2 = DataPipeline.hand_missing_ratio(frames)
        print(f"   🖐️ hand missing ratio (wrist)  | left={lm2:.2%}, right={rm2:.2%}")
        return frames

    if mode == "interp":
        frames = pipeline.interp_hands(frames)
        lm2, rm2 = DataPipeline.hand_missing_ratio(frames)
        print(f"   🖐️ hand missing ratio (interp) | left={lm2:.2%}, right={rm2:.2%}")
        return frames

    return frames

def run_json_inference(json_path, model, classes, pipeline: DataPipeline):
    print(f"📂 JSON 로드 중: {os.path.basename(json_path)}")

    frames, real_path = load_json_frames(json_path)
    if frames is None:
        return

    # hands mode 적용
    frames = apply_hands_mode(frames, pipeline)

    # 벡터 변환
    raw_vectors = []
    for idx, frame in enumerate(frames):
        vec = pipeline.parse_frame_data(frame)
        raw_vectors.append(vec)

    print(f"   ✅ {len(raw_vectors)}개 프레임 추출 완료 (각 {len(raw_vectors[0])}차원)")

    # 전처리
    input_tensor = pipeline.normalize_sequence(np.array(raw_vectors, dtype=np.float32))
    print(f"   ✅ 정규화 완료: {input_tensor.shape}")

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)

        top5_probs, top5_indices = torch.topk(probs, min(5, len(classes)), dim=1)

        max_prob, idx = torch.max(probs, 1)
        label = classes[idx.item()]
        conf = max_prob.item() * 100

    print("\n" + "=" * 50)
    print(f"🎯 예측 결과: {label}")
    print(f"📊 신뢰도: {conf:.2f}%")
    print("\n📋 Top 5 예측:")
    for i, (prob, idx_val) in enumerate(zip(top5_probs[0], top5_indices[0]), 1):
        print(f"   {i}. {classes[idx_val.item()]}: {prob.item() * 100:.2f}%")
    print("=" * 50 + "\n")

def run_video_inference(video_path, model, classes, pipeline: DataPipeline):
    if not os.path.exists(video_path):
        print(f"❌ 영상 없음: {video_path}")
        return

    print(f"🎥 영상 처리: {video_path}")
    mp_holistic = mp.solutions.holistic
    cap = cv2.VideoCapture(video_path)
    raw_vectors = []

    with mp_holistic.Holistic(static_image_mode=False, model_complexity=1) as holistic:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for _ in tqdm(range(total), desc="Extracting"):
            ret, frame = cap.read()
            if not ret:
                break
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            raw_vectors.append(pipeline.extract_from_mediapipe(results))
    cap.release()

    if not raw_vectors:
        print("❌ 처리 실패")
        return

    input_tensor = pipeline.normalize_sequence(np.array(raw_vectors, dtype=np.float32))
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)

        top5_probs, top5_indices = torch.topk(probs, min(5, len(classes)), dim=1)

        max_prob, idx = torch.max(probs, 1)
        label = classes[idx.item()]
        conf = max_prob.item() * 100

    print("\n" + "=" * 50)
    print(f"🎯 예측 결과: {label}")
    print(f"📊 신뢰도: {conf:.2f}%")
    print("\n📋 Top 5 예측:")
    for i, (prob, idx_val) in enumerate(zip(top5_probs[0], top5_indices[0]), 1):
        print(f"   {i}. {classes[idx_val.item()]}: {prob.item() * 100:.2f}%")
    print("=" * 50 + "\n")

# ==========================================
# 5. Main
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, help="비디오 파일 경로")
    parser.add_argument("--json", type=str, help="JSON 파일 경로")

    parser.add_argument("--hands", type=str, default="zero",
                        choices=["zero", "fill", "copy", "wrist", "interp"],
                        help="손 누락 처리 방식")
    parser.add_argument("--max_gap", type=int, default=5,
                        help="interp 모드에서 보간 허용 최대 결측 길이")
    parser.add_argument("--min_hand_ratio", type=float, default=0.2,
                        help="interp 모드에서 손 유효 비율이 이 값보다 낮으면 보간하지 않음 (가짜 신호 방지)")

    args = parser.parse_args()

    model, classes = load_model()
    pipeline = DataPipeline(hands_mode=args.hands, max_gap=args.max_gap, min_hand_ratio=args.min_hand_ratio)

    if args.json:
        run_json_inference(args.json, model, classes, pipeline)
    elif args.video:
        run_video_inference(args.video, model, classes, pipeline)
    else:
        print("사용법: python test_augmented_v2_model_3.py --video <file> 또는 --json <file>")