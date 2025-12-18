import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp

# ----------------------------
# 1) 모델 정의 (학습 코드와 동일)
# ----------------------------
class ImprovedLSTMModel(nn.Module):
    def __init__(self, num_classes, input_size=258, hidden_size1=128, hidden_size2=256, hidden_size3=128, dropout_rate=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)

        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(hidden_size3, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.dropout(x)
        x, _ = self.lstm2(x)
        x = self.dropout(x)
        _, (hidden, _) = self.lstm3(x)
        x = hidden[-1]

        x = self.dropout(x)
        x = self.fc1(x); x = self.bn1(x); x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x); x = self.bn2(x); x = self.relu(x)
        x = self.fc3(x)
        return x


# ----------------------------
# 2) MediaPipe 키포인트 추출 (학습 전처리와 동일 컨셉)
# ----------------------------
mp_holistic = mp.solutions.holistic

def extract_keypoints(results):
    pose = results.pose_landmarks

    if pose:
        left_shoulder = pose.landmark[11]
        right_shoulder = pose.landmark[12]
        center_x = (left_shoulder.x + right_shoulder.x) / 2
        center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_width = np.linalg.norm(
            np.array([left_shoulder.x, left_shoulder.y]) -
            np.array([right_shoulder.x, right_shoulder.y])
        )
        if shoulder_width == 0:
            shoulder_width = 1

        pose_row = []
        for res in pose.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            pose_row.extend([norm_x, norm_y, res.z, res.visibility])
        pose_data = np.array(pose_row, dtype=np.float32).flatten()
    else:
        pose_data = np.zeros(33 * 4, dtype=np.float32)
        center_x, center_y, shoulder_width = 0.0, 0.0, 1.0  # 손 정규화 fallback

    def normalize_hand(landmarks):
        if not landmarks:
            return np.zeros(21 * 3, dtype=np.float32)
        row = []
        for res in landmarks.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            row.extend([norm_x, norm_y, res.z])
        return np.array(row, dtype=np.float32).flatten()

    lh = normalize_hand(results.left_hand_landmarks)
    rh = normalize_hand(results.right_hand_landmarks)

    # 최종 258차원
    return np.concatenate([pose_data, lh, rh]).astype(np.float32)


# ----------------------------
# 3) 후처리: 연속 라벨 합치기
# ----------------------------
def merge_predictions(preds, min_run=2, min_conf=0.9):
    """
    preds: list of dict {label, conf, t_center, t_start, t_end}
    - 같은 label 연속 구간을 합침
    - 'None'은 제거
    - 너무 짧은 구간(min_run 미만)은 제거
    - ✅ 병합된 구간 평균 conf가 min_conf 이상인 것만 남김
    """
    merged = []
    i = 0
    while i < len(preds):
        cur = preds[i]
        label = cur["label"]

        j = i + 1
        run = [cur]
        while j < len(preds) and preds[j]["label"] == label:
            run.append(preds[j])
            j += 1

        avg_conf = float(np.mean([r["conf"] for r in run]))

        if label != "None" and len(run) >= min_run and avg_conf >= min_conf:
            merged.append({
                "label": label,
                "t_start": run[0]["t_start"],
                "t_end": run[-1]["t_end"],
                "conf": avg_conf,
                "windows": len(run)
            })

        i = j
    return merged

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="입력 mp4 경로")
    parser.add_argument("--model", default="improved_model.pt", help="학습된 pt 경로")
    parser.add_argument("--conf", type=float, default=0.60, help="softmax confidence threshold")
    parser.add_argument("--window_sec", type=float, default=2.0, help="윈도우 길이(초). 기본 2.0초=60프레임@30fps")
    parser.add_argument("--stride_sec", type=float, default=0.33, help="슬라이드 간격(초). 작을수록 촘촘")
    parser.add_argument("--min_run", type=int, default=2, help="같은 라벨 최소 연속 window 수")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ✅ checkpoint 로드 (scaler/actions/sequence_length 포함)
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    # ckpt = torch.load(args.model, map_location=device)

    actions = ckpt["actions"]
    seq_len = int(ckpt["sequence_length"])          # 보통 60
    scaler = ckpt["scaler"]                         # StandardScaler 객체

    model = ImprovedLSTMModel(num_classes=len(actions), dropout_rate=0.3).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # ✅ 비디오 로드
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6:
        fps = 30.0

    # window/stride 프레임수 결정
    # 기본은 2초(=60프레임 @ 30fps)를 권장하지만, 학습은 seq_len=60이므로 최종 입력은 항상 60으로 맞춤
    stride_frames = max(1, int(round(args.stride_sec * fps)))

    # 1) 전체 프레임 키포인트 추출
    keypoints_list = []
    last_good = None

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            kp = extract_keypoints(results)

            # 프레임이 깨진 경우 대비(선택): last_good로 채우기
            if last_good is not None and np.allclose(kp, 0):
                # pose/hands가 전부 실패하는 프레임이 자주 나오면 오히려 성능이 흔들릴 수 있어 선택옵션입니다.
                # kp = last_good
                pass
            else:
                last_good = kp

            keypoints_list.append(kp)

    cap.release()

    if len(keypoints_list) < 5:
        print("❌ 프레임을 거의 못 읽었습니다. mp4/코덱 문제거나 경로를 확인하세요.")
        return

    kps = np.stack(keypoints_list, axis=0)  # (T, 258)

    # 2) scaler 정규화 (학습과 동일하게 frame-wise transform)
    kps_norm = scaler.transform(kps)        # (T, 258)

    # 3) 슬라이딩 윈도우 예측
    # 연속 비디오에서는 단어 길이가 제각각이므로,
    # "고정 길이 구간을 60프레임으로" 보는 방식으로 진행합니다.
    T = kps_norm.shape[0]
    preds = []

    # 윈도우는 "실제 프레임 구간"을 잡고 -> 그 구간에서 60개를 균일 샘플링(학습 전처리 컨셉 유지)
    window_frames = max(seq_len, int(round(args.window_sec * fps)))

    for start in range(0, T - window_frames + 1, stride_frames):
        end = start + window_frames  # [start, end)
        segment = kps_norm[start:end]  # (window_frames, 258)

        # ✅ 핵심: segment에서 60개를 균일 샘플링해서 (60,258)로 맞춤
        idx = np.linspace(0, window_frames - 1, num=seq_len)
        idx = np.round(idx).astype(int)
        window60 = segment[idx]  # (60,258)

        x = torch.from_numpy(window60).float().unsqueeze(0).to(device)  # (1,60,258)
        with torch.no_grad():
            logits = model(x)
            prob = torch.softmax(logits, dim=1)
            conf, pred = prob.max(dim=1)

        conf_v = float(conf.item())
        label = str(actions[int(pred.item())])

        # confidence threshold 아래면 None 처리
        if conf_v < args.conf:
            label = "None"

        preds.append({
            "label": label,
            "conf": conf_v,
            "t_start": start / fps,
            "t_end": end / fps,
            "t_center": (start + end) / 2 / fps
        })

    # 4) 후처리: 연속 라벨 합치기
    merged = merge_predictions(preds, min_run=args.min_run, min_conf=args.conf)

    # 출력
    print("\n===== Raw window predictions (some) =====")
    for p in preds[:10]:
        print(f"{p['t_center']:.2f}s  {p['label']:<10}  conf={p['conf']:.3f}")
    print("...")

    print("\n===== Merged recognized sequence =====")
    if not merged:
        print("인식된 단어가 없습니다. (conf/stride/window/min_run 조정 필요)")
    else:
        for m in merged:
            print(f"[{m['t_start']:.2f}s ~ {m['t_end']:.2f}s]  {m['label']}  (conf≈{m['conf']:.3f}, windows={m['windows']})")

        sentence = " ".join([m["label"] for m in merged])
        print("\n[결과 문장(단어 나열)]")
        print(sentence)


if __name__ == "__main__":
    main()
