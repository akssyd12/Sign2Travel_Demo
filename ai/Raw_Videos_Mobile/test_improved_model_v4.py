import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
import os

# ==========================================
# [사용자 설정] 여기서 값들을 변경하세요
# ==========================================
class Config:
    def __init__(self):
        # 1. 비디오 파일 경로 (문자열)
        # 예: "test_videos/my_video.mp4" 또는 절대 경로
        self.video = "/home/t25331/v0.5src/videos/uploads/ksl_000063.mp4"
        # self.video = "/home/t25331/v0.5src/ai/Raw_Videos_Mobile/test_video/WIN_20251217_07_09_32_Pro.mp4"

        # 2. 학습된 모델 파일 경로
        self.model = "improved_model.pt"

        # 3. 신뢰도 임계값 (0.0 ~ 1.0)
        # 이 값보다 확률이 낮으면 'None'으로 처리합니다.
        # 값이 높을수록 엄격하게 판단하고, 낮으면 아무거나 막 인식할 수 있습니다.
        self.conf = 0.9  

        # 4. 윈도우 길이 (초 단위)
        # 모델이 한 번에 판단하는 시간 길이입니다. (기본 2.0초 권장)
        self.window_sec = 2.0

        # 5. 슬라이드 간격 (초 단위)
        # 윈도우를 얼마나 촘촘하게 이동시킬지 결정합니다.
        # 값이 작을수록 정밀하지만 계산이 오래 걸립니다. (0.33초 = 약 10프레임마다 검사)
        self.stride_sec = 0.33

        # 6. 최소 연속 구간 (정수)
        # 같은 단어가 최소 몇 번 연속으로 나와야 진짜라고 인정할지 결정합니다.
        # 예: 2로 설정하면, 윈도우 2개 연속으로 같은 단어가 나와야 인정됨.
        self.min_run = 2

# 설정 객체 생성 (args.video 처럼 쓰기 위해 변수명은 args로 유지)
args = Config()
# ==========================================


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
# 2) MediaPipe 키포인트 추출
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
        if shoulder_width == 0: shoulder_width = 1

        pose_row = []
        for res in pose.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            pose_row.extend([norm_x, norm_y, res.z, res.visibility])
        pose_data = np.array(pose_row, dtype=np.float32).flatten()
    else:
        pose_data = np.zeros(33 * 4, dtype=np.float32)
        center_x, center_y, shoulder_width = 0.0, 0.0, 1.0

    def normalize_hand(landmarks):
        if not landmarks:
            return np.zeros(21 * 3, dtype=np.float32)
        row = []
        for res in landmarks.landmark:
            norm_x = (res.x - center_x) / shoulder_width if pose else 0
            norm_y = (res.y - center_y) / shoulder_width if pose else 0
            row.extend([norm_x, norm_y, res.z])
        return np.array(row, dtype=np.float32).flatten()

    lh = normalize_hand(results.left_hand_landmarks)
    rh = normalize_hand(results.right_hand_landmarks)
    return np.concatenate([pose_data, lh, rh]).astype(np.float32)


# ----------------------------
# 3) 후처리: 연속 라벨 합치기
# ----------------------------
def merge_predictions(preds, min_run=2, min_conf=0.9):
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
    # GPU 설정
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"🔄 Device: {device}")
    print(f"📂 Video Path: {args.video}")
    print(f"📊 Confidence Threshold: {args.conf}")

    if not os.path.exists(args.video):
        print(f"❌ 오류: 비디오 파일을 찾을 수 없습니다 -> {args.video}")
        return

    if not os.path.exists(args.model):
        print(f"❌ 오류: 모델 파일을 찾을 수 없습니다 -> {args.model}")
        return

    # ✅ checkpoint 로드
    ckpt = torch.load(args.model, map_location=device, weights_only=False)

    actions = ckpt["actions"]
    seq_len = int(ckpt["sequence_length"])
    scaler = ckpt["scaler"]

    model = ImprovedLSTMModel(num_classes=len(actions), dropout_rate=0.3).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # ✅ 비디오 로드
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6:
        fps = 30.0

    stride_frames = max(1, int(round(args.stride_sec * fps)))

    # 1) 전체 프레임 키포인트 추출
    keypoints_list = []
    last_good = None
    frame_cnt = 0

    print("🎥 비디오 읽기 및 전처리 중...")
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            
            # ⚠️ 영상 회전 (필요 없다면 주석 처리)
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            kp = extract_keypoints(results)

            if last_good is not None and np.allclose(kp, 0):
                pass 
            else:
                last_good = kp

            keypoints_list.append(kp)
            frame_cnt += 1
            if frame_cnt % 30 == 0:
                print(f"   - {frame_cnt} 프레임 처리...", end="\r")

    cap.release()
    print(f"\n✅ 총 {len(keypoints_list)} 프레임 추출 완료.")

    if len(keypoints_list) < 5:
        print("❌ 프레임을 거의 못 읽었습니다. mp4 코덱이나 경로를 확인하세요.")
        return

    kps = np.stack(keypoints_list, axis=0)  
    kps_norm = scaler.transform(kps)        

    # 2) 슬라이딩 윈도우 예측
    T = kps_norm.shape[0]
    preds = []
    window_frames = max(seq_len, int(round(args.window_sec * fps)))

    print("🧠 모델 추론 중...")
    for start in range(0, T - window_frames + 1, stride_frames):
        end = start + window_frames 
        segment = kps_norm[start:end]

        idx = np.linspace(0, window_frames - 1, num=seq_len)
        idx = np.round(idx).astype(int)
        window60 = segment[idx]

        x = torch.from_numpy(window60).float().unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            prob = torch.softmax(logits, dim=1)
            conf, pred = prob.max(dim=1)

        conf_v = float(conf.item())
        label = str(actions[int(pred.item())])

        # ✅ 여기서 설정된 conf 값을 사용
        if conf_v < args.conf:
            label = "None"

        preds.append({
            "label": label,
            "conf": conf_v,
            "t_start": start / fps,
            "t_end": end / fps,
            "t_center": (start + end) / 2 / fps
        })

    # 3) 후처리
    merged = merge_predictions(preds, min_run=args.min_run, min_conf=args.conf)

    print("\n===== Raw window predictions (일부) =====")
    for p in preds[:10]:
        print(f"{p['t_center']:.2f}s  {p['label']:<10}  conf={p['conf']:.3f}")
    print("...")

    print(f"\n===== [설정값] Conf: {args.conf}, Min_run: {args.min_run} 결과 =====")
    if not merged:
        print("💡 인식된 단어가 없습니다. (Confidence를 낮추거나 min_run을 줄여보세요)")
    else:
        for m in merged:
            print(f"[{m['t_start']:.2f}s ~ {m['t_end']:.2f}s]  {m['label']}  (평균확률: {m['conf']:.3f}, 윈도우수: {m['windows']})")

        sentence = " ".join([m["label"] for m in merged])
        print("\n[최종 인식 문장]")
        print(f"👉 {sentence}")


if __name__ == "__main__":
    main()