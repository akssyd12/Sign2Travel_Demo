import cv2
import numpy as np
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import mediapipe as mp
from collections import Counter
from PIL import ImageFont, ImageDraw, Image

# ---------------------------
# [1] 경로/라벨/모델 설정
# ---------------------------
INPUT_VIDEO_PATH = '/home/t25331/v0.5src/ai/Raw_Videos_Mobile/test_video2/test_video2.mp4'
OUTPUT_VIDEO_PATH = 'result_video/result_video_segmented2.mp4'
OUTPUT_JSON_PATH = 'result_video/recognized_words2.json'
MODEL_PATH = 'final_final_model.pt'

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

# ---------------------------
# [2] 모델 정의
# ---------------------------
class LSTMModel(nn.Module):
    def __init__(self, num_classes, input_size=258, hidden_size1=64, hidden_size2=128, hidden_size3=64):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)
        self.fc1 = nn.Linear(hidden_size3, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        _, (hidden, _) = self.lstm3(x)
        x = hidden[-1]
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ---------------------------
# [3] 정규화 포함 키포인트 추출
# (너희 기존 로직과 동일 계열)
# ---------------------------
def extract_keypoints(results):
    pose = results.pose_landmarks
    if pose:
        left_shoulder = pose.landmark[11]
        right_shoulder = pose.landmark[12]
        center_x = (left_shoulder.x + right_shoulder.x) / 2
        center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_width = np.linalg.norm(
            np.array([left_shoulder.x, left_shoulder.y]) - np.array([right_shoulder.x, right_shoulder.y])
        )
        if shoulder_width == 0:
            shoulder_width = 1

        pose_row = []
        for res in pose.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            pose_row.extend([norm_x, norm_y, res.z, res.visibility])
        pose_data = np.array(pose_row).flatten()
    else:
        pose_data = np.zeros(33 * 4)
        center_x, center_y, shoulder_width = 0.0, 0.0, 1.0  # hand 정규화 대비

    def normalize_hand(landmarks):
        if not landmarks:
            return np.zeros(21 * 3)
        row = []
        for res in landmarks.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            row.extend([norm_x, norm_y, res.z])
        return np.array(row).flatten()

    lh = normalize_hand(results.left_hand_landmarks)
    rh = normalize_hand(results.right_hand_landmarks)
    return np.concatenate([pose_data, lh, rh])

def put_text(img, text, position, font_size=28, color=(255, 255, 255)):
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("LG_Smart_UI-Regular.ttf", font_size)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return np.array(img_pil)

# ---------------------------
# [4] 유틸: 3초 버퍼(예: 90프레임) -> 30프레임 균일 샘플
# ---------------------------
def uniform_sample(buffer_list, seq_len):
    n = len(buffer_list)
    if n <= 0:
        return None
    if n < seq_len:
        pad = [buffer_list[-1]] * (seq_len - n)
        return buffer_list + pad
    idx = np.linspace(0, n - 1, num=seq_len)
    idx = np.round(idx).astype(int)
    return [buffer_list[i] for i in idx]

# ---------------------------
# [5] 모션 스코어(세그먼트 분할용)
# - 손/손목 x,y 변화량 평균
# ---------------------------
def motion_score(prev_kp, curr_kp):
    if prev_kp is None or curr_kp is None:
        return 0.0

    # pose에서 손목(15,16) x,y만 사용 (랜드마크당 4개: x,y,z,vis)
    def pose_xy(i):
        base = i * 4
        return [base + 0, base + 1]

    idx = []
    idx += pose_xy(15)  # left wrist
    idx += pose_xy(16)  # right wrist

    # hands는 21*3, 여기서 x,y만 전부 사용
    # pose 33*4 = 132 이후, left hand 63, right hand 63
    lh_start = 33 * 4
    rh_start = lh_start + 21 * 3

    for k in range(21):
        idx += [lh_start + k * 3 + 0, lh_start + k * 3 + 1]
        idx += [rh_start + k * 3 + 0, rh_start + k * 3 + 1]

    prev = prev_kp[idx]
    curr = curr_kp[idx]
    return float(np.mean(np.abs(curr - prev)))

# ---------------------------
# [6] 세그먼트 확정(동작 1개 -> 단어 1개)
# ---------------------------
def decide_segment_label(pred_list, min_conf=0.80):
    """
    pred_list: [(label, conf), ...] for frames during ACTIVE segment
    """
    if not pred_list:
        return None, 0.0

    filtered = [(l, c) for (l, c) in pred_list if l != "None" and c >= min_conf]
    if not filtered:
        return None, 0.0

    labels = [l for (l, c) in filtered]
    most, cnt = Counter(labels).most_common(1)[0]
    confs = [c for (l, c) in filtered if l == most]
    avg_conf = float(np.mean(confs)) if confs else 0.0

    # 세그먼트 내부에서 어느 정도 우세해야 확정
    ratio = cnt / max(1, len(labels))
    if ratio < 0.55:  # 너무 분산되면 전환 구간으로 판단
        return None, 0.0

    return most, avg_conf

# ---------------------------
# [7] 메인 실행
# ---------------------------
def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 device={device}")

    model = LSTMModel(num_classes=len(actions)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("✅ 모델 로드 성공!")

    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 영상 열기 실패: {INPUT_VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or np.isnan(fps):
        fps = 30.0

    rotate_code = None
    if width > height:
        rotate_code = cv2.ROTATE_90_CLOCKWISE
        width, height = height, width

    os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    # 모델 입력 설정(학습과 동일)
    SEQ_LEN = 30
    BUFFER_SEC = 3.0
    BUFFER_LEN = max(SEQ_LEN, int(round(fps * BUFFER_SEC)))  # 보통 90

    # 세그먼트(동작 구간) 분할 파라미터
    # 너무 민감하면 motion_threshold를 올려(예: 0.020->0.028)
    motion_threshold = 0.020
    idle_need_sec = 0.35
    idle_need_frames = max(3, int(round(fps * idle_need_sec)))

    # 프레임 단위 예측 신뢰도(파란 바 표시용)
    frame_conf_threshold = 0.70

    buffer = []
    prev_kp = None

    # 세그먼트 상태
    active = False
    idle_count = 0
    seg_start_frame = 0
    seg_preds = []  # [(label, conf), ...]

    # 확정 결과
    recognized = []  # ["가방", "잃어버리다", ...]
    recognized_with_time = []  # [{"word":..., "start":..., "end":..., "conf":...}, ...]

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    frame_idx = 0
    last_live_text = ""

    print("▶️ 분석 시작...")

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            if rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            kp = extract_keypoints(results)
            buffer.append(kp)
            if len(buffer) > BUFFER_LEN:
                buffer = buffer[-BUFFER_LEN:]

            m = motion_score(prev_kp, kp)
            prev_kp = kp

            # ---- (A) 프레임 예측(파란 바용 + 세그먼트 모으기) ----
            live_label = None
            live_conf = 0.0
            if len(buffer) >= SEQ_LEN:
                seq = uniform_sample(buffer, SEQ_LEN)
                input_tensor = torch.FloatTensor(np.array(seq)).unsqueeze(0).to(device)
                with torch.no_grad():
                    out_logits = model(input_tensor)
                    probs = F.softmax(out_logits, dim=1).squeeze(0)
                    conf, idx = torch.max(probs, dim=0)
                    live_conf = float(conf.item())
                    live_label = str(actions[int(idx.item())])

                if live_conf >= frame_conf_threshold:
                    last_live_text = f"{live_label} ({live_conf:.2f})"

            # ---- (B) 세그먼트 분할(모션 기반) ----
            if m > motion_threshold:
                # 움직임이 있다
                if not active:
                    active = True
                    seg_start_frame = frame_idx
                    seg_preds = []
                idle_count = 0

                if live_label is not None:
                    seg_preds.append((live_label, live_conf))

            else:
                # 움직임이 없다(정지)
                if active:
                    idle_count += 1
                    # 정지가 충분히 지속되면 세그먼트 종료로 판단
                    if idle_count >= idle_need_frames:
                        seg_end_frame = frame_idx
                        word, avg_conf = decide_segment_label(seg_preds, min_conf=0.80)

                        if word is not None:
                            # 중복 방지(같은 단어 연속 방지)
                            if (len(recognized) == 0) or (recognized[-1] != word):
                                recognized.append(word)
                                start_t = seg_start_frame / fps
                                end_t = seg_end_frame / fps
                                recognized_with_time.append({
                                    "word": word,
                                    "start_sec": round(start_t, 3),
                                    "end_sec": round(end_t, 3),
                                    "avg_conf": round(avg_conf, 3)
                                })
                                print(f"👉 확정: {word} (avg_conf={avg_conf:.2f}, {start_t:.2f}s~{end_t:.2f}s)")

                        # 리셋
                        active = False
                        idle_count = 0
                        seg_preds = []

            # ---- (C) 화면 오버레이 ----
            # 파란 바: 실시간 후보(흔들릴 수 있음)
            cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
            if last_live_text:
                image = put_text(image, last_live_text, (10, 5), font_size=28, color=(255, 255, 255))

            # 하얀 바: 확정 리스트(원하는 결과)
            cv2.rectangle(image, (0, 40), (width, 85), (230, 230, 230), -1)
            show = ' '.join(recognized[-10:])  # 화면에는 최근 10개만
            image = put_text(image, show, (10, 48), font_size=26, color=(0, 0, 0))

            out.write(image)

    cap.release()
    out.release()

    # JSON 저장
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "input_video": INPUT_VIDEO_PATH,
            "recognized_words": recognized,
            "segments": recognized_with_time
        }, f, ensure_ascii=False, indent=2)

    print("\n✅ 작업 완료!")
    print(f"📝 최종 단어 리스트: {recognized}")
    print(f"📁 영상 저장: {OUTPUT_VIDEO_PATH}")
    print(f"📁 JSON 저장: {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    run()
