import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from collections import deque, Counter
from PIL import ImageFont, ImageDraw, Image

# =========================================================
# 0) 설정 (여기만 수정)
# =========================================================
MODEL_WEIGHTS = "final_final_model.pt"  # 학습 코드 저장 파일명과 맞추세요
INPUT_MP4 = "test_video1.mp4"
OUTPUT_MP4 = "result_video_v2.mp4"

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

NONE_LABEL = "None"
NONE_IDX = int(np.where(actions == NONE_LABEL)[0][0])

WINDOW = 30
STRIDE = 3
THRESH = 0.60
MIN_WORD_FRAMES = 4   # 연속 영상이면 3~6 사이 추천

TOP_BAR_H = 90

FONT_CANDIDATES = [
    "LG_Smart_UI-Regular.ttf"
]
FONT_SIZE = 34

# =========================================================
# 1) 모델 (대장님 학습 코드와 동일 구조)
# =========================================================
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

# =========================================================
# 2) 한글 오버레이 (PIL)
# =========================================================
def load_font(size: int):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    print("[WARN] 한글 폰트 로드 실패 -> 기본 폰트(한글 깨질 수 있음)")
    return ImageFont.load_default()

FONT = load_font(FONT_SIZE)

def put_text_kr(frame_bgr: np.ndarray, text: str, x: int, y: int, color_bgr=(255, 255, 255)):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img_pil)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text((x, y), text, font=FONT, fill=color_rgb)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# =========================================================
# 3) MediaPipe 키포인트 추출 (258)
# =========================================================
mp_holistic = mp.solutions.holistic

def extract_keypoints(results):
    pose = results.pose_landmarks
    if pose:
        ls = pose.landmark[11]
        rs = pose.landmark[12]
        cx = (ls.x + rs.x) / 2
        cy = (ls.y + rs.y) / 2
        sw = np.linalg.norm(np.array([ls.x, ls.y]) - np.array([rs.x, rs.y]))
        if sw == 0:
            sw = 1.0

        pose_row = []
        for lm in pose.landmark:
            nx = (lm.x - cx) / sw
            ny = (lm.y - cy) / sw
            pose_row.extend([nx, ny, lm.z, lm.visibility])
        pose_data = np.array(pose_row, dtype=np.float32).flatten()
    else:
        pose_data = np.zeros(33 * 4, dtype=np.float32)
        cx, cy, sw = 0.0, 0.0, 1.0

    def norm_hand(hand_lms):
        if not hand_lms:
            return np.zeros(21 * 3, dtype=np.float32)
        row = []
        for lm in hand_lms.landmark:
            nx = (lm.x - cx) / sw
            ny = (lm.y - cy) / sw
            row.extend([nx, ny, lm.z])
        return np.array(row, dtype=np.float32).flatten()

    lh = norm_hand(results.left_hand_landmarks)
    rh = norm_hand(results.right_hand_landmarks)
    return np.concatenate([pose_data, lh, rh]).astype(np.float32)

# =========================================================
# 4) 단어 구간 확정 (다수결)
# =========================================================
def finalize_word(pred_buffer):
    if len(pred_buffer) < MIN_WORD_FRAMES:
        return None
    cleaned = [p for p in pred_buffer if p != NONE_IDX]
    if len(cleaned) < MIN_WORD_FRAMES:
        return None
    return Counter(cleaned).most_common(1)[0][0]

# =========================================================
# 5) 메인: 서버용(재생 없음) + 연속 단어(구간 시간 기록)
# =========================================================
def run_inference_on_video():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = LSTMModel(num_classes=len(actions), input_size=258).to(device)
    state = torch.load(MODEL_WEIGHTS, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print("✅ Model loaded:", MODEL_WEIGHTS)

    cap = cv2.VideoCapture(INPUT_MP4)
    if not cap.isOpened():
        raise RuntimeError(f"비디오를 열 수 없습니다: {INPUT_MP4}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_MP4, fourcc, fps, (h, w))

    kp_buffer = deque(maxlen=WINDOW * 4)
    frame_idx = 0

    # 구간 상태
    in_word = False
    pred_buffer = []
    seg_start_frame = None

    # 결과
    recognized_words = []
    recognized_segments = []  # (word, start_sec, end_sec)

    # overlay용
    last_live_label = NONE_LABEL
    last_live_conf = 0.0

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ✅ 모바일 영상 90도 회전 보정
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            frame_idx += 1

            # 키포인트
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            keypoints = extract_keypoints(results)
            kp_buffer.append(keypoints)

            # stride마다 추론
            if len(kp_buffer) >= WINDOW and (frame_idx % STRIDE == 0):
                window_np = np.array(list(kp_buffer)[-WINDOW:], dtype=np.float32)  # (30, 258)
                x = torch.from_numpy(window_np).unsqueeze(0).to(device)           # (1, 30, 258)

                with torch.no_grad():
                    logits = model(x)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                pred = int(np.argmax(probs))
                conf = float(probs[pred])

                if conf < THRESH:
                    pred = NONE_IDX

                last_live_label = actions[pred]
                last_live_conf = conf

                # 구간 로직
                if not in_word:
                    if pred != NONE_IDX:
                        in_word = True
                        pred_buffer = [pred]
                        seg_start_frame = frame_idx
                else:
                    if pred == NONE_IDX:
                        final_pred = finalize_word(pred_buffer)
                        if final_pred is not None:
                            word = actions[final_pred]
                            recognized_words.append(word)

                            start_sec = (seg_start_frame or frame_idx) / fps
                            end_sec = frame_idx / fps
                            recognized_segments.append((word, round(start_sec, 3), round(end_sec, 3)))

                        in_word = False
                        pred_buffer = []
                        seg_start_frame = None
                    else:
                        pred_buffer.append(pred)

            # 오버레이
            vis = frame.copy()
            cv2.rectangle(vis, (0, 0), (w, TOP_BAR_H), (0, 0, 0), -1)

            live_text = f"Live: {last_live_label} (conf: {last_live_conf:.2f})"
            done_text = "Result: " + " ".join(recognized_words[-12:])

            vis = put_text_kr(vis, live_text, 20, 8, (255, 255, 255))
            vis = put_text_kr(vis, done_text, 20, 48, (0, 255, 0))

            out.write(vis)

    # 영상 끝났는데 단어 구간이 열린 상태면 마무리
    if in_word and len(pred_buffer) > 0:
        final_pred = finalize_word(pred_buffer)
        if final_pred is not None:
            word = actions[final_pred]
            recognized_words.append(word)
            start_sec = (seg_start_frame or frame_idx) / fps
            end_sec = frame_idx / fps
            recognized_segments.append((word, round(start_sec, 3), round(end_sec, 3)))

    cap.release()
    out.release()

    return recognized_words, recognized_segments, OUTPUT_MP4

if __name__ == "__main__":
    words, segments, out_mp4 = run_inference_on_video()
    print("\n✅ Recognized words (list):")
    print(words)

    print("\n✅ Recognized segments (word, start_sec, end_sec):")
    for s in segments:
        print(s)

    print(f"\n✅ Saved result video: {out_mp4}")
