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
# [0] Headless(서버) 안전 설정
# - 창 띄우면 qt.xcb 에러 나므로 절대 imshow 쓰지 않음
# ---------------------------
SHOW_PREVIEW = False  # 항상 False로 두는 걸 권장 (headless 서버)

# ---------------------------
# [1] 경로/라벨/모델 설정 (v7 유지)
# ---------------------------
INPUT_VIDEO_PATH = '/home/t25331/v0.5src/videos/uploads/ksl_000061.mp4'
OUTPUT_VIDEO_PATH = 'result_video/result_video_segmented2.mp4'
OUTPUT_JSON_PATH = 'result_video/recognized_words2.json'
MODEL_PATH = 'final_final_model.pt'

# ✅ 19개 -> 16개 (삭제: 아프다, 맛있다, 휴지)
actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신',
    '메뉴', '무엇', '식당',
    '안녕하세요', '약국', '어디', '이곳',
    '잃어버리다', '최고', '화장실',
    'None'
])

# ---------------------------
# [2] 모델 정의 (학습 코드와 동일 계열)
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
# [3] 한글 텍스트 그리기 (PIL)
# - v7 방식 유지 + LG 폰트도 후보에 넣음
# ---------------------------
FONT_CANDIDATES = [
    "LG_Smart_UI-Regular.ttf",
    "./LG_Smart_UI-Regular.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJKkr-Regular.otf",
]

_FONT_CACHE = {}

def get_font(size=28):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for fp in FONT_CANDIDATES:
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, size)
            _FONT_CACHE[size] = font
            return font
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font

def put_text(img_bgr, text, org, font_size=28, color=(255, 255, 255)):
    if not text:
        return img_bgr
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = get_font(font_size)
    draw.text(org, str(text), font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ---------------------------
# [4] 정규화 포함 키포인트 추출 (258)
# pose(33*4) + lh(21*3) + rh(21*3)
# ---------------------------
def extract_keypoints(results):
    pose = results.pose_landmarks

    if pose:
        left_shoulder = pose.landmark[11]
        right_shoulder = pose.landmark[12]

        center_x = (left_shoulder.x + right_shoulder.x) / 2.0
        center_y = (left_shoulder.y + right_shoulder.y) / 2.0

        shoulder_width = np.linalg.norm(
            np.array([left_shoulder.x, left_shoulder.y]) - np.array([right_shoulder.x, right_shoulder.y])
        )
        if shoulder_width == 0:
            shoulder_width = 1.0

        pose_kp = []
        for lm in pose.landmark:
            pose_kp.extend([
                (lm.x - center_x) / shoulder_width,
                (lm.y - center_y) / shoulder_width,
                lm.z,
                lm.visibility
            ])
    else:
        pose_kp = [0.0] * (33 * 4)
        center_x, center_y, shoulder_width = 0.0, 0.0, 1.0

    lh = results.left_hand_landmarks
    rh = results.right_hand_landmarks

    def hand_to_vec(hand):
        if hand:
            vec = []
            for lm in hand.landmark:
                vec.extend([
                    (lm.x - center_x) / shoulder_width,
                    (lm.y - center_y) / shoulder_width,
                    lm.z
                ])
            return vec
        return [0.0] * (21 * 3)

    lh_kp = hand_to_vec(lh)
    rh_kp = hand_to_vec(rh)

    return np.array(pose_kp + lh_kp + rh_kp, dtype=np.float32)

# ---------------------------
# [5] 모션 점수 (세그먼트 분할용) (v7 유지)
# ---------------------------
def motion_score(prev_kp, curr_kp):
    if prev_kp is None or curr_kp is None:
        return 0.0

    def pose_xy(i):
        base = i * 4
        return [base + 0, base + 1]

    idx = []
    idx += pose_xy(15)  # left wrist
    idx += pose_xy(16)  # right wrist

    lh_start = 33 * 4
    rh_start = lh_start + 21 * 3

    for k in range(21):
        idx += [lh_start + k * 3 + 0, lh_start + k * 3 + 1]
        idx += [rh_start + k * 3 + 0, rh_start + k * 3 + 1]

    prev = prev_kp[idx]
    curr = curr_kp[idx]
    return float(np.mean(np.abs(curr - prev)))

# ---------------------------
# [6] 세그먼트 확정(동작 1개 -> 단어 1개) (v7 유지)
# ---------------------------
def decide_segment_label(pred_list, min_conf=0.80, dominance_ratio=0.55):
    if not pred_list:
        return None, 0.0

    filtered = [(l, c) for (l, c) in pred_list if l != "None" and c >= min_conf]
    if not filtered:
        return None, 0.0

    labels = [l for (l, c) in filtered]
    most, cnt = Counter(labels).most_common(1)[0]
    confs = [c for (l, c) in filtered if l == most]
    avg_conf = float(np.mean(confs)) if confs else 0.0

    ratio = cnt / max(1, len(labels))
    if ratio < dominance_ratio:
        return None, 0.0

    return most, avg_conf

# ---------------------------
# [7] 체크포인트 로드(안전) (v7 유지)
# ---------------------------
def load_model_weights(model, model_path, device):
    ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    if isinstance(state_dict, dict) and "fc3.weight" in state_dict:
        ckpt_classes = state_dict["fc3.weight"].shape[0]
        if ckpt_classes != len(actions):
            print("❌ 모델 클래스 수 불일치!")
            print(f" - checkpoint fc3.out = {ckpt_classes}")
            print(f" - actions length     = {len(actions)}")
            raise RuntimeError("num_classes mismatch")

    model.load_state_dict(state_dict, strict=True)

# ---------------------------
# [8] 버퍼에서 SEQ_LEN 균일 샘플링(=v6 방식)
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
# [9] 메인 실행
# - v7 유지 + v6처럼 mp4 결과 저장(랜드마크 + 오버레이 바)
# ---------------------------
def run():
    os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 device={device}")

    model = LSTMModel(num_classes=len(actions)).to(device)
    load_model_weights(model, MODEL_PATH, device)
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

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    print(f"🎬 영상 분석 시작... ({width}x{height}, {fps:.2f}fps)")

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    # --- 파라미터(기본은 v6 계열) ---
    DRAW_LANDMARKS = True

    SEQ_LEN = 30
    BUFFER_SEC = 3.0
    BUFFER_LEN = max(SEQ_LEN, int(round(fps * BUFFER_SEC)))  # 보통 90

    motion_threshold = 0.020
    idle_need_sec = 0.35
    idle_need_frames = max(3, int(round(fps * idle_need_sec)))

    frame_conf_threshold = 0.70
    seg_min_conf = 0.80
    dominance_ratio = 0.55

    buffer = []
    prev_kp = None

    active = False
    idle_count = 0
    seg_start_frame = 0
    seg_preds = []

    recognized = []
    recognized_with_time = []

    frame_idx = 0
    last_frame_idx = 0
    last_live_text = ""

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            last_frame_idx = frame_idx

            if rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # ✅ v6처럼 랜드마크 그리기
            if DRAW_LANDMARKS:
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            kp = extract_keypoints(results)
            buffer.append(kp)
            if len(buffer) > BUFFER_LEN:
                buffer = buffer[-BUFFER_LEN:]

            m = motion_score(prev_kp, kp) if prev_kp is not None else 0.0
            prev_kp = kp

            # ---- (A) 프레임 예측(파란 바) ----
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
                    last_live_text = f"{live_label} (conf={live_conf:.2f})"

            # ---- (B) 모션 기반 세그먼트 ----
            if m > motion_threshold:
                if not active:
                    active = True
                    seg_start_frame = frame_idx
                    seg_preds = []
                idle_count = 0

                if live_label is not None:
                    seg_preds.append((live_label, live_conf))
            else:
                if active:
                    idle_count += 1
                    if idle_count >= idle_need_frames:
                        seg_end_frame = frame_idx
                        word, avg_conf = decide_segment_label(
                            seg_preds,
                            min_conf=seg_min_conf,
                            dominance_ratio=dominance_ratio
                        )

                        if word is not None:
                            if (len(recognized) == 0) or (recognized[-1] != word):
                                recognized.append(word)
                                start_t = seg_start_frame / fps
                                end_t = seg_end_frame / fps
                                recognized_with_time.append({
                                    "word": word,
                                    "start_sec": round(start_t, 3),
                                    "end_sec": round(end_t, 3),
                                    "avg_conf": round(avg_conf, 3),
                                })
                                print(f"👉 확정: {word} (avg_conf={avg_conf:.2f}, {start_t:.2f}s~{end_t:.2f}s)")

                        active = False
                        idle_count = 0
                        seg_preds = []

            # ---- (C) 오버레이 UI(파란 바 + 하얀 바) ----
            cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
            if last_live_text:
                image = put_text(image, last_live_text, (10, 5), font_size=28, color=(255, 255, 255))

            cv2.rectangle(image, (0, 40), (width, 85), (230, 230, 230), -1)
            show = ' '.join(recognized[-10:])
            image = put_text(image, show, (10, 48), font_size=26, color=(0, 0, 0))

            out.write(image)
            frame_idx += 1

    # ✅ 영상 끝에서 active 세그먼트가 남아있으면 한번 더 확정
    if active and seg_preds:
        seg_end_frame = last_frame_idx
        word, avg_conf = decide_segment_label(
            seg_preds,
            min_conf=seg_min_conf,
            dominance_ratio=dominance_ratio
        )
        if word is not None and ((len(recognized) == 0) or (recognized[-1] != word)):
            recognized.append(word)
            start_t = seg_start_frame / fps
            end_t = seg_end_frame / fps
            recognized_with_time.append({
                "word": word,
                "start_sec": round(start_t, 3),
                "end_sec": round(end_t, 3),
                "avg_conf": round(avg_conf, 3),
            })
            print(f"👉 확정: {word} (avg_conf={avg_conf:.2f}, {start_t:.2f}s~{end_t:.2f}s)")

    cap.release()
    out.release()

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "input_video": INPUT_VIDEO_PATH,
                "recognized_words": recognized,
                "segments": recognized_with_time
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n✅ 작업 완료!")
    print(f"📝 최종 단어 리스트: {recognized}")
    print(f"📁 영상 저장: {OUTPUT_VIDEO_PATH}")
    print(f"📁 JSON 저장: {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    run()
