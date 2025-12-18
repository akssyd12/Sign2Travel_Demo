import cv2
import numpy as np
import os
import torch
import torch.nn as nn
import mediapipe as mp
from collections import deque, Counter
from PIL import ImageFont, ImageDraw, Image

# --- [1] 설정 (여기를 꼭 확인하세요!) ---
INPUT_VIDEO_PATH = 'test_video/test_video5.mp4'
OUTPUT_VIDEO_PATH = 'result_video/result_video6_v3.mp4'
MODEL_PATH = 'final_final_model.pt'

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

# --- [2] 모델 클래스 (학습 코드와 동일 구조) ---
class LSTMModel(nn.Module):
    def __init__(self, num_classes, input_size=258, hidden_size1=64, hidden_size2=128, hidden_size3=64):
        super(LSTMModel, self).__init__()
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

# --- [3] 유틸리티 함수 ---
def extract_keypoints(results):
    if results.pose_landmarks:
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33 * 4)

    if results.left_hand_landmarks:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21 * 3)

    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21 * 3)

    return np.concatenate([pose, lh, rh])

def put_text_on_image(img, text, position, color=(255, 255, 255)):
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("LG_Smart_UI-Regular.ttf", 30)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return np.array(img_pil)

# --- [4] 메인 실행 함수 ---
def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 디바이스: {device}, 모델 파일: {MODEL_PATH}")

    model = LSTMModel(num_classes=len(actions)).to(device)

    if not os.path.exists(MODEL_PATH):
        print(f"❌ 에러: {MODEL_PATH} 파일이 없습니다.")
        return

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("✅ 모델 로드 성공!")
    except Exception as e:
        print(f"❌ 모델 로드 중 에러 발생: {e}")
        return

    model.eval()

    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 영상을 열 수 없습니다: {INPUT_VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or np.isnan(fps):
        fps = 30  # (재생 안정성용 최소 보정)

    rotate_code = None
    if width > height:
        print(f"⚠️ 가로 영상 감지 (W:{width} > H:{height}). 90도 회전을 적용합니다.")
        rotate_code = cv2.ROTATE_90_CLOCKWISE
        width, height = height, width

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    # =======================
    # ✅ [패치] 파라미터 (핵심 4개)
    # =======================
    SEQ_LEN = 30          # 🔴 이 줄이 빠져 있었음
    HOP = 2            # 예측 더 자주 (기존 5 → 2)
    PROB_WIN = 8       # 평균 윈도우 조금 줄임
    THRESH = 0.65      # 단어 확정 확률 완화 (0.80 → 0.65)
    NONE_MIN = 2       # None 연속 카운트 완화 (8 → 2)
    COOLDOWN = 10      # 쿨다운 완화 (20 → 10)
    NONE_THRESH = 0.30 # None 판정 기준 완화 (0.60 → 0.30)


    sequence = []
    probs_queue = deque(maxlen=PROB_WIN)  # (B) 확률 벡터 평균
    final_sentence = []

    none_run = 0
    last_emit_frame = -10**9
    frame_idx = 0

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    print("▶️ 분석 시작...")

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 1. 회전 적용
            if rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)

            # 2. 미디어파이프
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # 3. 그리기
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # 4. 데이터 추출
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-SEQ_LEN:]

            display_txt = "..."

            # =======================
            # ✅ [패치] hop=5 프레임마다만 예측
            # =======================
            if len(sequence) == SEQ_LEN and (frame_idx % HOP == 0):
                input_tensor = torch.FloatTensor(np.array(sequence)).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = torch.softmax(output, dim=1).squeeze(0).detach().cpu().numpy()

                probs_queue.append(probabilities)

                # (B) 확률 평균 기반으로 최종 후보 결정
                avg_probs = np.mean(np.stack(probs_queue, axis=0), axis=0)
                predicted_idx = int(np.argmax(avg_probs))
                curr_action = actions[predicted_idx]
                curr_conf = float(avg_probs[predicted_idx])

                print(f"[DBG] f={frame_idx} act={curr_action} conf={curr_conf:.2f} none_run={none_run}")

                # =======================
                # ✅ [패치] None-run(경계) 추적
                # =======================
                if curr_action == 'None' and curr_conf >= NONE_THRESH:
                    none_run += 1
                else:
                    none_run = 0

                # 표시용 텍스트(단, None은 화면에 굳이 안 띄워도 됨)
                if curr_action != 'None':
                    display_txt = f"{curr_action} ({curr_conf:.0%})"
                else:
                    display_txt = "..."

                # =======================
                # ✅ [패치] 단어 확정 조건
                # 1) None은 결과에 넣지 않음
                # 2) 쿨다운
                # 3) None 구간을 충분히( NONE_MIN ) 거친 뒤에만 새 단어 허용
                # =======================
                allow_by_cooldown = (frame_idx - last_emit_frame) >= COOLDOWN
                allow_by_boundary = (none_run >= NONE_MIN)

                # ✅ fallback: None 경계가 없어도, 충분히 시간이 지나면(=문장 처음/None 못잡는 영상) 허용
                allow_by_boundary = allow_by_boundary or (frame_idx - last_emit_frame) >= (COOLDOWN * 3)

                if (curr_action != 'None'
                    and curr_conf >= THRESH
                    and allow_by_cooldown
                    and allow_by_boundary):

                    # 중복 방지
                    if (not final_sentence) or (final_sentence[-1] != curr_action):
                        final_sentence.append(curr_action)
                        last_emit_frame = frame_idx
                        none_run = 0  # 확정 후 경계 카운터 리셋
                        print(f"👉 인식됨: {curr_action}")

            # 6. 화면 출력 (저장용)
            cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
            image = put_text_on_image(image, display_txt, (10, 5))

            cv2.rectangle(image, (0, 40), (width, 80), (200, 200, 200), -1)
            sentence_str = ' '.join(final_sentence[-5:])
            image = put_text_on_image(image, sentence_str, (10, 45), color=(0,0,0))

            out.write(image)

            frame_idx += 1

    cap.release()
    out.release()
    print("\n✅ 작업 완료!")
    print(f"📁 영상 저장: {OUTPUT_VIDEO_PATH}")
    print(f"📝 결과 리스트: {final_sentence}")

if __name__ == "__main__":
    run()
