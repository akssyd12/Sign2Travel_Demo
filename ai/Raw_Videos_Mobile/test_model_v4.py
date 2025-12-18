import cv2
import numpy as np
import os
import torch
import torch.nn as nn
import mediapipe as mp
from collections import deque, Counter
from PIL import ImageFont, ImageDraw, Image

# --- [1] 설정 ---
INPUT_VIDEO_PATH = 'test_video/test_video7.mp4'  # 경로 확인
OUTPUT_VIDEO_PATH = 'result_video/result_video_reset.mp4'
MODEL_PATH = 'final_final_model.pt'

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

# --- [2] 모델 클래스 ---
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

# --- [3] 유틸리티 함수 (정규화 포함) ---
def extract_keypoints(results):
    pose = results.pose_landmarks
    if pose:
        left_shoulder = pose.landmark[11]
        right_shoulder = pose.landmark[12]
        center_x = (left_shoulder.x + right_shoulder.x) / 2
        center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_width = np.linalg.norm(np.array([left_shoulder.x, left_shoulder.y]) - 
                                        np.array([right_shoulder.x, right_shoulder.y]))
        if shoulder_width == 0: shoulder_width = 1

        pose_row = []
        for res in pose.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            pose_row.extend([norm_x, norm_y, res.z, res.visibility])
        pose_data = np.array(pose_row).flatten()
    else:
        pose_data = np.zeros(33 * 4)

    def normalize_hand(landmarks):
        if not landmarks: return np.zeros(21*3)
        row = []
        for res in landmarks.landmark:
            norm_x = (res.x - center_x) / shoulder_width if pose else 0
            norm_y = (res.y - center_y) / shoulder_width if pose else 0
            row.extend([norm_x, norm_y, res.z])
        return np.array(row).flatten()

    lh = normalize_hand(results.left_hand_landmarks)
    rh = normalize_hand(results.right_hand_landmarks)
    return np.concatenate([pose_data, lh, rh])

def put_text_on_image(img, text, position, color=(255, 255, 255)):
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("malgun.ttf", 30) 
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return np.array(img_pil)

# --- [4] 메인 실행 함수 ---
def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMModel(num_classes=len(actions)).to(device)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("✅ 모델 로드 성공!")
    else:
        print("❌ 모델 파일 없음")
        return

    model.eval()

    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # 회전 보정
    rotate_code = None
    if width > height:
        print("⚠️ 90도 회전 적용")
        rotate_code = cv2.ROTATE_90_CLOCKWISE
        width, height = height, width

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    sequence = []
    predictions_queue = deque(maxlen=10)
    final_sentence = []
    threshold = 0.8
    
    # [설정] 인식 후 대기 프레임 (동작 후 잠시 멈춤 효과)
    cooldown = 0 

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    print("▶️ 분석 시작...")

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            if rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # 그리기
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]

            display_txt = ""

            # 30프레임이 모였을 때만 예측 수행
            if len(sequence) == 30:
                input_tensor = torch.FloatTensor(np.array(sequence)).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = torch.softmax(output, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, 1)
                    
                    curr_action = actions[predicted_idx.item()]
                    curr_conf = confidence.item()

                    predictions_queue.append(curr_action)

                    if len(predictions_queue) == 10:
                        most_common, count = Counter(predictions_queue).most_common(1)[0]

                        # 조건 만족 및 None 아닐 때
                        if count >= 7 and curr_conf > threshold and most_common != 'None':
                            display_txt = f"{most_common} ({curr_conf:.2f})"
                            
                            if not final_sentence or final_sentence[-1] != most_common:
                                final_sentence.append(most_common)
                                print(f"👉 인식됨: {most_common}")
                                
                                # ─────────────────────────────────────────────
                                # [★핵심 수정] 인식 성공 시 데이터 강제 초기화 (Reset)
                                # ─────────────────────────────────────────────
                                sequence = []             # 1. 모아둔 데이터 비우기 (다시 30개 모을 때까지 예측 불가)
                                predictions_queue.clear() # 2. 투표함 비우기
                                display_txt = "Waiting..." # 3. 화면 표시 변경
                                # ─────────────────────────────────────────────
                        
                        elif most_common == 'None':
                            display_txt = "..."

            # 화면 출력
            cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
            image = put_text_on_image(image, display_txt, (10, 5))
            
            cv2.rectangle(image, (0, 40), (width, 80), (200, 200, 200), -1)
            sentence_str = ' '.join(final_sentence[-5:])
            image = put_text_on_image(image, sentence_str, (10, 45), color=(0,0,0))

            out.write(image)

    cap.release()
    out.release()
    print("\n✅ 작업 완료!")
    print(f"📝 결과: {final_sentence}")

if __name__ == "__main__":
    run()