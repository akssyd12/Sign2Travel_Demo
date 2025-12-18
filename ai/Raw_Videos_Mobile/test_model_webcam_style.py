import os
# OpenCV가 GUI 백엔드를 사용하지 않도록 설정 (서버 환경용)
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['DISPLAY'] = ''

import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageFont, ImageDraw, Image
from collections import deque, Counter

# --- [1. 설정 및 라벨 정의] ---
INPUT_VIDEO_PATH = '/home/t25331/v0.5src/ai/Raw_Videos_Mobile/test_video/test_video6.mp4'
OUTPUT_VIDEO_PATH = 'result_video/result_webcam_style.mp4'
MODEL_PATH = 'final_final_model.pt'

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

# --- [2. 모델 클래스 정의] ---
class LSTMModel(nn.Module):
    def __init__(self, input_size=258, hidden_size1=64, hidden_size2=128, hidden_size3=64, num_classes=19):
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

# --- [3. 모델 초기화] ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 디바이스: {device}")

model = LSTMModel(num_classes=len(actions)).to(device)

try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("✅ 모델 로드 성공!")
except Exception as e:
    print(f"❌ 모델 로드 실패: {e}")
    exit()

model.eval()

# --- [4. 변수 초기화] ---
sequence = [] 
sentence = [] 
threshold = 0.95
predictions_queue = deque(maxlen=10) 

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# --- [5. 전처리 함수] ---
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
        pose_data = np.zeros(33*4)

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

# --- [★핵심] 한글 렌더링 함수 (PIL 사용) ---
def put_korean_text(img, text, position, font_size=30, color=(255, 255, 255)):
    # 1. OpenCV 이미지(BGR)를 PIL 이미지(RGB)로 변환
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    
    # 2. 폰트 지정
    try:
        font = ImageFont.truetype("LG_Smart_UI-Regular.ttf", font_size)
    except:
        font = ImageFont.load_default() # 폰트 없으면 기본(한글 깨짐)
    
    # 3. 한글 그리기
    draw.text(position, text, font=font, fill=color)
    
    # 4. 다시 OpenCV 이미지(numpy)로 변환
    return np.array(img_pil)

# --- [6. 메인 루프] ---
cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ 영상 열기 실패: {INPUT_VIDEO_PATH}")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 1 or np.isnan(fps):
    fps = 30

# [회전 보정]
rotate_code = None
if width > height:
    print("⚠️ 90도 회전 적용")
    rotate_code = cv2.ROTATE_90_CLOCKWISE
    width, height = height, width

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

print(f"🎬 영상 분석 시작... ({width}x{height}, {fps}fps)")

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # 회전 보정 적용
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

        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        display_text = ""

        if len(sequence) == 30:
            input_tensor = torch.FloatTensor(np.array(sequence)).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
                
                # 여기서 actions 배열이 이미 한글이므로, 바로 한글이 나옵니다.
                curr_action = actions[predicted_idx.item()]
                curr_conf = confidence.item()

                predictions_queue.append(curr_action)

                if len(predictions_queue) == 10:
                    most_common_action, count = Counter(predictions_queue).most_common(1)[0]
                    
                    if count >= 7 and curr_conf > threshold:
                        # 매핑 과정 없이 바로 사용
                        display_text = f"{most_common_action} ({curr_conf:.2f})"
                        
                        if len(sentence) == 0 or sentence[-1] != most_common_action:
                            sentence.append(most_common_action)
                            print(f"👉 인식됨: {most_common_action} (conf: {curr_conf:.2f})")

            if len(sentence) > 5:
                sentence = sentence[-5:]

        # --- PIL로 한글 출력 ---
        cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
        
        # 이제 put_korean_text 만으로 해결됩니다.
        if display_text:
            image = put_korean_text(image, display_text, (10, 5), font_size=30)
            
        cv2.rectangle(image, (0, 40), (width, 80), (200, 200, 200), -1)
        image = put_korean_text(image, ' '.join(sentence), (10, 45), font_size=25, color=(0, 0, 0))
        
        # 파일 저장
        out.write(image)
        
        # 실시간 화면 표시는 서버 환경에서는 비활성화
        # GUI 환경이 필요한 경우 주석을 해제하세요
        # try:
        #     cv2.imshow('Korean Sign Language', image)
        #     if cv2.waitKey(10) & 0xFF == ord('q'):
        #         break
        # except:
        #     pass

    cap.release()
    out.release()
    
    # GUI 환경에서만 창 닫기 (서버 환경에서는 주석 처리)
    # try:
    #     cv2.destroyAllWindows()
    # except:
    #     pass
    
    print(f"\n✅ 완료! 결과 파일: {OUTPUT_VIDEO_PATH}")
    print(f"📝 결과: {sentence}")

