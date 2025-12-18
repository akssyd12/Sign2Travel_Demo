import cv2
import numpy as np
import os
import mediapipe as mp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageFont, ImageDraw, Image # [추가] 한글 출력을 위한 라이브러리
# 그냥 이렇게 추가만 하시면 됩니다.
from collections import deque, Counter

# --- [1. 파일 및 모델 설정] ---
INPUT_VIDEO_PATH = '123456789.mp4'
OUTPUT_VIDEO_PATH = 'result_video_korean.mp4' # 파일명 변경

# 학습 라벨 (96개)
# actions = np.array([
#     '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'None',
#     '가격', '가다', '가방', '감기', '거스름돈', '경찰', '경찰서', '계산', '고맙다', 
#     '공항', '관광', '괜찮다', '구경', '구급차', '기쁘다', '기차', '길', '나', '내리다', 
#     '너', '놀라다', '누구', '다치다', '달러', '당신', '도둑', '도착', '돕다', '두통', 
#     '마시다', '맛없다', '맛있다', '먹다', '메뉴', '모르다', '무엇', '물', '미안하다', '반창고', 
#     '방', '배고프다', '배탈', '버스', '병원', '부탁', '비싸다', '비자', '비행기', '사다', 
#     '사람', '사진', '생리', '수건', '숙소', '숟가락', '슬프다', '시장', '식당', '신고', 
#     '신용카드', '싫다', '싸다', '아래', '아프다', '안녕하세요', '알다', '약', '약국', '어디', 
#     '어떻게', '언제', '얼마', '없다', '여행', '열', '열쇠', '영수증', '예약', '오다', 
#     '오른쪽', '왼쪽', '우리', '위', '위치', '은행', '의사', '이거', '잃어버리다', '임신', 
#     '있다', '자다', '젓가락', '좋다', '주문', '주세요', '지갑', '지하철', '짐', '책', 
#     '최고', '출발', '친구', '타다', '택시', '팔다', '포장', '표', '할인', '현금', 
#     '화나다', '화장실', '환불', '휴지'
# ])
actions = np.array([
    '안녕하세요', '고맙다', '나', '너'
])

# --- [2. 모델 클래스] ---
class LSTMModel(nn.Module):
    def __init__(self, input_size=258, hidden_size1=64, hidden_size2=128, hidden_size3=64, num_classes=4):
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

# --- [3. 모델 로드] ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTMModel(num_classes=len(actions)).to(device)
try:
    model.load_state_dict(torch.load('final_model_test_without_none.pt', map_location=device))
    print("✅ 모델 로드 성공!")
except:
    print("❌ 모델 로드 실패: final_model_test_without_none.pt 파일이 있는지 확인하세요.")
    exit()
model.eval()

# --- [4. 설정 및 전처리] ---
sequence = [] 
sentence = [] 
threshold = 0.80
predictions_queue = deque(maxlen=5)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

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

# --- [★중요] 한글 그리기 함수 추가 ---
def put_korean_text(img, text, position, font_size=30, color=(255, 255, 255)):
    # 1. OpenCV 이미지(BGR)를 PIL 이미지(RGB)로 변환
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)

    # 2. 폰트 설정 (시스템에 있는 폰트 경로를 지정해야 함)
    # 윈도우: "malgun.ttf", 맥/리눅스: 폰트 파일 경로(예: "./NanumGothic.ttf")
    try:
        font = ImageFont.truetype("LG_Smart_UI-Regular.ttf", font_size) # 윈도우 기본 폰트
    except:
        # 폰트가 없으면 기본 폰트 사용 (한글 깨질 수 있음)
        # 리눅스라면 "NanumGothic.ttf" 등을 같은 폴더에 넣고 "NanumGothic.ttf"로 수정하세요.
        font = ImageFont.load_default() 
    
    # 3. 텍스트 그리기
    draw.text(position, text, font=font, fill=color)

    # 4. PIL 이미지를 다시 OpenCV 이미지(numpy array)로 변환
    return np.array(img_pil)

# --- [5. 메인 루프] ---
cap = cv2.VideoCapture(INPUT_VIDEO_PATH)

original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or np.isnan(fps): fps = 30.0

output_width = original_height
output_height = original_width

print(f"🎬 영상 처리 시작: {INPUT_VIDEO_PATH}")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (output_width, output_height))

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) 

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

        display_action = "None"

        if len(sequence) == 30:
            input_tensor = torch.FloatTensor(np.array(sequence)).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                conf, predicted_idx = torch.max(probabilities, 1)
                
                curr_action = actions[predicted_idx.item()]
                curr_conf = conf.item()

                predictions_queue.append(curr_action)

                if len(predictions_queue) == 5:
                    most_common_action, count = Counter(predictions_queue).most_common(1)[0]
                    
                    if count >= 3 and curr_conf >= threshold:
                        display_action = most_common_action
                        
                        # 문장 구성 로직 (필요시 사용)
                        if len(sentence) > 0:
                            if display_action != sentence[-1]:
                                sentence.append(display_action)
                        else:
                            sentence.append(display_action)
            
            if len(sentence) > 5:
                sentence = sentence[-5:]

        # --- [텍스트 출력 부분 수정됨] ---
        # 상단 바 그리기
        cv2.rectangle(image, (0,0), (output_width, 50), (245, 117, 16), -1)
        
        # 기존 cv2.putText 대신 위에서 만든 put_korean_text 함수 사용
        # display_action은 이제 '안녕하세요' 같은 한글 문자열입니다.
        image = put_korean_text(image, f'{display_action}', (10, 10), font_size=30, color=(255, 255, 255))
        
        # 문장 전체를 출력하고 싶다면 아래 주석 해제
        # full_sentence = ' '.join(sentence)
        # image = put_korean_text(image, full_sentence, (10, 50), font_size=20, color=(255, 255, 255))

        out.write(image)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\n✅ 완료! 결과 파일: {OUTPUT_VIDEO_PATH}")