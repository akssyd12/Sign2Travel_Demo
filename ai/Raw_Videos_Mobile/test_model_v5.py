import os
# OpenCV가 GUI 백엔드를 사용하지 않도록 설정 (서버 환경용)
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['DISPLAY'] = ''

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mediapipe as mp
from collections import deque, Counter
from PIL import ImageFont, ImageDraw, Image

# --- [1] 설정 ---
INPUT_VIDEO_PATH = '/home/t25331/v0.5src/ai/Raw_Videos_Mobile/test_video/test_video6.mp4'
OUTPUT_VIDEO_PATH = 'result_video/result_video_v5.mp4'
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

# --- [3] 유틸리티 함수 (학습 시와 동일한 정규화 로직) ---
def extract_keypoints(results):
    """
    학습 시 사용한 keypoint_extract_updated.py와 동일한 정규화 로직
    """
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
        pose_data = np.array(pose_row).flatten()
    else:
        pose_data = np.zeros(33 * 4)

    def normalize_hand(landmarks):
        if not landmarks:
            return np.zeros(21 * 3)
        row = []
        for res in landmarks.landmark:
            norm_x = (res.x - center_x) / shoulder_width if pose else 0
            norm_y = (res.y - center_y) / shoulder_width if pose else 0
            row.extend([norm_x, norm_y, res.z])
        return np.array(row).flatten()

    lh = normalize_hand(results.left_hand_landmarks)
    rh = normalize_hand(results.right_hand_landmarks)
    return np.concatenate([pose_data, lh, rh])

def put_text_on_image(img, text, position, font_size=30, color=(255, 255, 255)):
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("LG_Smart_UI-Regular.ttf", font_size) 
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return np.array(img_pil)

# --- [4] 메인 실행 함수 ---
def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 디바이스: {device}")

    model = LSTMModel(num_classes=len(actions)).to(device)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("✅ 모델 로드 성공!")
    else:
        print(f"❌ {MODEL_PATH} 파일 없음")
        return

    model.eval()

    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 영상 열기 실패: {INPUT_VIDEO_PATH}")
        return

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

    # =======================
    # 제공 코드 방식 파라미터 설정
    # =======================
    sequence = []
    sentence = []
    threshold = 0.8  # 정확도 임계값
    
    # 예측 안정화를 위한 큐 (최근 5개 저장)
    predictions_queue = deque(maxlen=5)

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    print(f"🎬 영상 분석 시작... ({width}x{height})")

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

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # 키포인트 추출
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]

            predicted_action = "대기"
            confidence = 0.0

            # =======================
            # 제공 코드 방식: 매 프레임 예측 + 단순 다수결
            # =======================
            if len(sequence) == 30:
                input_tensor = torch.FloatTensor(np.array(sequence)).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = F.softmax(output, dim=1)
                    conf_tensor, predicted_idx = torch.max(probabilities, 1)
                    
                    curr_confidence = conf_tensor.item()
                    curr_action = actions[predicted_idx.item()]

                    # [핵심] 예측값 큐에 추가
                    predictions_queue.append(curr_action)

                    # 큐가 꽉 찼을 때(5프레임 모였을 때) 다수결 로직 수행
                    if len(predictions_queue) == 5:
                        most_common_action, count = Counter(predictions_queue).most_common(1)[0]
                        
                        # 5개 중 3개 이상 동일하고, 현재 프레임의 정확도가 높을 때만 인정
                        if count >= 3 and curr_confidence > threshold:
                            predicted_action = most_common_action
                            confidence = curr_confidence
                            
                            if len(sentence) > 0:
                                if predicted_action != sentence[-1]:
                                    sentence.append(predicted_action)
                            else:
                                sentence.append(predicted_action)

                if len(sentence) > 5:
                    sentence = sentence[-5:]

            # --- 화면 출력 ---
            # 1. 상단 바 (현재 확정된 인식 단어)
            cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
            
            display_text = f'{predicted_action} : {confidence:.2f}'
            image = put_text_on_image(image, display_text, (10, 5), font_size=30)

            # 2. 하단 바 (누적 문장)
            cv2.rectangle(image, (0, 40), (width, 80), (200, 200, 200), -1)
            
            sentence_text = ' '.join(sentence)
            image = put_text_on_image(image, sentence_text, (10, 45), font_size=25, color=(0,0,0))
            
            # 파일 저장
            out.write(image)
            
            # 실시간 화면 표시는 서버 환경에서는 비활성화
            # GUI 환경이 필요한 경우 주석을 해제하세요
            # try:
            #     cv2.imshow('Video Analysis', image)
            #     if cv2.waitKey(1) & 0xFF == ord('q'):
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

if __name__ == "__main__":
    run()

