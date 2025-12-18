import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
import os

# 설정
INPUT_VIDEO_PATH = '/home/t25331/v0.5src/ai/Raw_Videos_Mobile/test_video/test_video6.mp4'
MODEL_PATH = 'final_final_model.pt'

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

# 모델 클래스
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

# 키포인트 추출 (학습 시와 동일)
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

# 메인
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 디바이스: {device}")

    model = LSTMModel(num_classes=len(actions)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("✅ 모델 로드 완료")

    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 영상 열기 실패: {INPUT_VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    rotate_code = None
    if width > height:
        rotate_code = cv2.ROTATE_90_CLOCKWISE
        print("⚠️ 90도 회전 적용")

    sequence = []
    frame_idx = 0
    mp_holistic = mp.solutions.holistic

    print("\n" + "="*60)
    print("예측 확률 분석 시작...")
    print("="*60)

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)

            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]

            # 30프레임마다 예측
            if len(sequence) == 30 and frame_idx % 10 == 0:
                input_tensor = torch.FloatTensor(np.array(sequence)).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = torch.softmax(output, dim=1).squeeze(0).cpu().numpy()

                # 상위 5개 예측
                top5_indices = np.argsort(probabilities)[-5:][::-1]
                
                print(f"\n[Frame {frame_idx}] 예측 확률 Top 5:")
                for idx in top5_indices:
                    prob = probabilities[idx]
                    marker = "👈" if idx == top5_indices[0] else "  "
                    print(f"{marker} {actions[idx]:12s}: {prob*100:6.2f}%")
                
                # 경찰서와 당신의 확률 비교
                경찰서_idx = np.where(actions == '경찰서')[0][0]
                당신_idx = np.where(actions == '당신')[0][0]
                print(f"\n   📊 경찰서: {probabilities[경찰서_idx]*100:.2f}%")
                print(f"   📊 당신:   {probabilities[당신_idx]*100:.2f}%")
                print("-" * 60)

            frame_idx += 1

    cap.release()
    print("\n✅ 분석 완료!")

if __name__ == "__main__":
    main()

