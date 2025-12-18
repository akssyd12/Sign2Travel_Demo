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
from PIL import ImageFont, ImageDraw, Image

# --- [1] 설정 ---
INPUT_VIDEO_PATH = '/home/t25331/v0.5src/ai/Raw_Videos_Mobile/test_video/test_video7.mp4'
OUTPUT_VIDEO_PATH = 'result_video/result_video_sliding_window_v2.mp4'
MODEL_PATH = 'improved_model.pt'  # 또는 'final_final_model.pt'

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

# 파라미터
WINDOW_SIZE = 75      # 최근 75프레임 (2.5초 @ 30fps)
SEQUENCE_LENGTH = 60  # 샘플링된 프레임 수 (학습 시와 동일)
CONFIDENCE_THRESHOLD = 0.7  # 예측 신뢰도 임계값 (높임: 0.5 → 0.7)
NONE_CLASS_INDEX = len(actions) - 1  # 'None' 클래스 인덱스
MOTION_THRESHOLD = 0.01  # 모션 임계값 (가만히 있을 때 감지)

# --- [2] 모델 클래스 ---
class ImprovedLSTMModel(nn.Module):
    def __init__(self, num_classes, input_size=258, hidden_size1=128, hidden_size2=256, hidden_size3=128, dropout_rate=0.3):
        super(ImprovedLSTMModel, self).__init__()
        
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True, bidirectional=False)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True, bidirectional=False)
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True, bidirectional=False)
        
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
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        x = self.fc3(x)
        return x

# 기존 모델 구조도 지원 (final_final_model.pt용)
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

# --- [4] 모션 계산 함수 ---
def calculate_motion(keypoints_sequence, window_size=10):
    """
    키포인트 변화량(모션) 계산
    """
    if len(keypoints_sequence) < window_size + 1:
        return 0.0
    
    # 최근 window_size 프레임의 평균 모션
    motions = []
    for i in range(max(0, len(keypoints_sequence) - window_size), len(keypoints_sequence) - 1):
        if i + 1 < len(keypoints_sequence):
            motion = np.linalg.norm(keypoints_sequence[i + 1] - keypoints_sequence[i])
            motions.append(motion)
    
    return np.mean(motions) if motions else 0.0

# --- [5] 최근 75프레임에서 60프레임 샘플링 및 예측 함수 ---
def predict_from_recent_frames(model, keypoints_sequence, scaler=None, device='cuda', debug=False):
    """
    최근 75프레임에서 60프레임을 샘플링하여 예측
    
    ✅ 학습 시와 동일한 전처리:
    - 최근 75프레임 구간을 np.linspace로 60프레임으로 균일 샘플링
    - 학습 시 keypoint_extract_60_frames.py와 동일한 방식
    
    Args:
        model: 학습된 모델
        keypoints_sequence: 전체 키포인트 시퀀스 (N, features)
        scaler: 데이터 정규화용 scaler (있으면 사용)
        device: 사용할 디바이스
        debug: 디버깅 정보 출력 여부
    
    Returns:
        action: 예측된 동작
        confidence: 예측 신뢰도
        top_predictions: 상위 3개 예측 (디버깅용)
    """
    total_frames = len(keypoints_sequence)
    
    # 모션 계산 (가만히 있는지 확인)
    motion = calculate_motion(keypoints_sequence)
    if motion < MOTION_THRESHOLD and total_frames >= 30:
        # 가만히 있으면 "대기" 반환
        if debug:
            print(f"    모션 낮음 ({motion:.4f} < {MOTION_THRESHOLD}): 대기")
        return "대기", 0.0, []
    
    if total_frames < WINDOW_SIZE:
        # 프레임이 75개보다 적으면 전체 프레임 사용
        window_start = 0
        window_end = total_frames - 1
    else:
        # 최근 75프레임 사용
        window_start = total_frames - WINDOW_SIZE
        window_end = total_frames - 1
    
    # ✅ 학습 시와 동일한 전처리: 75프레임 구간에서 60프레임을 균일 샘플링
    sample_indices = np.linspace(window_start, window_end, num=SEQUENCE_LENGTH)
    sample_indices = np.round(sample_indices).astype(int)
    sample_indices = np.clip(sample_indices, 0, total_frames - 1)
    
    # 샘플링된 인덱스로 키포인트 추출
    window = [keypoints_sequence[idx] for idx in sample_indices]
    
    if len(window) < SEQUENCE_LENGTH:
        return "대기", 0.0, []
    
    # 텐서 변환
    input_tensor = torch.FloatTensor(np.array([window])).to(device)
    
    # 정규화 적용 (학습 시 사용한 scaler가 있다면)
    if scaler is not None:
        input_reshaped = input_tensor.cpu().numpy().reshape(-1, input_tensor.shape[-1])
        input_normalized = scaler.transform(input_reshaped)
        input_tensor = torch.FloatTensor(input_normalized.reshape(input_tensor.shape)).to(device)
    
    # 예측
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
        
        # 상위 3개 예측 추출 (디버깅용)
        top3_probs, top3_indices = torch.topk(probabilities, k=min(3, len(actions)), dim=1)
        top_predictions = []
        for i in range(top3_indices.shape[1]):
            idx = top3_indices[0][i].item()
            prob = top3_probs[0][i].item()
            top_predictions.append({
                'action': actions[idx],
                'confidence': prob,
                'index': idx
            })
        
        conf_tensor, predicted_idx = torch.max(probabilities, 1)
        
        confidence = conf_tensor.item()
        action = actions[predicted_idx.item()]
        action_idx = predicted_idx.item()
        
        # None 클래스는 무조건 "대기"로 처리
        if action_idx == NONE_CLASS_INDEX:
            if debug:
                print(f"    None 클래스 감지: 대기로 처리")
            return "대기", 0.0, top_predictions
        
        # 신뢰도가 임계값 미만이면 "대기"
        if confidence < CONFIDENCE_THRESHOLD:
            if debug:
                print(f"    신뢰도 낮음 ({confidence:.3f} < {CONFIDENCE_THRESHOLD}): 대기")
            return "대기", 0.0, top_predictions
        
        if debug:
            print(f"    예측: {action} (신뢰도: {confidence:.3f})")
            top3_str = [(p['action'], f"{p['confidence']:.3f}") for p in top_predictions]
            print(f"    상위 3개: {top3_str}")
    
    return action, confidence, top_predictions

# --- [5] 메인 실행 함수 ---
def run():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 디바이스: {device}")

    # 모델 로드
    if not os.path.exists(MODEL_PATH):
        print(f"❌ {MODEL_PATH} 파일 없음")
        return
    
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    
    # 모델 구조 결정 (checkpoint에 따라)
    if 'model_state_dict' in checkpoint:
        model = ImprovedLSTMModel(num_classes=len(actions)).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        scaler = checkpoint.get('scaler', None)
        print("✅ Improved 모델 로드 성공!")
    else:
        # 기존 모델 구조
        model = LSTMModel(num_classes=len(actions)).to(device)
        model.load_state_dict(checkpoint)
        scaler = None
        print("✅ 기존 모델 로드 성공!")
    
    model.eval()

    # 영상 열기
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 영상 열기 실패: {INPUT_VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or np.isnan(fps):
        fps = 30

    # 회전 보정
    rotate_code = None
    if width > height:
        print("⚠️ 90도 회전 적용")
        rotate_code = cv2.ROTATE_90_CLOCKWISE
        width, height = height, width

    # =======================
    # 1단계: 전체 영상에서 키포인트 추출
    # =======================
    print("📹 영상 분석 중... 키포인트 추출 시작")
    
    keypoints_sequence = []
    frames = []
    
    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)
            
            frames.append(frame.copy())
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            
            # 키포인트 추출
            keypoints = extract_keypoints(results)
            keypoints_sequence.append(keypoints)
    
    cap.release()
    
    total_frames = len(keypoints_sequence)
    print(f"✅ 키포인트 추출 완료: {total_frames}프레임")
    
    # =======================
    # 2단계: 각 프레임마다 최근 75프레임에서 예측
    # =======================
    print(f"🔍 각 프레임마다 최근 {WINDOW_SIZE}프레임에서 {SEQUENCE_LENGTH}프레임 샘플링하여 예측...")
    print(f"   설정: 신뢰도 임계값={CONFIDENCE_THRESHOLD}, 모션 임계값={MOTION_THRESHOLD}")
    
    predictions = []
    for frame_idx in range(total_frames):
        # 현재 프레임까지의 키포인트 시퀀스
        current_sequence = keypoints_sequence[:frame_idx + 1]
        
        # 최근 75프레임에서 60프레임 샘플링하여 예측
        # 75프레임이 모이기 전까지는 예측하지 않음
        if len(current_sequence) < WINDOW_SIZE:
            predictions.append({
                'frame': frame_idx,
                'action': '대기',
                'confidence': 0.0,
                'top_predictions': []
            })
            continue
        
        # 디버깅: 특정 프레임에서만 상세 정보 출력
        debug_mode = (frame_idx % 30 == 0) or (frame_idx < 5)  # 30프레임마다 또는 처음 5프레임
        
        action, confidence, top_predictions = predict_from_recent_frames(
            model, current_sequence, scaler, device, debug=debug_mode
        )
        
        predictions.append({
            'frame': frame_idx,
            'action': action,
            'confidence': confidence,
            'top_predictions': top_predictions
        })
        
        # 진행 상황 출력 (30프레임마다)
        if (frame_idx + 1) % 30 == 0 or frame_idx == total_frames - 1:
            print(f"  진행: {frame_idx + 1}/{total_frames} 프레임 - 현재 예측: {action} ({confidence:.3f})")
    
    print(f"✅ 예측 완료: {total_frames}개 프레임")
    
    # =======================
    # 3단계: 결과 영상 생성
    # =======================
    print("\n🎬 결과 영상 생성 중...")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
    
    # 키포인트 그리기를 위한 holistic 재생성
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for frame_idx, frame in enumerate(frames):
            # 현재 프레임의 예측 결과
            pred = predictions[frame_idx]
            current_action = pred['action']
            current_confidence = pred['confidence']
            
            # 키포인트 그리기
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            
            # 화면 출력
            # 1. 상단 바 (현재 예측 단어)
            cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
            display_text = f'{current_action} : {current_confidence:.2f}'
            image = put_text_on_image(image, display_text, (10, 5), font_size=30)
            
            # 2. 프레임 번호 표시
            frame_text = f'Frame: {frame_idx + 1}/{total_frames}'
            image = put_text_on_image(image, frame_text, (width-200, 5), font_size=20, color=(200,200,200))
            
            out.write(image)
    
    out.release()
    
    # 최종 예측 결과 요약
    print(f"\n✅ 완료! 결과 파일: {OUTPUT_VIDEO_PATH}")
    print(f"\n📊 예측 결과 요약:")
    
    # 대기 제외한 예측만 집계
    action_counts = {}
    action_confidences = {}
    
    for pred in predictions:
        action = pred['action']
        confidence = pred['confidence']
        
        if action not in ['대기', 'None'] and confidence >= CONFIDENCE_THRESHOLD:
            if action not in action_counts:
                action_counts[action] = 0
                action_confidences[action] = []
            action_counts[action] += 1
            action_confidences[action].append(confidence)
    
    if action_counts:
        print("  인식된 동작:")
        for action, count in sorted(action_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_frames) * 100
            avg_conf = np.mean(action_confidences[action])
            print(f"    - {action}: {count}프레임 ({percentage:.1f}%), 평균 신뢰도: {avg_conf:.3f}")
    else:
        print("  ⚠️ 인식된 동작 없음 (신뢰도 임계값 미달 또는 모두 '대기')")
        print(f"\n  디버깅 정보:")
        print(f"    - 신뢰도 임계값: {CONFIDENCE_THRESHOLD}")
        print(f"    - 모션 임계값: {MOTION_THRESHOLD}")
        
        # 상위 예측들 확인
        if len(predictions) > 0 and len(predictions[-1].get('top_predictions', [])) > 0:
            print(f"    - 마지막 프레임 상위 3개 예측:")
            for i, top_pred in enumerate(predictions[-1]['top_predictions'][:3], 1):
                print(f"      {i}. {top_pred['action']}: {top_pred['confidence']:.3f}")

if __name__ == "__main__":
    run()

