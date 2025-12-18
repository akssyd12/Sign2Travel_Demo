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
OUTPUT_VIDEO_PATH = 'result_video/result_video_sliding_window.mp4'
MODEL_PATH = 'improved_model.pt'  # 또는 'final_final_model.pt'

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

# 슬라이딩 윈도우 파라미터
# ✅ 학습 시와 동일한 시간 스케일: 2.5초 구간을 60프레임으로 샘플링
WINDOW_SIZE = 75      # 윈도우 크기 (2.5초 = 75프레임 @ 30fps, 학습 시와 동일)
SEQUENCE_LENGTH = 60  # 최종 샘플링된 프레임 수 (학습 시 사용한 sequence_length)
WINDOW_STRIDE = 30    # 윈도우 이동 간격 (30프레임 = 1초 @ 30fps)
CONFIDENCE_THRESHOLD = 0.5  # 예측 신뢰도 임계값 (0.75에서 0.5로 낮춤)
MIN_CONSECUTIVE_WINDOWS = 2  # 연속된 윈도우에서 같은 단어가 나와야 확정
NONE_CLASS_INDEX = len(actions) - 1  # 'None' 클래스 인덱스

# 모션 기반 세그먼테이션 파라미터
MOTION_THRESHOLD_HIGH = 0.02   # 동작 시작 임계값 (키포인트 변화량)
MOTION_THRESHOLD_LOW = 0.005   # 동작 종료 임계값 (키포인트 변화량)
MOTION_WINDOW_SIZE = 5         # 모션 계산용 윈도우 크기 (프레임)
MIN_ACTION_DURATION = 15       # 최소 동작 지속 프레임 수
MAX_ACTION_DURATION = 150      # 최대 동작 지속 프레임 수 (5초)
STABLE_DURATION = 10           # 모션이 낮게 유지되어야 하는 프레임 수 (동작 종료 판단)

# --- [2] 모델 클래스 (기존 모델 구조 사용) ---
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

# --- [4] 모션 기반 세그먼테이션 함수 ---
def calculate_motion(keypoints_sequence, frame_idx, window_size=MOTION_WINDOW_SIZE):
    """
    키포인트 변화량(모션) 계산
    
    Args:
        keypoints_sequence: 전체 키포인트 시퀀스
        frame_idx: 현재 프레임 인덱스
        window_size: 모션 계산용 윈도우 크기
    
    Returns:
        motion: 키포인트 변화량 (스칼라 값)
    """
    if frame_idx < window_size or frame_idx >= len(keypoints_sequence) - 1:
        return 0.0
    
    # 현재 프레임과 이전 프레임들의 키포인트 차이 계산
    current_kp = keypoints_sequence[frame_idx]
    prev_kp = keypoints_sequence[frame_idx - window_size]
    
    # 유클리드 거리 계산 (키포인트 변화량)
    motion = np.linalg.norm(current_kp - prev_kp)
    
    return motion

def detect_action_segments(keypoints_sequence):
    """
    모션 기반으로 동작 구간 감지
    
    Args:
        keypoints_sequence: 전체 키포인트 시퀀스
    
    Returns:
        segments: 동작 구간 리스트 [(start_frame, end_frame), ...]
    """
    total_frames = len(keypoints_sequence)
    segments = []
    
    # 각 프레임의 모션 계산
    motions = []
    for i in range(total_frames):
        motion = calculate_motion(keypoints_sequence, i)
        motions.append(motion)
    
    # 적응형 임계값 계산 (전체 모션의 상위 30%를 동작으로 판단)
    if len(motions) > 0:
        sorted_motions = sorted(motions, reverse=True)
        adaptive_threshold_high = sorted_motions[int(len(motions) * 0.3)] if len(sorted_motions) > 0 else MOTION_THRESHOLD_HIGH
        adaptive_threshold_low = max(adaptive_threshold_high * 0.3, MOTION_THRESHOLD_LOW)
    else:
        adaptive_threshold_high = MOTION_THRESHOLD_HIGH
        adaptive_threshold_low = MOTION_THRESHOLD_LOW
    
    # 동작 구간 감지
    in_action = False
    action_start = None
    stable_count = 0
    
    for i in range(total_frames):
        motion = motions[i]
        
        if not in_action:
            # 동작 시작 감지
            if motion > adaptive_threshold_high:
                in_action = True
                action_start = i
                stable_count = 0
        else:
            # 동작 종료 감지
            if motion < adaptive_threshold_low:
                stable_count += 1
                if stable_count >= STABLE_DURATION:
                    # 동작 종료
                    action_end = i - STABLE_DURATION
                    duration = action_end - action_start
                    
                    # 최소/최대 지속 시간 체크
                    if MIN_ACTION_DURATION <= duration <= MAX_ACTION_DURATION:
                        segments.append((action_start, action_end))
                    
                    in_action = False
                    action_start = None
                    stable_count = 0
            else:
                stable_count = 0
    
    # 마지막 동작이 끝나지 않은 경우
    if in_action and action_start is not None:
        action_end = total_frames - 1
        duration = action_end - action_start
        if MIN_ACTION_DURATION <= duration <= MAX_ACTION_DURATION:
            segments.append((action_start, action_end))
    
    return segments, motions

# --- [5] 모션 기반 세그먼테이션 예측 함수 ---
def predict_with_motion_segmentation(model, keypoints_sequence, segments, scaler=None, device='cuda'):
    """
    모션 기반 세그먼테이션으로 동작 구간을 나누고, 각 구간에서 최빈값 확정
    
    ✅ 핵심 로직:
    1. 모션으로 감지된 동작 구간마다
    2. 해당 구간 내에서 슬라이딩 윈도우로 예측 수행
    3. 구간 내 모든 예측을 모아서 최빈값 1개만 확정
    4. "가방 잃어버리다 경찰서 어디" 같은 깔끔한 리스트 생성
    
    Args:
        model: 학습된 모델
        keypoints_sequence: 전체 키포인트 시퀀스
        segments: 동작 구간 리스트 [(start_frame, end_frame), ...]
        scaler: 데이터 정규화용 scaler
        device: 사용할 디바이스
    
    Returns:
        confirmed_actions: 확정된 동작 리스트 [(start_frame, end_frame, action, confidence), ...]
        frame_predictions: 매 프레임 예측 (파란 바용) [(frame_idx, action, confidence), ...]
    """
    total_frames = len(keypoints_sequence)
    confirmed_actions = []
    frame_predictions = []  # 매 프레임 예측 (파란 바용)
    
    # 각 동작 구간마다 예측 수행
    for seg_idx, (seg_start, seg_end) in enumerate(segments, 1):
        segment_predictions = []
        segment_duration = seg_end - seg_start
        print(f"\n  [구간 {seg_idx}] {seg_start}~{seg_end}프레임 ({segment_duration}프레임, {segment_duration/30:.2f}초)")
        
        # 동작 구간이 WINDOW_SIZE보다 작으면 전체 구간 사용
        if segment_duration < WINDOW_SIZE:
            # 짧은 구간: 전체 구간을 60프레임으로 샘플링
            window_start = seg_start
            window_end = seg_end - 1
            
            sample_indices = np.linspace(window_start, window_end, num=SEQUENCE_LENGTH)
            sample_indices = np.round(sample_indices).astype(int)
            sample_indices = np.clip(sample_indices, 0, total_frames - 1)
            
            window = [keypoints_sequence[idx] for idx in sample_indices]
            
            if len(window) >= SEQUENCE_LENGTH:
                # 텐서 변환 및 정규화
                input_tensor = torch.FloatTensor(np.array([window])).to(device)
                
                if scaler is not None:
                    input_reshaped = input_tensor.cpu().numpy().reshape(-1, input_tensor.shape[-1])
                    input_normalized = scaler.transform(input_reshaped)
                    input_tensor = torch.FloatTensor(input_normalized.reshape(input_tensor.shape)).to(device)
                
                # 예측
                model.eval()
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = F.softmax(output, dim=1)
                    conf_tensor, predicted_idx = torch.max(probabilities, 1)
                    
                    confidence = conf_tensor.item()
                    action = actions[predicted_idx.item()]
                    action_idx = predicted_idx.item()
                    
                    if action_idx == NONE_CLASS_INDEX:
                        confidence = 0.0
                        action = 'None'
                    
                    segment_predictions.append({
                        'action': action,
                        'confidence': confidence,
                        'frame': seg_start,
                        'action_idx': action_idx
                    })
        else:
            # 긴 구간: 슬라이딩 윈도우로 예측
            for start_idx in range(seg_start, max(seg_start, seg_end - WINDOW_SIZE + 1), WINDOW_STRIDE):
                end_idx = min(start_idx + WINDOW_SIZE, seg_end)
                
                if end_idx - start_idx < WINDOW_SIZE // 2:  # 너무 짧은 구간은 스킵
                    continue
                
                # 75프레임 구간을 60프레임으로 샘플링 (학습 시와 동일)
                window_start = start_idx
                window_end = end_idx - 1
                
                sample_indices = np.linspace(window_start, window_end, num=SEQUENCE_LENGTH)
                sample_indices = np.round(sample_indices).astype(int)
                sample_indices = np.clip(sample_indices, 0, total_frames - 1)
                
                window = [keypoints_sequence[idx] for idx in sample_indices]
                
                if len(window) < SEQUENCE_LENGTH:
                    continue
                
                # 텐서 변환 및 정규화
                input_tensor = torch.FloatTensor(np.array([window])).to(device)
                
                if scaler is not None:
                    input_reshaped = input_tensor.cpu().numpy().reshape(-1, input_tensor.shape[-1])
                    input_normalized = scaler.transform(input_reshaped)
                    input_tensor = torch.FloatTensor(input_normalized.reshape(input_tensor.shape)).to(device)
                
                # 예측
                model.eval()
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = F.softmax(output, dim=1)
                    conf_tensor, predicted_idx = torch.max(probabilities, 1)
                    
                    confidence = conf_tensor.item()
                    action = actions[predicted_idx.item()]
                    action_idx = predicted_idx.item()
                    
                    # None 클래스는 신뢰도 낮게 처리
                    if action_idx == NONE_CLASS_INDEX:
                        confidence = 0.0
                        action = 'None'
                    
                    # 모든 예측 수집 (디버깅용)
                    segment_predictions.append({
                        'action': action,
                        'confidence': confidence,
                        'frame': start_idx,
                        'action_idx': action_idx
                    })
        
        # 동작 구간 내 예측이 있으면 최빈값 확정
        print(f"    예측 수행 결과: {len(segment_predictions)}개")
        if len(segment_predictions) > 0:
            # 디버깅: 예측 결과 출력
            print(f"  구간 [{seg_start}~{seg_end}]: {len(segment_predictions)}개 예측")
            for pred in segment_predictions[:5]:  # 처음 5개만 출력
                print(f"    - {pred['action']}: {pred['confidence']:.3f}")
            
            # 신뢰도가 임계값 이상이고 None이 아닌 예측만 필터링
            valid_predictions = [p for p in segment_predictions 
                               if p['confidence'] >= CONFIDENCE_THRESHOLD and p['action'] != 'None']
            
            if len(valid_predictions) == 0:
                print(f"    ⚠️ 임계값({CONFIDENCE_THRESHOLD}) 이상인 예측 없음")
                pred_strs = [f"{p['action']}:{p['confidence']:.3f}" for p in segment_predictions[:3]]
                print(f"    전체 예측 신뢰도: {pred_strs}")
                continue
            
            # 최빈값 찾기 (valid_predictions 사용)
            action_counts = Counter([p['action'] for p in valid_predictions])
            most_common_action, count = action_counts.most_common(1)[0]
            
            # 평균 신뢰도 계산 (valid_predictions 사용)
            action_confidences = [p['confidence'] for p in valid_predictions if p['action'] == most_common_action]
            avg_confidence = np.mean(action_confidences) if action_confidences else 0.0
            
            # 확정된 동작 추가
            confirmed_actions.append({
                'start_frame': seg_start,
                'end_frame': seg_end,
                'action': most_common_action,
                'confidence': avg_confidence,
                'prediction_count': count
            })
            print(f"    ✅ 확정: {most_common_action} (신뢰도: {avg_confidence:.3f}, 예측수: {count}개)")
        else:
            print(f"    ⚠️ 예측이 수행되지 않음 (구간이 너무 짧거나 윈도우가 맞지 않음)")
    
    # 매 프레임 예측 (파란 바용) - 슬라이딩 윈도우로 전체 영상 예측
    for start_idx in range(0, total_frames - WINDOW_SIZE + 1, WINDOW_STRIDE):
        end_idx = min(start_idx + WINDOW_SIZE, total_frames)
        
        window_start = start_idx
        window_end = end_idx - 1
        
        sample_indices = np.linspace(window_start, window_end, num=SEQUENCE_LENGTH)
        sample_indices = np.round(sample_indices).astype(int)
        sample_indices = np.clip(sample_indices, 0, total_frames - 1)
        
        window = [keypoints_sequence[idx] for idx in sample_indices]
        
        if len(window) < SEQUENCE_LENGTH:
            continue
        
        input_tensor = torch.FloatTensor(np.array([window])).to(device)
        
        if scaler is not None:
            input_reshaped = input_tensor.cpu().numpy().reshape(-1, input_tensor.shape[-1])
            input_normalized = scaler.transform(input_reshaped)
            input_tensor = torch.FloatTensor(input_normalized.reshape(input_tensor.shape)).to(device)
        
        model.eval()
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)
            conf_tensor, predicted_idx = torch.max(probabilities, 1)
            
            confidence = conf_tensor.item()
            action = actions[predicted_idx.item()]
            
            # 중간 프레임에 예측 결과 저장
            mid_frame = (start_idx + end_idx) // 2
            frame_predictions.append({
                'frame': mid_frame,
                'action': action,
                'confidence': confidence
            })
    
    return confirmed_actions, frame_predictions

# --- [6] 슬라이딩 윈도우 예측 함수 (기존 유지) ---
def predict_sliding_windows(model, keypoints_sequence, scaler=None, device='cuda'):
    """
    슬라이딩 윈도우 방식으로 예측 수행
    
    ✅ 학습 시와 정확히 동일한 시간 스케일 적용:
    - 윈도우 크기: 75프레임 (2.5초 @ 30fps)
    - 샘플링: 75프레임 구간을 np.linspace로 60프레임으로 균일 샘플링
    - 학습 시 keypoint_extract_60_frames.py와 동일한 방식
    
    Args:
        model: 학습된 모델
        keypoints_sequence: 전체 키포인트 시퀀스 (N, features)
        scaler: 데이터 정규화용 scaler (있으면 사용)
        device: 사용할 디바이스
    
    Returns:
        predictions: 각 윈도우의 예측 결과 리스트 [(start_frame, end_frame, action, confidence), ...]
    """
    predictions = []
    total_frames = len(keypoints_sequence)
    
    # 슬라이딩 윈도우로 예측
    # ✅ 학습 시와 동일: 75프레임 구간을 60프레임으로 샘플링
    for start_idx in range(0, total_frames - WINDOW_SIZE + 1, WINDOW_STRIDE):
        end_idx = start_idx + WINDOW_SIZE  # 75프레임 구간
        
        # ✅ 학습 시와 동일한 전처리: 75프레임 구간에서 60프레임을 균일 샘플링
        # 학습 시: 2.5초(75프레임) 구간을 np.linspace로 60프레임으로 샘플링
        # 테스트 시: 동일하게 75프레임 구간을 60프레임으로 샘플링
        window_start = start_idx
        window_end = end_idx - 1  # end_idx는 포함하지 않음 (0-based indexing)
        
        # np.linspace로 정확히 SEQUENCE_LENGTH개 인덱스 생성 (균일 샘플링)
        # 75프레임 구간을 60프레임으로 압축 (학습 시와 동일한 시간 스케일)
        sample_indices = np.linspace(window_start, window_end, num=SEQUENCE_LENGTH)
        sample_indices = np.round(sample_indices).astype(int)
        sample_indices = np.clip(sample_indices, 0, total_frames - 1)
        
        # 샘플링된 인덱스로 키포인트 추출
        window = [keypoints_sequence[idx] for idx in sample_indices]
        
        if len(window) < SEQUENCE_LENGTH:
            continue
        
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
            conf_tensor, predicted_idx = torch.max(probabilities, 1)
            
            confidence = conf_tensor.item()
            action = actions[predicted_idx.item()]
            action_idx = predicted_idx.item()
            
            # None 클래스는 신뢰도 낮게 처리
            if action_idx == NONE_CLASS_INDEX:
                confidence = 0.0
            
            predictions.append({
                'start_frame': start_idx,
                'end_frame': end_idx,
                'action': action,
                'confidence': confidence,
                'action_idx': action_idx
            })
    
    return predictions

# --- [5] 연속된 예측 통합 함수 ---
def merge_consecutive_predictions(predictions):
    """
    연속된 윈도우에서 같은 단어가 나오면 하나로 통합
    
    Args:
        predictions: predict_sliding_windows의 결과
    
    Returns:
        merged: 통합된 예측 결과 [(start_frame, end_frame, action, avg_confidence), ...]
    """
    if not predictions:
        return []
    
    merged = []
    current_action = None
    current_start = None
    current_end = None
    current_confidences = []
    
    for pred in predictions:
        # 신뢰도가 임계값 이상이고 None이 아닌 경우만 고려
        if pred['confidence'] >= CONFIDENCE_THRESHOLD and pred['action'] != 'None':
            if pred['action'] == current_action:
                # 같은 동작이 연속됨
                current_end = pred['end_frame']
                current_confidences.append(pred['confidence'])
            else:
                # 다른 동작 시작
                # 이전 동작 저장 (최소 연속 윈도우 개수 체크)
                if current_action is not None and len(current_confidences) >= MIN_CONSECUTIVE_WINDOWS:
                    avg_confidence = np.mean(current_confidences)
                    merged.append({
                        'start_frame': current_start,
                        'end_frame': current_end,
                        'action': current_action,
                        'confidence': avg_confidence,
                        'window_count': len(current_confidences)
                    })
                
                # 새 동작 시작
                current_action = pred['action']
                current_start = pred['start_frame']
                current_end = pred['end_frame']
                current_confidences = [pred['confidence']]
        else:
            # 신뢰도 낮거나 None인 경우, 이전 동작 종료
            if current_action is not None and len(current_confidences) >= MIN_CONSECUTIVE_WINDOWS:
                avg_confidence = np.mean(current_confidences)
                merged.append({
                    'start_frame': current_start,
                    'end_frame': current_end,
                    'action': current_action,
                    'confidence': avg_confidence,
                    'window_count': len(current_confidences)
                })
            
            current_action = None
            current_start = None
            current_end = None
            current_confidences = []
    
    # 마지막 동작 저장
    if current_action is not None and len(current_confidences) >= MIN_CONSECUTIVE_WINDOWS:
        avg_confidence = np.mean(current_confidences)
        merged.append({
            'start_frame': current_start,
            'end_frame': current_end,
            'action': current_action,
            'confidence': avg_confidence,
            'window_count': len(current_confidences)
        })
    
    return merged

# --- [6] 메인 실행 함수 ---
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
    # 2단계: 모션 기반 세그먼테이션 (동작 구간 감지)
    # =======================
    print("🔍 모션 기반 세그먼테이션 시작... (동작 구간 감지)")
    segments, motions = detect_action_segments(keypoints_sequence)
    print(f"✅ 동작 구간 감지 완료: {len(segments)}개 구간")
    
    for i, (seg_start, seg_end) in enumerate(segments, 1):
        start_sec = seg_start / fps
        end_sec = seg_end / fps
        duration = (seg_end - seg_start) / fps
        print(f"  구간 {i}: {start_sec:.2f}초 ~ {end_sec:.2f}초 (지속: {duration:.2f}초)")
    
    # =======================
    # 3단계: 각 동작 구간에서 예측 및 최빈값 확정
    # =======================
    print(f"\n🔍 각 동작 구간에서 예측 수행 중...")
    confirmed_actions, frame_predictions = predict_with_motion_segmentation(
        model, keypoints_sequence, segments, scaler, device
    )
    print(f"✅ 예측 완료: {len(confirmed_actions)}개 동작 확정")
    
    # 결과 출력
    print("\n📝 확정된 동작 (최빈값):")
    for i, pred in enumerate(confirmed_actions, 1):
        start_sec = pred['start_frame'] / fps
        end_sec = pred['end_frame'] / fps
        print(f"  {i}. {pred['action']} ({start_sec:.2f}초 ~ {end_sec:.2f}초, 신뢰도: {pred['confidence']:.3f}, 예측수: {pred['prediction_count']}개)")
    
    # =======================
    # 4단계: 결과 영상 생성
    # =======================
    print("\n🎬 결과 영상 생성 중...")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
    
    # 확정된 동작 리스트 생성 (최빈값)
    sentence = []
    for pred in confirmed_actions:
        if len(sentence) == 0 or sentence[-1] != pred['action']:
            sentence.append(pred['action'])
    
    # 매 프레임 예측을 딕셔너리로 변환 (빠른 검색용)
    frame_pred_dict = {fp['frame']: fp for fp in frame_predictions}
    
    # 키포인트 그리기를 위한 holistic 재생성
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for frame_idx, frame in enumerate(frames):
            # 확정된 동작 찾기 (하단 바용)
            confirmed_action = "대기"
            confirmed_confidence = 0.0
            
            for pred in confirmed_actions:
                if pred['start_frame'] <= frame_idx < pred['end_frame']:
                    confirmed_action = pred['action']
                    confirmed_confidence = pred['confidence']
                    break
            
            # 매 프레임 예측 찾기 (파란 바용 - 가장 가까운 프레임)
            frame_action = "대기"
            frame_confidence = 0.0
            
            # 가장 가까운 예측 프레임 찾기
            closest_frame = None
            min_dist = float('inf')
            for fp_frame in frame_pred_dict.keys():
                dist = abs(fp_frame - frame_idx)
                if dist < min_dist:
                    min_dist = dist
                    closest_frame = fp_frame
            
            if closest_frame is not None and min_dist < WINDOW_SIZE:
                fp = frame_pred_dict[closest_frame]
                frame_action = fp['action']
                frame_confidence = fp['confidence']
            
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
            # 1. 상단 바 (파란 바 - 매 프레임 예측)
            cv2.rectangle(image, (0, 0), (width, 40), (245, 117, 16), -1)
            display_text = f'{frame_action} : {frame_confidence:.2f}'
            image = put_text_on_image(image, display_text, (10, 5), font_size=30)
            
            # 2. 하단 바 (확정된 동작 리스트 - 최빈값)
            cv2.rectangle(image, (0, 40), (width, 80), (200, 200, 200), -1)
            sentence_text = ' '.join(sentence) if sentence else '대기'
            image = put_text_on_image(image, sentence_text, (10, 45), font_size=25, color=(0,0,0))
            
            # 3. 프레임 번호 및 모션 표시
            motion_value = motions[frame_idx] if frame_idx < len(motions) else 0.0
            frame_text = f'Frame: {frame_idx}/{total_frames} | Motion: {motion_value:.4f}'
            image = put_text_on_image(image, frame_text, (width-350, 5), font_size=20, color=(200,200,200))
            
            out.write(image)
    
    out.release()
    
    print(f"\n✅ 완료! 결과 파일: {OUTPUT_VIDEO_PATH}")
    print(f"📝 최종 인식 결과 (최빈값): {' '.join(sentence)}")
    print(f"📊 총 {len(confirmed_actions)}개 동작 확정됨")
    print(f"💡 상단 바: 매 프레임 예측 (파란 바)")
    print(f"💡 하단 바: 확정된 동작 리스트 (최빈값)")

if __name__ == "__main__":
    run()

