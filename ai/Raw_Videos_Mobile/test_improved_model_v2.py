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
from sklearn.preprocessing import StandardScaler

# # --- [1] 설정 ---
# INPUT_VIDEO_PATH = '/home/t25331/v0.5src/ai/Raw_Videos_Mobile/test_video/test_video6.mp4'  # 테스트할 영상 경로
INPUT_VIDEO_PATH = "/home/t25331/v0.5src/ai/Raw_Videos_Mobile/Raw_Videos/잃어버리다/KakaoTalk_20251216_201327658.mp4"
MODEL_PATH = 'improved_model.pt'  # 학습된 모델 경로

actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '맛있다', '메뉴', '무엇', '식당',
    '아프다', '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', '휴지', 'None'
])

sequence_length = 60  # 학습 시 사용한 프레임 수
WINDOW_SIZE = 90  # 슬라이딩 윈도우 크기 (90프레임 = 약 3초 @ 30fps)
SLIDE_STEP = 15  # 윈도우 이동 간격 (15프레임 = 0.5초 @ 30fps)
CONFIDENCE_THRESHOLD = 0.5  # 예측 신뢰도 임계값
NONE_CLASS_INDEX = len(actions) - 1  # 'None' 클래스 인덱스

# --- [2] 모델 클래스 (학습 코드와 동일) ---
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

# --- [3] 키포인트 추출 함수 (keypoint_extract_60_frames.py와 동일) ---
def extract_keypoints(results):
    """
    학습 시 사용한 keypoint_extract_60_frames.py와 동일한 정규화 로직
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
    
    # 손 인식 여부 확인 (키포인트 추출과 함께 반환)
    has_hand = (results.left_hand_landmarks is not None) or (results.right_hand_landmarks is not None)
    
    return np.concatenate([pose_data, lh, rh]), has_hand

# --- [4] 슬라이딩 윈도우에서 60프레임 샘플링 및 예측 함수 ---
def predict_from_window(model, keypoints_sequence, window_start, window_end, scaler=None, device='cuda'):
    """
    슬라이딩 윈도우 구간에서 60프레임을 샘플링하여 예측
    
    Args:
        model: 학습된 모델
        keypoints_sequence: 전체 키포인트 시퀀스 (N, features)
        window_start: 윈도우 시작 인덱스
        window_end: 윈도우 끝 인덱스
        scaler: 데이터 정규화용 scaler
        device: 사용할 디바이스
    
    Returns:
        action: 예측된 동작
        confidence: 예측 신뢰도
        top3_predictions: 상위 3개 예측 리스트
    """
    # 윈도우 구간에서 60프레임을 균일 샘플링 (학습 시와 동일한 방식)
    if (window_end - window_start + 1) < sequence_length:
        # 구간이 60프레임보다 짧으면 마지막 프레임 반복
        indices = list(range(window_start, window_end + 1))
        while len(indices) < sequence_length:
            indices.append(window_end)
        indices = indices[:sequence_length]
    else:
        # 구간이 충분히 긴 경우: 균일 샘플링
        indices = np.linspace(window_start, window_end, num=sequence_length)
        indices = np.round(indices).astype(int)
    
    indices = np.clip(indices, 0, len(keypoints_sequence) - 1)
    
    # 샘플링된 인덱스로 키포인트 추출
    window = [keypoints_sequence[idx] for idx in indices]
    
    if len(window) < sequence_length:
        return "None", 0.0, []
    
    # 텐서 변환
    input_tensor = torch.FloatTensor(np.array([window])).to(device)
    
    # 정규화 적용
    if scaler is not None:
        input_reshaped = input_tensor.cpu().numpy().reshape(-1, input_tensor.shape[-1])
        input_normalized = scaler.transform(input_reshaped)
        input_tensor = torch.FloatTensor(input_normalized.reshape(input_tensor.shape)).to(device)
    
    # 예측
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
        
        # 상위 3개 예측 추출
        top3_probs, top3_indices = torch.topk(probabilities, k=min(3, len(actions)), dim=1)
        top3_predictions = []
        for i in range(top3_indices.shape[1]):
            idx = top3_indices[0][i].item()
            prob = top3_probs[0][i].item()
            top3_predictions.append({
                'action': actions[idx],
                'confidence': prob,
                'index': idx
            })
        
        conf_tensor, predicted_idx = torch.max(probabilities, 1)
        confidence = conf_tensor.item()
        action = actions[predicted_idx.item()]
        action_idx = predicted_idx.item()
        
        # None 클래스는 "None"으로 처리
        if action_idx == NONE_CLASS_INDEX:
            return "None", 0.0, top3_predictions
        
        # 신뢰도가 임계값 미만이면 "None"
        if confidence < CONFIDENCE_THRESHOLD:
            return "None", confidence, top3_predictions
    
    return action, confidence, top3_predictions

# --- [5] 메인 실행 함수 ---
def run():
    global sequence_length
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 디바이스: {device}")

    # 모델 로드
    if not os.path.exists(MODEL_PATH):
        print(f"❌ {MODEL_PATH} 파일이 없습니다.")
        return
    
    print(f"📦 모델 로딩 중: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    
    # 모델 생성 및 가중치 로드
    model = ImprovedLSTMModel(num_classes=len(actions), dropout_rate=0.3).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✅ 모델 로드 완료!")
    
    # Scaler 로드 (학습 시 사용한 정규화 스케일러)
    scaler = checkpoint.get('scaler', None)
    if scaler is None:
        print("⚠️ 경고: Scaler가 모델 파일에 없습니다. 정규화 없이 진행합니다.")
    else:
        print("✅ Scaler 로드 완료!")
    
    # 저장된 sequence_length 확인
    saved_sequence_length = checkpoint.get('sequence_length', sequence_length)
    if saved_sequence_length != sequence_length:
        print(f"⚠️ 경고: 저장된 sequence_length({saved_sequence_length})와 현재 설정({sequence_length})이 다릅니다.")
        print(f"   저장된 값({saved_sequence_length})을 사용합니다.")
        sequence_length = saved_sequence_length

    # 영상 열기
    print(f"\n📹 영상 분석 시작: {INPUT_VIDEO_PATH}")
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ 영상 열기 실패: {INPUT_VIDEO_PATH}")
        return

    # 영상 정보 가져오기
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6:
        fps = 30.0
        print(f"⚠️ FPS를 읽을 수 없어 기본값 30.0을 사용합니다.")
    
    video_duration = total_frames / fps if fps > 0 else 0
    
    print(f"   영상 정보: {total_frames}프레임, {fps:.2f}fps, {video_duration:.2f}초")
    print(f"   슬라이딩 윈도우: 크기={WINDOW_SIZE}프레임, 이동간격={SLIDE_STEP}프레임")

    # =======================
    # 1단계: 전체 영상에서 키포인트 추출 및 손 인식 여부 확인
    # =======================
    print(f"\n🔍 전체 영상에서 키포인트 추출 및 손 인식 여부 확인 중...")
    mp_holistic = mp.solutions.holistic
    
    keypoints_sequence = []
    hand_detection = []  # 각 프레임의 손 인식 여부
    last_good_keypoints = None
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for frame_idx in range(total_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret or frame is None:
                if last_good_keypoints is None:
                    keypoints = np.zeros(33*4 + 21*3 + 21*3, dtype=np.float32)
                else:
                    keypoints = last_good_keypoints
                hand_detection.append(False)
            else:
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image)
                keypoints, has_hand = extract_keypoints(results)
                keypoints = keypoints.astype(np.float32)
                
                hand_detection.append(has_hand)
                
                if np.sum(keypoints) == 0 and last_good_keypoints is not None:
                    keypoints = last_good_keypoints
                else:
                    last_good_keypoints = keypoints
            
            keypoints_sequence.append(keypoints)
            
            if (frame_idx + 1) % 30 == 0 or (frame_idx + 1) == total_frames:
                print(f"   진행: {frame_idx + 1}/{total_frames} 프레임 완료")
    
    cap.release()
    print(f"✅ 키포인트 추출 완료: {len(keypoints_sequence)}프레임")

    # =======================
    # 2단계: 슬라이딩 윈도우로 각 위치마다 예측 (손이 있는 구간에서만)
    # =======================
    print(f"\n🤖 슬라이딩 윈도우로 예측 중...")
    print(f"   윈도우 크기: {WINDOW_SIZE}프레임, 이동 간격: {SLIDE_STEP}프레임")
    
    predictions = []  # (frame_idx, action, confidence, top3, has_hand)
    
    # 윈도우를 이동하면서 예측
    for window_start in range(0, len(keypoints_sequence), SLIDE_STEP):
        window_end = min(window_start + WINDOW_SIZE - 1, len(keypoints_sequence) - 1)
        
        # 윈도우가 너무 작으면 스킵
        if (window_end - window_start + 1) < sequence_length:
            continue
        
        # 윈도우 내에서 손이 인식된 프레임 비율 확인
        window_hand_detection = hand_detection[window_start:window_end + 1]
        hand_ratio = sum(window_hand_detection) / len(window_hand_detection) if len(window_hand_detection) > 0 else 0.0
        
        # 손이 없는 구간은 자동으로 None
        if hand_ratio < 0.3:  # 30% 미만이면 None
            center_frame = (window_start + window_end) // 2
            center_time = center_frame / fps if fps > 0 else 0
            predictions.append({
                'frame': center_frame,
                'time': center_time,
                'action': 'None',
                'confidence': 0.0,
                'top3': [],
                'hand_ratio': hand_ratio
            })
            continue
        
        # 손이 있는 구간: 예측 수행
        action, confidence, top3_predictions = predict_from_window(
            model, keypoints_sequence, window_start, window_end, scaler, device
        )
        
        # 중앙 프레임 인덱스 (결과 표시용)
        center_frame = (window_start + window_end) // 2
        center_time = center_frame / fps if fps > 0 else 0
        
        predictions.append({
            'frame': center_frame,
            'time': center_time,
            'action': action,
            'confidence': confidence,
            'top3': top3_predictions,
            'hand_ratio': hand_ratio
        })
        
        # 진행 상황 출력
        if len(predictions) % 10 == 0 or window_end >= len(keypoints_sequence) - 1:
            print(f"   진행: {len(predictions)}개 구간 분석 완료 (마지막: {window_end}/{len(keypoints_sequence)-1}프레임)")

    print(f"✅ 예측 완료: {len(predictions)}개 구간 분석")

    # 결과 정리 및 출력
    print(f"\n{'='*80}")
    print(f"📊 인식된 수어 동작")
    print(f"{'='*80}")
    
    # =======================
    # 3단계: 연속된 동일 예측을 하나로 묶어서 결과 출력
    # =======================
    print(f"\n📊 결과 분석 중...")
    
    if len(predictions) == 0:
        print("❌ 예측 결과가 없습니다.")
        return
    
    # 연속된 동일 예측을 하나로 묶기
    recognized_actions = []
    current_action = None
    current_start_frame = None
    current_start_time = None
    current_max_confidence = 0.0
    current_top3 = []
    
    for pred in predictions:
        action = pred['action']
        frame = pred['frame']
        time = pred['time']
        confidence = pred['confidence']
        top3 = pred.get('top3', [])
        
        # "None"은 구간 분리자로 사용
        if action == "None":
            # 현재 동작이 있으면 저장하고 종료
            if current_action is not None:
                recognized_actions.append({
                    'action': current_action,
                    'start_frame': current_start_frame,
                    'end_frame': frame - 1,
                    'start_time': current_start_time,
                    'end_time': (frame - 1) / fps if fps > 0 else 0,
                    'confidence': current_max_confidence,
                    'top3': current_top3
                })
                current_action = None
            continue
        
        # 새로운 동작 시작
        if action != current_action:
            # 이전 동작 저장
            if current_action is not None:
                recognized_actions.append({
                    'action': current_action,
                    'start_frame': current_start_frame,
                    'end_frame': frame - 1,
                    'start_time': current_start_time,
                    'end_time': (frame - 1) / fps if fps > 0 else 0,
                    'confidence': current_max_confidence,
                    'top3': current_top3
                })
            
            # 새 동작 시작
            current_action = action
            current_start_frame = frame
            current_start_time = time
            current_max_confidence = confidence
            current_top3 = top3
        else:
            # 동일 동작 계속: 최대 신뢰도 업데이트
            current_max_confidence = max(current_max_confidence, confidence)
            if top3:
                current_top3 = top3
    
    # 마지막 동작 저장
    if current_action is not None:
        recognized_actions.append({
            'action': current_action,
            'start_frame': current_start_frame,
            'end_frame': len(keypoints_sequence) - 1,
            'start_time': current_start_time,
            'end_time': video_duration,
            'confidence': current_max_confidence,
            'top3': current_top3
        })

    # 결과 출력
    print(f"\n{'='*80}")
    print(f"📊 인식된 수어 동작")
    print(f"{'='*80}")
    
    none_count = sum(1 for p in predictions if p['action'] == 'None')
    action_count = len(recognized_actions)
    
    print(f"전체 윈도우: {len(predictions)}개")
    print(f"  - 수어 동작 구간: {action_count}개")
    print(f"  - None 윈도우: {none_count}개")
    
    if len(recognized_actions) == 0:
        print("\n❌ 인식된 수어 동작이 없습니다.")
        print(f"   (모든 구간에서 손이 인식되지 않았거나 신뢰도 임계값 미달)")
    else:
        print(f"\n총 {len(recognized_actions)}개의 수어 동작이 인식되었습니다:\n")
        
        for i, result in enumerate(recognized_actions, 1):
            duration = result['end_time'] - result['start_time']
            print(f"{i}. {result['action']}")
            print(f"   시간: {result['start_time']:.2f}초 ~ {result['end_time']:.2f}초 (지속: {duration:.2f}초)")
            print(f"   프레임: {result['start_frame']} ~ {result['end_frame']} ({result['end_frame'] - result['start_frame'] + 1}프레임)")
            print(f"   신뢰도: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
            if result['top3']:
                top3_str = ", ".join([f"{p['action']}({p['confidence']:.3f})" for p in result['top3'][:3]])
                print(f"   상위 3개: {top3_str}")
            print()
        
        # 간단한 문장 형태로 출력
        action_names = [r['action'] for r in recognized_actions]
        print(f"인식된 수어 순서: {' → '.join(action_names)}")
    
    print(f"\n{'='*80}")
    print(f"✅ 분석 완료!")
    print(f"{'='*80}")

if __name__ == "__main__":
    run()

