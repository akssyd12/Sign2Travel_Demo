# realtime_sign_recognition.py
"""
실시간 카메라 입력을 통한 수어 인식 모듈
- 슬라이딩 윈도우 방식으로 프레임 버퍼 관리
- 임계값 기반 단어 인식 및 연속성 체크
- MediaPipe 키포인트 추출 및 모델 예측
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from collections import deque
from typing import Dict, List, Tuple, Optional

# 로그 억제
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from feature_extractor import normalize_sample

# =========================================================
# 설정
# =========================================================
AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(AI_BASE_DIR, "aidata/dataset_augmented")
CLASSES_FILE = os.path.join(DATASET_PATH, "classes.npy")
MODEL_PATH = os.path.join(AI_BASE_DIR, "best_model_augmented.pth")

# 모델 하이퍼파라미터
INPUT_SIZE = 1599
HIDDEN_SIZE = 128
SEQ_LEN = 407

# 전처리 옵션
ROTATE_VIDEO_90 = True
FLIP_VIDEO = True

# 인식 임계값
CONFIDENCE_THRESHOLD = 0.5  # 최소 신뢰도
MIN_CONSECUTIVE_FRAMES = 10  # 연속 프레임 수 (약 0.3초 @ 30fps)
STABLE_FRAME_COUNT = 5  # 안정적인 예측을 위한 프레임 수
FILTER_NOTHING_CLASS = True  # nothing 클래스를 필터링할지 여부
NOTHING_CLASS_NAMES = ["nothing", "NOTHING", "Nothing"]  # nothing 클래스 이름 (대소문자 변형 포함)

# MediaPipe 설정
NUM_FACE = 468
NUM_POSE = 23
NUM_HAND = 21

# =========================================================
# 모델 클래스 (test_sign2speech.py와 동일)
# =========================================================
class SignLanguageBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, seq_len):
        super(SignLanguageBiLSTM, self).__init__()
        
        self.feature_extract = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(seq_len), 
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.lstm1 = nn.LSTM(input_size=512, hidden_size=256, num_layers=1, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(input_size=256 * 2, hidden_size=128, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        x = self.feature_extract(x) 
        non_zero_frames = (x.abs().sum(dim=2) > 0).long()
        lengths = non_zero_frames.sum(dim=1)
        lengths = torch.clamp(lengths, min=1).cpu()

        packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_output1, _ = self.lstm1(packed_input)
        output_packed, (hidden, cell) = self.lstm2(packed_output1)
        
        hidden_forward = hidden[-2, :, :]
        hidden_backward = hidden[-1, :, :]
        
        cat_hidden = torch.cat((hidden_forward, hidden_backward), dim=1) 
        x = self.dropout(cat_hidden)
        x = self.fc(x)
        return x


# =========================================================
# 실시간 인식 클래스
# =========================================================
class RealtimeSignRecognizer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Device: {self.device}")
        
        # 클래스 로드
        if not os.path.exists(CLASSES_FILE):
            raise FileNotFoundError(f"클래스 파일을 찾을 수 없습니다: {CLASSES_FILE}")
        
        self.classes = np.load(CLASSES_FILE, allow_pickle=True)
        self.idx_to_gloss = {i: str(c) for i, c in enumerate(self.classes)}
        self.num_classes = len(self.classes)
        print(f"✅ 클래스 로드 완료: {self.num_classes}개 단어")
        
        # 모델 로드
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
        
        self.model = SignLanguageBiLSTM(INPUT_SIZE, HIDDEN_SIZE, self.num_classes, SEQ_LEN).to(self.device)
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        self.model.eval()
        print(f"✅ 모델 로드 완료")
        
        # MediaPipe 초기화
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # 프레임 버퍼 (슬라이딩 윈도우)
        self.frame_buffer = deque(maxlen=SEQ_LEN)
        
        # 인식 상태 추적
        self.current_word = None
        self.current_confidence = 0.0
        self.consecutive_count = 0
        self.last_predicted_words = deque(maxlen=STABLE_FRAME_COUNT)
        
    def extract_keypoints_from_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        단일 프레임에서 키포인트 추출
        """
        # 전처리
        if ROTATE_VIDEO_90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if FLIP_VIDEO:
            frame = cv2.flip(frame, 1)
        
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        results = self.holistic.process(image)
        
        # 키포인트 추출
        pose = np.zeros(23 * 3)
        if results.pose_landmarks:
            pose_objs = results.pose_landmarks.landmark[:23]
            pose = np.array([[res.x, res.y, res.z] for res in pose_objs]).flatten()
        
        face = np.zeros(468 * 3)
        if results.face_landmarks:
            face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
        
        lh = np.zeros(21 * 3)
        if results.left_hand_landmarks:
            lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
        
        rh = np.zeros(21 * 3)
        if results.right_hand_landmarks:
            rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
        
        # 랜드마크가 하나라도 있어야 유효한 프레임
        if not (results.pose_landmarks or results.left_hand_landmarks or results.right_hand_landmarks):
            return None
        
        frame_features = np.concatenate([pose, face, lh, rh])
        return frame_features
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        단일 프레임 처리 및 단어 예측
        """
        # 키포인트 추출
        keypoints = self.extract_keypoints_from_frame(frame)
        
        if keypoints is None:
            return {
                "recognized": False,
                "word": None,
                "confidence": 0.0,
                "message": "랜드마크가 검출되지 않았습니다."
            }
        
        # 버퍼에 추가
        self.frame_buffer.append(keypoints)
        
        # 버퍼가 충분히 채워지지 않았으면 대기
        if len(self.frame_buffer) < MIN_CONSECUTIVE_FRAMES:
            return {
                "recognized": False,
                "word": None,
                "confidence": 0.0,
                "message": f"버퍼 채우는 중... ({len(self.frame_buffer)}/{MIN_CONSECUTIVE_FRAMES})"
            }
        
        # 텐서 생성
        frames_array = np.array(list(self.frame_buffer))
        frames_array = normalize_sample(frames_array)
        
        # 패딩/트렁케이션
        current_len = len(frames_array)
        if current_len < SEQ_LEN:
            pad_len = SEQ_LEN - current_len
            padding = np.zeros((pad_len, INPUT_SIZE))
            frames_array = np.vstack((frames_array, padding))
        else:
            frames_array = frames_array[:SEQ_LEN, :]
        
        input_tensor = torch.FloatTensor(frames_array).unsqueeze(0).to(self.device)
        
        # 모델 예측
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            predicted_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][predicted_idx].item()
        
        # 예측 단어
        predicted_word = self.idx_to_gloss.get(predicted_idx, "UNKNOWN")
        
        # nothing 클래스 필터링
        if FILTER_NOTHING_CLASS and predicted_word in NOTHING_CLASS_NAMES:
            return {
                "recognized": False,
                "word": predicted_word,
                "confidence": confidence,
                "message": f"일반 동작 감지됨 (필터링됨): {predicted_word}"
            }
        
        # 연속성 체크
        if confidence >= CONFIDENCE_THRESHOLD:
            self.last_predicted_words.append(predicted_word)
            
            # 최근 N개 프레임에서 가장 많이 나온 단어 선택
            if len(self.last_predicted_words) >= STABLE_FRAME_COUNT:
                from collections import Counter
                word_counts = Counter(self.last_predicted_words)
                most_common_word, count = word_counts.most_common(1)[0]
                
                # 최근 예측 중 과반수 이상이 같은 단어면 인식
                if count >= STABLE_FRAME_COUNT // 2:
                    if most_common_word == self.current_word:
                        self.consecutive_count += 1
                    else:
                        self.current_word = most_common_word
                        self.consecutive_count = 1
                        self.current_confidence = confidence
                    
                    # 연속 프레임 수가 임계값 이상이면 인식 완료
                    if self.consecutive_count >= MIN_CONSECUTIVE_FRAMES:
                        return {
                            "recognized": True,
                            "word": self.current_word,
                            "confidence": self.current_confidence,
                            "message": f"인식됨: {self.current_word} (신뢰도: {self.current_confidence:.2%})"
                        }
        
        return {
            "recognized": False,
            "word": predicted_word,
            "confidence": confidence,
            "message": f"예측 중: {predicted_word} (신뢰도: {confidence:.2%}, 연속: {self.consecutive_count})"
        }
    
    def reset(self):
        """인식 상태 초기화"""
        self.frame_buffer.clear()
        self.current_word = None
        self.current_confidence = 0.0
        self.consecutive_count = 0
        self.last_predicted_words.clear()
    
    def __del__(self):
        """리소스 정리"""
        if hasattr(self, 'holistic'):
            self.holistic.close()


# =========================================================
# JSON 키포인트로부터 직접 예측하는 함수
# =========================================================
def predict_from_keypoints_json(keypoints_json: dict, model_path: str = None, classes_path: str = None) -> Dict:
    """
    JSON 형태의 키포인트 데이터로부터 단어 예측
    
    Args:
        keypoints_json: {"data": [{"frame_index": 0, "pose": [...], "face": [...], ...}, ...]} 형태
        model_path: 모델 파일 경로 (None이면 기본값 사용)
        classes_path: 클래스 파일 경로 (None이면 기본값 사용)
    
    Returns:
        {"word": str, "confidence": float, "glossSequence": List[str]}
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 경로 설정
    if model_path is None:
        model_path = MODEL_PATH
    if classes_path is None:
        classes_path = CLASSES_FILE
    
    # 클래스 로드
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"클래스 파일을 찾을 수 없습니다: {classes_path}")
    
    classes = np.load(classes_path, allow_pickle=True)
    idx_to_gloss = {i: str(c) for i, c in enumerate(classes)}
    num_classes = len(classes)
    
    # 모델 로드
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {model_path}")
    
    model = SignLanguageBiLSTM(INPUT_SIZE, HIDDEN_SIZE, num_classes, SEQ_LEN).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # JSON에서 프레임 데이터 추출
    frames_data = keypoints_json.get("data", [])
    if not frames_data:
        return {
            "word": None,
            "confidence": 0.0,
            "glossSequence": []
        }
    
    # 프레임을 벡터로 변환
    def frame_to_vector(frame: dict) -> list:
        vec = []
        def add_arr(key, count):
            arr = frame.get(key)
            if arr:
                for i in range(count):
                    if i < len(arr):
                        lm = arr[i]
                        vec.extend([lm.get("x", 0.0), lm.get("y", 0.0), lm.get("z", 0.0)])
                    else:
                        vec.extend([0.0, 0.0, 0.0])
            else:
                vec.extend([0.0] * (count * 3))
        
        add_arr("face", NUM_FACE)
        add_arr("pose", NUM_POSE)
        add_arr("left_hand", NUM_HAND)
        add_arr("right_hand", NUM_HAND)
        return vec
    
    # 시퀀스 생성
    seq = [frame_to_vector(fr) for fr in frames_data[:SEQ_LEN]]
    while len(seq) < SEQ_LEN:
        seq.append([0.0] * INPUT_SIZE)
    
    arr = np.array(seq, dtype=np.float32)
    arr = normalize_sample(arr)
    input_tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).to(device)
    
    # 예측
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        predicted_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_idx].item()
    
    predicted_word = idx_to_gloss.get(predicted_idx, "UNKNOWN")
    
    return {
        "word": predicted_word,
        "confidence": float(confidence),
        "glossSequence": [predicted_word] if confidence >= CONFIDENCE_THRESHOLD else []
    }


if __name__ == "__main__":
    # 테스트 코드
    recognizer = RealtimeSignRecognizer()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 카메라를 열 수 없습니다.")
        sys.exit(1)
    
    print("📹 카메라 시작. 'q'를 눌러 종료하세요.")
    
    recognized_words = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            result = recognizer.process_frame(frame)
            
            # 화면에 표시
            cv2.putText(frame, result["message"], (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Real-time Sign Recognition', frame)
            
            # 인식된 단어 처리
            if result["recognized"]:
                word = result["word"]
                confidence = result["confidence"]
                print(f"✅ 인식됨: {word} (신뢰도: {confidence:.2%})")
                recognized_words.append(word)
                recognizer.reset()  # 다음 단어 인식을 위해 리셋
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.reset()
        
        if recognized_words:
            print(f"\n📝 인식된 단어 리스트: {recognized_words}")

