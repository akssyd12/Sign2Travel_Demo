# realtime_sign_recognition_improved.py
"""
개선된 실시간 수어 인식 모듈 (nothing 클래스 없이도 안정적으로 작동)
- 신뢰도 임계값 강화
- 연속성 체크 강화
- Top-K 예측 확인
- 최근 예측 히스토리 기반 안정화
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from collections import deque, Counter
from typing import Dict, List, Tuple, Optional

# 로그 억제
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from feature_extractor import normalize_sample

# =========================================================
# 설정 (더 엄격한 임계값)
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

# 개선된 인식 임계값 (비디오 파일용으로 조정)
CONFIDENCE_THRESHOLD = 0.3  # 비디오 파일용으로 낮춤 (0.7 -> 0.3)
MIN_CONSECUTIVE_FRAMES = 5  # 비디오 파일용으로 낮춤 (15 -> 5)
STABLE_FRAME_COUNT = 5  # 비디오 파일용으로 낮춤 (10 -> 5)
TOP_K_CHECK = 3  # Top-K 예측 확인 (상위 3개 예측 중 일관성 체크)
MIN_FRAME_BUFFER = 10  # 비디오 파일용으로 낮춤 (30 -> 10, 짧은 비디오 대응)

# MediaPipe 설정
NUM_FACE = 468
NUM_POSE = 23
NUM_HAND = 21

# =========================================================
# 모델 클래스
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
# 개선된 실시간 인식 클래스
# =========================================================
class ImprovedRealtimeSignRecognizer:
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
        
        # 프레임 버퍼
        self.frame_buffer = deque(maxlen=SEQ_LEN)
        
        # 개선된 인식 상태 추적
        self.current_word = None
        self.current_confidence = 0.0
        self.consecutive_count = 0
        self.last_predicted_words = deque(maxlen=STABLE_FRAME_COUNT)
        self.top_k_history = deque(maxlen=STABLE_FRAME_COUNT)  # Top-K 예측 히스토리
        
    def extract_keypoints_from_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """단일 프레임에서 키포인트 추출"""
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
        """단일 프레임 처리 및 단어 예측 (개선된 버전)"""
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
        if len(self.frame_buffer) < MIN_FRAME_BUFFER:
            return {
                "recognized": False,
                "word": None,
                "confidence": 0.0,
                "message": f"버퍼 채우는 중... ({len(self.frame_buffer)}/{MIN_FRAME_BUFFER})"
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
            
            # Top-K 예측 확인
            top_k_probs, top_k_indices = torch.topk(probs, TOP_K_CHECK, dim=1)
            
            predicted_idx = top_k_indices[0][0].item()
            confidence = probs[0][predicted_idx].item()
            
            # Top-K 예측 리스트
            top_k_words = [self.idx_to_gloss.get(idx.item(), "UNKNOWN") 
                          for idx in top_k_indices[0]]
            top_k_confidences = [probs[0][idx.item()].item() 
                               for idx in top_k_indices[0]]
        
        # 예측 단어
        predicted_word = self.idx_to_gloss.get(predicted_idx, "UNKNOWN")
        
        # 개선된 연속성 체크
        if confidence >= CONFIDENCE_THRESHOLD:
            # Top-K 일관성 체크: 최근 N개 프레임의 Top-K 예측 중 가장 많이 나온 단어 확인
            self.top_k_history.append(top_k_words[0])  # 가장 확률 높은 예측만 저장
            
            # 최근 N개 프레임에서 가장 많이 나온 단어 찾기
            if len(self.top_k_history) >= STABLE_FRAME_COUNT:
                word_counts = Counter(self.top_k_history)
                most_common_word, count = word_counts.most_common(1)[0]
                
                # 최근 예측 중 과반수 이상이 같은 단어면 인식
                if count >= STABLE_FRAME_COUNT * 0.7:  # 70% 이상 일치해야 함
                    if most_common_word == self.current_word:
                        self.consecutive_count += 1
                    else:
                        # 새로운 단어로 변경
                        self.current_word = most_common_word
                        self.consecutive_count = 1
                        self.current_confidence = confidence
                    
                    # 연속 프레임 수가 임계값 이상이면 인식 완료
                    if self.consecutive_count >= MIN_CONSECUTIVE_FRAMES:
                        return {
                            "recognized": True,
                            "word": self.current_word,
                            "confidence": self.current_confidence,
                            "message": f"✅ 인식됨: {self.current_word} (신뢰도: {self.current_confidence:.2%})"
                        }
        
        # Top-K 정보 포함
        top_k_info = ", ".join([f"{w}({c:.1%})" for w, c in zip(top_k_words[:3], top_k_confidences[:3])])
        
        return {
            "recognized": False,
            "word": predicted_word,
            "confidence": confidence,
            "top_k": top_k_words,
            "top_k_confidences": top_k_confidences,
            "message": f"예측 중: {predicted_word} ({confidence:.1%}) | Top3: {top_k_info} | 연속: {self.consecutive_count}"
        }
    
    def reset(self):
        """인식 상태 초기화"""
        self.frame_buffer.clear()
        self.current_word = None
        self.current_confidence = 0.0
        self.consecutive_count = 0
        self.last_predicted_words.clear()
        self.top_k_history.clear()
    
    def __del__(self):
        """리소스 정리"""
        if hasattr(self, 'holistic'):
            self.holistic.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='개선된 실시간 수어 인식')
    parser.add_argument('--video', type=str, default=None, 
                       help='비디오 파일 경로 (카메라 대신 사용)')
    parser.add_argument('--camera', type=int, default=0, 
                       help='카메라 인덱스 (기본값: 0)')
    args = parser.parse_args()
    
    recognizer = ImprovedRealtimeSignRecognizer()
    
    # 비디오 파일 또는 카메라 선택
    if args.video:
        if not os.path.exists(args.video):
            print(f"❌ 비디오 파일을 찾을 수 없습니다: {args.video}")
            sys.exit(1)
        cap = cv2.VideoCapture(args.video)
        print(f"📹 비디오 파일 로드: {args.video}")
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f"❌ 카메라를 열 수 없습니다. (인덱스: {args.camera})")
            print("\n💡 해결 방법:")
            print("   1. 다른 카메라 인덱스 시도: --camera 1")
            print("   2. 비디오 파일 사용: --video /path/to/video.mp4")
            print(f"   3. 예시: python {sys.argv[0]} --video ./aidata/IMG_6010.mp4")
            sys.exit(1)
        print("📹 카메라 시작")
    
    print("💡 개선 사항:")
    print(f"   - 신뢰도 임계값: {CONFIDENCE_THRESHOLD*100:.0f}%")
    print(f"   - 최소 연속 프레임: {MIN_CONSECUTIVE_FRAMES}")
    print(f"   - 안정성 체크 프레임: {STABLE_FRAME_COUNT}")
    print("\n'q'를 눌러 종료하세요.\n")
    
    recognized_words = []
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if args.video:
                    print("\n📹 비디오 파일 끝")
                    break
                else:
                    break
            
            frame_count += 1
            result = recognizer.process_frame(frame)
            
            # 화면에 표시
            y_offset = 30
            cv2.putText(frame, result["message"], (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if result.get("top_k"):
                y_offset += 25
                top_k_text = "Top3: " + ", ".join([f"{w}({c:.0%})" 
                    for w, c in zip(result["top_k"][:3], result.get("top_k_confidences", [])[:3])])
                cv2.putText(frame, top_k_text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # 프레임 번호 표시 (비디오 파일인 경우)
            if args.video:
                fps = cap.get(cv2.CAP_PROP_FPS)
                time_sec = frame_count / fps if fps > 0 else 0
                cv2.putText(frame, f"Frame: {frame_count} ({time_sec:.1f}s)", 
                           (10, frame.shape[0] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Improved Real-time Sign Recognition', frame)
            
            # 인식 완료 시
            if result["recognized"]:
                word = result["word"]
                confidence = result["confidence"]
                print(f"\n✅ 단어 인식: {word} (신뢰도: {confidence:.2%}) [프레임: {frame_count}]")
                recognized_words.append(word)
                recognizer.reset()
            
            # 콘솔에도 주기적으로 출력 (비디오 파일인 경우)
            if args.video and frame_count % 30 == 0:
                print(f"[프레임 {frame_count}] {result['message']}")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.reset()
        
        print("\n" + "="*60)
        if recognized_words:
            print(f"📝 인식된 단어 리스트: {recognized_words}")
        else:
            print("⚠️  인식된 단어가 없습니다.")
        print("="*60)

