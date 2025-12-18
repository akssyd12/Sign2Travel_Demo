import os
import sys
import json
import cv2
import argparse
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from tqdm import tqdm

# ==========================================
# 1. 설정 및 상수
# ==========================================
MODEL_PATH = "best_model_augmented_v2.pth"
CLASSES_PATH = "aidata/dataset_augmented_v2/classes.npy"

SEQ_LEN = 150
INPUT_DIM = 228
HIDDEN_DIM = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 인덱스 정의 (학습 데이터 생성 코드와 동일)
LEFT_EYE_MIN = [33, 159, 145, 133]
RIGHT_EYE_MIN = [263, 386, 374, 362]
RIGHT_EYEBROW_MIN = [70, 63, 105]
LEFT_EYEBROW_MIN = [336, 296, 334]
NOSE_CENTER_MIN = [1, 0]
MOUTH_MIN = [61, 291, 13, 14, 78, 95, 88, 178, 87, 317]

FACE_MIN_IDX = sorted(list(set(
    LEFT_EYE_MIN + RIGHT_EYE_MIN +
    RIGHT_EYEBROW_MIN + LEFT_EYEBROW_MIN +
    NOSE_CENTER_MIN + MOUTH_MIN
))) # 26개 포인트

POSE_UPPER_IDX = list(range(11, 17))
HAND_ALL_IDX = list(range(21))

# ==========================================
# 2. 모델 정의
# ==========================================
class SignLanguageBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, seq_len):
        super(SignLanguageBiLSTM, self).__init__()
        
        self.feature_extract = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(seq_len), 
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.lstm1 = nn.LSTM(
            input_size=512, 
            hidden_size=256, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        
        self.lstm2 = nn.LSTM(
            input_size=256 * 2, 
            hidden_size=128, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        self.dropout = nn.Dropout(0.4)
        
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        x = self.feature_extract(x) 
        
        # Padding Masking
        non_zero_frames = (x.abs().sum(dim=2) > 0).long()
        lengths = non_zero_frames.sum(dim=1)
        lengths = torch.clamp(lengths, min=1).cpu()

        packed_input = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        
        packed_output1, _ = self.lstm1(packed_input)
        output_packed, (hidden, cell) = self.lstm2(packed_output1)
        
        hidden_forward = hidden[-2, :, :]
        hidden_backward = hidden[-1, :, :]
        
        cat_hidden = torch.cat((hidden_forward, hidden_backward), dim=1) 
        x = self.dropout(cat_hidden)
        x = self.fc(x)
        return x

# ==========================================
# 3. 데이터 파이프라인 (수정됨: Visibility 강제 1.0)
# ==========================================
class DataPipeline:
    def __init__(self):
        self.face_idx = FACE_MIN_IDX
        self.pose_idx = POSE_UPPER_IDX
        self.hand_idx = HAND_ALL_IDX

    def _get_coords(self, landmarks, idx):
        """좌표만 추출 (vis는 무시)"""
        if not landmarks:
            return 0.0, 0.0, 0.0
        
        pt = None
        if isinstance(landmarks, list):
            if idx < len(landmarks):
                pt = landmarks[idx]
        elif isinstance(landmarks, dict):
            pt = landmarks.get(str(idx)) or landmarks.get(idx)
            
        if not pt:
            return 0.0, 0.0, 0.0

        if isinstance(pt, dict):
            return (float(pt.get('x', 0.0)), float(pt.get('y', 0.0)), float(pt.get('z', 0.0)))
        elif hasattr(pt, 'x'):
            return pt.x, pt.y, pt.z
        
        return 0.0, 0.0, 0.0

    def parse_frame_data(self, frame_data):
        feats = []
        
        # 1. Face (26 * 3)
        face_list = frame_data.get('face_landmarks') or frame_data.get('face')
        for i in self.face_idx:
            x, y, z = self._get_coords(face_list, i)
            feats.extend([x, y, z])

        # 2. Pose (6 * 4)
        # 중요: 학습 데이터 생성 시 visibility를 np.ones로 채웠으므로
        # 실제 데이터 여부와 상관없이 무조건 1.0을 넣어야 함
        pose_list = frame_data.get('pose_landmarks') or frame_data.get('pose')
        pose_coords = []
        pose_vis = [] # 무조건 1.0
        
        for i in self.pose_idx:
            x, y, z = self._get_coords(pose_list, i)
            pose_coords.extend([x, y, z])
            pose_vis.append(1.0) # [Fix] Always 1.0 to match training data
        
        feats.extend(pose_coords) # 좌표 18개 먼저
        feats.extend(pose_vis)    # Vis 6개 나중에
            
        # 3. Left Hand (21 * 3)
        left_list = frame_data.get('left_hand_landmarks') or frame_data.get('left_hand')
        for i in self.hand_idx:
            x, y, z = self._get_coords(left_list, i)
            feats.extend([x, y, z])

        # 4. Right Hand (21 * 3)
        right_list = frame_data.get('right_hand_landmarks') or frame_data.get('right_hand')
        for i in self.hand_idx:
            x, y, z = self._get_coords(right_list, i)
            feats.extend([x, y, z])
            
        return np.array(feats, dtype=np.float32)

    def extract_from_mediapipe(self, results):
        """Video Mode"""
        feats = []
        
        # Face
        if results.face_landmarks:
            for i in self.face_idx:
                p = results.face_landmarks.landmark[i]
                feats.extend([p.x, p.y, p.z])
        else:
            feats.extend([0.0] * (len(self.face_idx) * 3))

        # Pose [Fix applied here too]
        pose_coords = []
        pose_vis = []
        if results.pose_landmarks:
            for i in self.pose_idx:
                p = results.pose_landmarks.landmark[i]
                pose_coords.extend([p.x, p.y, p.z])
                pose_vis.append(1.0) # Force 1.0
        else:
            pose_coords = [0.0] * (len(self.pose_idx) * 3)
            pose_vis = [1.0] * len(self.pose_idx) # Force 1.0 even if missing (artifact match)
        
        feats.extend(pose_coords)
        feats.extend(pose_vis)
            
        # Hands
        if results.left_hand_landmarks:
            for i in self.hand_idx:
                p = results.left_hand_landmarks.landmark[i]
                feats.extend([p.x, p.y, p.z])
        else:
            feats.extend([0.0] * (len(self.hand_idx) * 3))

        if results.right_hand_landmarks:
            for i in self.hand_idx:
                p = results.right_hand_landmarks.landmark[i]
                feats.extend([p.x, p.y, p.z])
        else:
            feats.extend([0.0] * (len(self.hand_idx) * 3))
            
        return np.array(feats, dtype=np.float32)

    def normalize_sequence(self, x):
        # Normalization Logic
        T_origin = x.shape[0]
        if T_origin > SEQ_LEN:
            indices = np.linspace(0, T_origin - 1, SEQ_LEN, dtype=int)
            x = x[indices]
        elif T_origin < SEQ_LEN:
            pad = np.zeros((SEQ_LEN - T_origin, x.shape[1]), dtype=np.float32)
            x = np.vstack([x, pad])
            
        T, D = x.shape
        
        face_dim = 26 * 3
        pose_dim = 6 * 4
        pose_start = face_dim
        pose_coords_end = pose_start + 6 * 3 
        
        pose_coords = x[:, pose_start:pose_coords_end].reshape(T, 6, 3)
        left_shoulder = pose_coords[:, 0, :]
        right_shoulder = pose_coords[:, 1, :]
        
        shoulder_valid = np.any(left_shoulder != 0, axis=1) & np.any(right_shoulder != 0, axis=1)
        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=1, keepdims=True)
        shoulder_width[shoulder_width == 0] = 1.0 
        
        for t in range(T):
            if not shoulder_valid[t]:
                face_coords = x[t, :face_dim].reshape(-1, 3)
                mask = np.any(face_coords != 0, axis=1)
                if np.any(mask):
                    shoulder_center[t] = np.mean(face_coords[mask], axis=0)
                if t > 0:
                    shoulder_width[t] = shoulder_width[t-1]
                else:
                    shoulder_width[t] = 1.0

        face_coords = x[:, :face_dim].reshape(T, 26, 3)
        face_norm = (face_coords - shoulder_center[:, np.newaxis, :]) / (shoulder_width[:, np.newaxis, :] + 1e-8)
        
        pose_centered = pose_coords - shoulder_center[:, np.newaxis, :]
        pose_norm = pose_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)
        
        # Visibility maintained as is
        pose_vis = x[:, pose_coords_end:pose_start + pose_dim] 
        pose_norm_with_vis = np.concatenate([pose_norm.reshape(T, 18), pose_vis], axis=1)
        
        left_hand_start = pose_start + pose_dim
        right_hand_start = left_hand_start + 21 * 3
        left_hand = x[:, left_hand_start:right_hand_start].reshape(T, 21, 3)
        right_hand = x[:, right_hand_start:].reshape(T, 21, 3)
        
        left_norm = (left_hand - shoulder_center[:, np.newaxis, :]) / (shoulder_width[:, np.newaxis, :] + 1e-8)
        right_norm = (right_hand - shoulder_center[:, np.newaxis, :]) / (shoulder_width[:, np.newaxis, :] + 1e-8)
        
        x_norm = np.concatenate([
            face_norm.reshape(T, 78),
            pose_norm_with_vis,
            left_norm.reshape(T, 63),
            right_norm.reshape(T, 63)
        ], axis=1)
        
        return torch.FloatTensor(x_norm).unsqueeze(0).to(DEVICE)

# ==========================================
# 4. 실행 로직
# ==========================================
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
        print("❌ 모델 또는 클래스 파일이 없습니다.")
        sys.exit(1)
    classes = np.load(CLASSES_PATH, allow_pickle=True)
    model = SignLanguageBiLSTM(INPUT_DIM, HIDDEN_DIM, len(classes), SEQ_LEN).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model, classes

def run_json_inference(json_path, model, classes, pipeline):
    if not os.path.exists(json_path):
        print(f"❌ 파일 없음: {json_path}")
        return

    print(f"📂 JSON 로드 중: {os.path.basename(json_path)}")
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
            if isinstance(data, str):
                try: data = json.loads(data)
                except: pass

        frames = []
        if isinstance(data, list):
            frames = data
            print(f"   ℹ️ List Sequence 감지: {len(frames)} 프레임")
        elif isinstance(data, dict):
            digit_keys = [k for k in data.keys() if str(k).isdigit()]
            if digit_keys:
                sorted_keys = sorted(digit_keys, key=lambda x: int(x))
                frames = [data[k] for k in sorted_keys]
                print(f"   ℹ️ Dict Sequence (Digit Keys) 감지: {len(frames)} 프레임")
            elif 'frames' in data and isinstance(data['frames'], list):
                frames = data['frames']
                print(f"   ℹ️ 'frames' Key 감지: {len(frames)} 프레임")
            elif 'face_landmarks' in data or 'pose_landmarks' in data:
                frames = [data]
                print(f"   ℹ️ 단일 프레임 감지")

        if not frames:
            print("❌ 유효한 프레임 데이터를 찾을 수 없습니다.")
            return

        raw_vectors = []
        for frame in frames:
            vec = pipeline.parse_frame_data(frame)
            raw_vectors.append(vec)
            
        input_tensor = pipeline.normalize_sequence(np.array(raw_vectors, dtype=np.float32))
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            max_prob, idx = torch.max(probs, 1)
            label = classes[idx.item()]
            conf = max_prob.item() * 100
            
        print("\n" + "="*40)
        print(f"🎯 예측 결과: {label}")
        print(f"📊 신뢰도: {conf:.2f}%")
        print("="*40 + "\n")

    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()

def run_video_inference(video_path, model, classes, pipeline):
    if not os.path.exists(video_path):
        print(f"❌ 영상 없음: {video_path}")
        return

    print(f"🎥 영상 처리: {video_path}")
    mp_holistic = mp.solutions.holistic
    cap = cv2.VideoCapture(video_path)
    raw_vectors = []
    
    with mp_holistic.Holistic(static_image_mode=False, model_complexity=1) as holistic:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for _ in tqdm(range(total), desc="Extracting"):
            ret, frame = cap.read()
            if not ret: break
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            raw_vectors.append(pipeline.extract_from_mediapipe(results))
    cap.release()
    
    if not raw_vectors:
        print("❌ 처리 실패")
        return
        
    input_tensor = pipeline.normalize_sequence(np.array(raw_vectors, dtype=np.float32))
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        max_prob, idx = torch.max(probs, 1)
        label = classes[idx.item()]
        conf = max_prob.item() * 100
        
    print("\n" + "="*40)
    print(f"🎯 예측 결과: {label}")
    print(f"📊 신뢰도: {conf:.2f}%")
    print("="*40 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str)
    parser.add_argument('--json', type=str)
    args = parser.parse_args()
    
    model, classes = load_model()
    pipeline = DataPipeline()
    
    if args.json:
        run_json_inference(args.json, model, classes, pipeline)
    elif args.video:
        run_video_inference(args.video, model, classes, pipeline)
    else:
        print("사용법: python inference_final_v6.py --video <file> 또는 --json <file>")