import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import f1_score

# ==================================================================================
# [라이브러리 호환성 체크 및 로드]
# ==================================================================================
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
except ImportError as e:
    print("\n" + "!"*80)
    print("❌ [라이브러리 오류] PyTorch가 설치되지 않았거나 호환되지 않습니다.")
    print(f"에러 메시지: {e}")
    print("\n💡 [해결 방법] 아래 명령어로 재설치하세요:")
    print("pip install --user --force-reinstall torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121")
    print("!"*80 + "\n")
    sys.exit(1)

# ==========================================
# 1. 설정 및 GPU 할당
# ==========================================
# 주의: 이 스크립트는 최소 좌표 선택(Face 26개+입강화 + Pose 상반신 6개 + Hand 21*2) + 프레임 샘플링(407→150)된 데이터를 사용합니다
# 데이터는 data_augmentation_plus.py로 생성해야 합니다
# 입력 차원: 228 (Face 78 + Pose 24 + Left 63 + Right 63)
DATA_PATH = "./aidata/dataset_augmented_v2"  # 증강된 데이터 경로 (v2)
BATCH_SIZE = 64                    # 데이터가 많아졌으므로 배치 사이즈 증가 (32 -> 64)
EPOCHS = 500                       # 증강 데이터이므로 에포크 충분히
LEARNING_RATE = 0.001

# GPU 설정
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # GPU 0번 사용 (다른 GPU 사용 시 "1", "2" 등으로 변경)

# GPU 사용 가능 여부 확인
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"\n✅ GPU 사용 가능!")
    print(f"   - GPU 모델: {torch.cuda.get_device_name(0)}")
    print(f"   - GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"   - CUDA 버전: {torch.version.cuda}")
else:
    device = torch.device('cpu')
    print(f"\n⚠️ GPU를 사용할 수 없습니다. CPU로 학습합니다.")
    print(f"   - PyTorch CUDA 설치 확인: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")

# ==========================================
# 2. 커스텀 데이터셋 (메모리 최적화 핵심)
# ==========================================
class SignLanguageDataset(Dataset):
    def __init__(self, data_path, is_train=True):
        self.X_path = os.path.join(data_path, 'X_train.npy')
        self.y_path = os.path.join(data_path, 'y_train.npy')
        
        # [핵심] mmap_mode='r': 데이터를 RAM에 다 올리지 않고 디스크에서 연결만 함
        # 이렇게 하면 28GB 데이터를 순식간에 로드할 수 있음
        self.X = np.load(self.X_path, mmap_mode='r')
        self.y = np.load(self.y_path) # 라벨은 작으니까 그냥 로드
        
        self.num_samples = len(self.y)
        self.seq_len = self.X.shape[1]
        self.feature_dim = self.X.shape[2]

    def __len__(self):
        return self.num_samples

    def normalize_sample(self, x):
        """
        어깨 중심 정규화 (Body-center normalization)
        - 기준점: 양쪽 어깨의 중심
        - 스케일: 어깨 너비 (카메라 거리 보정)
        """
        T, D = x.shape
        
        # 데이터 구조: Face(26*3=78) + Pose(6*4=24) + Left(21*3=63) + Right(21*3=63) = 228
        # Face: 0~77 (26개 * 3)
        # Pose: 78~101 (6개 * 4, 마지막 6개는 visibility)
        # Left: 102~164 (21개 * 3)
        # Right: 165~227 (21개 * 3)
        
        face_dim = 26 * 3  # 78
        pose_dim = 6 * 4  # 24 (x, y, z, visibility)
        pose_start = face_dim  # 78
        pose_coords_end = pose_start + 6 * 3  # 78 + 18 = 96 (x, y, z만)
        
        # Pose 좌표만 추출 (visibility 제외)
        pose_coords = x[:, pose_start:pose_coords_end].reshape(T, 6, 3)  # (T, 6, 3)
        
        # POSE_UPPER_IDX = [11, 12, 13, 14, 15, 16] (원본 데이터는 23개만 저장)
        # 어깨는 원본 Pose 인덱스 11(왼쪽), 12(오른쪽)
        # 새로운 구조에서는 POSE_UPPER_IDX[0]=11, POSE_UPPER_IDX[1]=12
        left_shoulder = pose_coords[:, 0, :]  # (T, 3) - 첫 번째가 원본 인덱스 11
        right_shoulder = pose_coords[:, 1, :]  # (T, 3) - 두 번째가 원본 인덱스 12
        
        # 어깨가 검출되지 않은 경우 대체 기준 사용
        shoulder_valid = np.any(left_shoulder != 0, axis=1) & np.any(right_shoulder != 0, axis=1)
        
        # 어깨 중심 계산
        shoulder_center = (left_shoulder + right_shoulder) / 2.0  # (T, 3)
        
        # 어깨 너비 계산 (유클리드 거리)
        shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=1, keepdims=True)  # (T, 1)
        shoulder_width[shoulder_width == 0] = 1.0  # 0 나누기 방지
        
        # 어깨가 검출되지 않은 프레임은 프레임별 평균 사용 (Fallback)
        for t in range(T):
            if not shoulder_valid[t]:
                # Face 좌표 평균 사용 (코 근처)
                face_coords = x[t, :face_dim].reshape(-1, 3)  # (26, 3)
                mask = np.any(face_coords != 0, axis=1)
                if np.any(mask):
                    shoulder_center[t] = np.mean(face_coords[mask], axis=0)
                # 어깨 너비는 이전 프레임 값 사용 또는 기본값
                if t > 0:
                    shoulder_width[t] = shoulder_width[t-1]
                else:
                    shoulder_width[t] = 1.0
        
        # 정규화: Face + Pose 좌표 + Hand 좌표
        # Face 좌표 정규화
        face_coords = x[:, :face_dim].reshape(T, 26, 3)  # (T, 26, 3)
        face_centered = face_coords - shoulder_center[:, np.newaxis, :]
        face_norm = face_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)
        
        # Pose 좌표 정규화 (visibility는 그대로 유지)
        pose_centered = pose_coords - shoulder_center[:, np.newaxis, :]
        pose_norm = pose_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)
        pose_visibility = x[:, pose_coords_end:pose_start + pose_dim]  # (T, 6) - visibility
        pose_norm_with_vis = np.concatenate([
            pose_norm.reshape(T, 6 * 3),
            pose_visibility
        ], axis=1)  # (T, 24)
        
        # Hand 좌표 정규화
        left_hand = x[:, pose_start + pose_dim:pose_start + pose_dim + 21*3].reshape(T, 21, 3)
        right_hand = x[:, pose_start + pose_dim + 21*3:].reshape(T, 21, 3)
        left_hand_centered = left_hand - shoulder_center[:, np.newaxis, :]
        right_hand_centered = right_hand - shoulder_center[:, np.newaxis, :]
        left_hand_norm = left_hand_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)
        right_hand_norm = right_hand_centered / (shoulder_width[:, np.newaxis, :] + 1e-8)
        
        # 재조합: Face(78) + Pose(24) + Left(63) + Right(63) = 228
        x_norm = np.concatenate([
            face_norm.reshape(T, 78),  # Face: 26 * 3 = 78
            pose_norm_with_vis,
            left_hand_norm.reshape(T, 63),
            right_hand_norm.reshape(T, 63)
        ], axis=1)
        
        return x_norm.astype(np.float32)

    def __getitem__(self, idx):
        # 디스크에서 해당 인덱스의 데이터만 읽어옴 (이때 메모리 사용)
        # float16 -> float32 변환 (PyTorch 학습을 위해)
        x_sample = np.array(self.X[idx]).astype(np.float32)
        y_sample = self.y[idx]
        
        # 정규화 수행
        x_sample = self.normalize_sample(x_sample)
        
        return torch.FloatTensor(x_sample), torch.LongTensor([y_sample]) # y를 텐서로

# ==========================================
# 3. 데이터 로드 준비
# ==========================================
print(f"\n📂 데이터셋 로드 중 (경로: {DATA_PATH})...")
if not os.path.exists(DATA_PATH):
    print("❌ 데이터 경로가 없습니다. data_augmentation_plus.py를 먼저 실행하세요.")
    sys.exit(1)

# 클래스 정보 로드
classes = np.load(os.path.join(DATA_PATH, 'classes.npy'), allow_pickle=True)
num_classes = len(classes)

# 데이터셋 인스턴스 생성
train_dataset = SignLanguageDataset(DATA_PATH)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

print(f"📊 데이터 정보:")
print(f"   - 총 샘플 수: {len(train_dataset)}")
print(f"   - 입력 형태: (Seq: {train_dataset.seq_len}, Dim: {train_dataset.feature_dim})")
print(f"   - 클래스 수: {num_classes}")

# ==========================================
# 4. Bi-LSTM 모델 정의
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
        
        # Layer 1
        self.lstm1 = nn.LSTM(
            input_size=512, 
            hidden_size=256, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        
        # Layer 2
        self.lstm2 = nn.LSTM(
            input_size=256 * 2, 
            hidden_size=128, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        self.dropout = nn.Dropout(0.4) # 데이터가 많아졌으므로 드롭아웃 약간 증가
        
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        # x: (Batch, Seq, Dim)
        x = self.feature_extract(x) 
        
        # Padding Masking (속도 최적화)
        non_zero_frames = (x.abs().sum(dim=2) > 0).long()
        lengths = non_zero_frames.sum(dim=1)
        lengths = torch.clamp(lengths, min=1).cpu()

        packed_input = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        
        packed_output1, _ = self.lstm1(packed_input)
        output_packed, (hidden, cell) = self.lstm2(packed_output1)
        
        # Last Hidden State (Bi-directional)
        hidden_forward = hidden[-2, :, :]
        hidden_backward = hidden[-1, :, :]
        
        cat_hidden = torch.cat((hidden_forward, hidden_backward), dim=1) 
        x = self.dropout(cat_hidden)
        x = self.fc(x)
        
        return x

# 모델 생성
model = SignLanguageBiLSTM(
    input_dim=train_dataset.feature_dim, 
    hidden_dim=512, 
    num_classes=num_classes, 
    seq_len=train_dataset.seq_len
).to(device)

# ==========================================
# 5. 학습 루프
# ==========================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

print(f"\n🚀 학습 시작 (Epochs: {EPOCHS}, Batch: {BATCH_SIZE})...")
print(f"   - 사용 장치: {device}")
if device.type == 'cuda':
    print(f"   - GPU 메모리 사용량: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB / {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

history = {'loss': [], 'acc': [], 'f1': []}
best_loss = float('inf')

model.train()

for epoch in range(EPOCHS):
    epoch_loss = 0
    correct = 0
    total = 0
    all_predicted = []
    all_labels = []
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
    
    for batch_X, batch_y in progress_bar:
        batch_X = batch_X.to(device)
        batch_y = batch_y.squeeze().to(device) # (Batch, 1) -> (Batch,)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
        
        # F1-score 계산을 위해 예측값과 실제값 수집
        all_predicted.extend(predicted.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())
        
        progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    # Epoch 결과 정리
    avg_loss = epoch_loss / len(train_loader)
    accuracy = 100 * correct / total
    f1 = f1_score(all_labels, all_predicted, average='weighted') * 100  # weighted F1-score
    
    history['loss'].append(avg_loss)
    history['acc'].append(accuracy)
    history['f1'].append(f1)
    
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%, F1-Score: {f1:.2f}%")
    
    scheduler.step(avg_loss)
    
    # 모델 저장 (v2)
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "best_model_augmented_v2.pth")
        print(f"💾 Best Model Saved (Loss: {best_loss:.4f})")
    
    # 정확도가 99.5% 이상이면 조기 종료 (과적합 방지)
    if accuracy > 99.5:
        print("🎉 목표 정확도 도달! 학습을 종료합니다.")
        break

# 최종 저장 및 그래프
print("\n[완료] 학습이 끝났습니다.")
torch.save(model.state_dict(), "final_model_augmented_v2.pth")

plt.figure(figsize=(18, 4))
plt.subplot(1, 3, 1)
plt.plot(history['loss'], label='Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1, 3, 2)
plt.plot(history['acc'], label='Accuracy')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.subplot(1, 3, 3)
plt.plot(history['f1'], label='F1-Score', color='green')
plt.title('Training F1-Score')
plt.xlabel('Epoch')
plt.ylabel('F1-Score (%)')
plt.legend()
plt.tight_layout()
plt.savefig('training_result_augmented_v2.png')
print("📊 학습 결과 그래프 저장 완료: training_result_augmented_v2.png")

