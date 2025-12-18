import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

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
DATA_PATH = "./aidata/dataset_augmented"  # 증강된 데이터 경로
BATCH_SIZE = 64                    # 데이터가 많아졌으므로 배치 사이즈 증가 (32 -> 64)
EPOCHS = 500                       # 증강 데이터이므로 에포크 충분히
LEARNING_RATE = 0.001

# GPU 0번 강제 할당
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"\n✅ 사용 장치: {device}")
if device.type == 'cuda':
    print(f"   GPU 모델: {torch.cuda.get_device_name(0)}")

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
        단일 샘플(Sequence, Feature)에 대한 정규화 수행
        """
        # (Seq, Feat) -> (Seq, Landmarks, 3)
        # Feature dim이 3의 배수가 아니면 정규화 스킵
        if x.shape[-1] % 3 != 0: 
            return x
            
        T, D = x.shape
        x_reshaped = x.reshape(T, -1, 3)
        
        # 마스킹 (0이 아닌 유효 데이터만)
        mask = np.any(x_reshaped != 0, axis=2, keepdims=True)
        
        # 중심점 계산 (Centering)
        # 프레임별 평균 좌표 구하기
        sum_vals = np.sum(x_reshaped, axis=1, keepdims=True)
        count_vals = np.sum(mask, axis=1, keepdims=True)
        count_vals[count_vals == 0] = 1
        mean_vals = sum_vals / count_vals
        
        x_centered = (x_reshaped - mean_vals) * mask
        
        # 스케일링 (Scaling) -> -1 ~ 1 범위
        max_vals = np.max(np.abs(x_centered), axis=(1, 2), keepdims=True)
        max_vals[max_vals == 0] = 1
        
        x_norm = x_centered / max_vals
        
        return x_norm.reshape(T, D)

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
    print("❌ 데이터 경로가 없습니다. augment_data.py를 먼저 실행하세요.")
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

history = {'loss': [], 'acc': []}
best_loss = float('inf')

model.train()

for epoch in range(EPOCHS):
    epoch_loss = 0
    correct = 0
    total = 0
    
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
        
        progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    # Epoch 결과 정리
    avg_loss = epoch_loss / len(train_loader)
    accuracy = 100 * correct / total
    
    history['loss'].append(avg_loss)
    history['acc'].append(accuracy)
    
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
    
    scheduler.step(avg_loss)
    
    # 모델 저장
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "best_model_augmented.pth")
        print(f"💾 Best Model Saved (Loss: {best_loss:.4f})")
    
    # 정확도가 99.5% 이상이면 조기 종료 (과적합 방지)
    if accuracy > 99.5:
        print("🎉 목표 정확도 도달! 학습을 종료합니다.")
        break

# 최종 저장 및 그래프
print("\n[완료] 학습이 끝났습니다.")
torch.save(model.state_dict(), "final_model_augmented.pth")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history['loss'], label='Loss')
plt.title('Training Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history['acc'], label='Accuracy')
plt.title('Training Accuracy')
plt.legend()
plt.savefig('training_result_augmented.png')
print("📊 학습 결과 그래프 저장 완료: training_result_augmented.png")