import os
import sys
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==================================================================================
# [설정] 학습 이어하기 및 에포크 설정
# ==================================================================================
RESUME_TRAINING = True  # True면 기존 best_model.pth를 불러와서 이어서 학습함
EPOCHS = 500            # 에포크를 500으로 대폭 늘림
CHECKPOINT_PATH = "best_model.pth"
# ==================================================================================

# 0. 라이브러리 로드 및 호환성 체크
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
except ImportError as e:
    error_msg = str(e)
    print("\n" + "!"*80)
    print("❌ [치명적 오류 감지] PyTorch 실행 불가")
    print(f"원본 에러: {error_msg}")
    print("-" * 80)
    
    print("🕵️ [에러 정밀 분석]")
    if "libcusparseLt.so.0" in error_msg:
        print("👉 원인: CUDA 라이브러리(libcusparse) 버전 불일치")
    elif "libnccl.so.2" in error_msg:
        print("👉 원인: GPU 통신 라이브러리(NCCL) 누락")
    elif "libcublas.so" in error_msg:
        print("👉 원인: BLAS 선형대수 라이브러리 누락")
    else:
        print("👉 원인: 알 수 없는 호환성 문제")

    print("\n💡 [확실한 해결 방법]")
    print("기존 패키지를 제거하고 호환 버전을 재설치하세요.")
    print("pip uninstall -y torch torchvision torchaudio")
    print("pip install --user --force-reinstall torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121")
    print("!"*80 + "\n")
    sys.exit(1)

# ==========================================
# 1. GPU 설정 (0번 GPU 강제 할당)
# ==========================================
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

try:
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print("\n" + "="*40)
        print(f"✅ GPU 가속 활성화됨: {torch.cuda.get_device_name(0)}")
        print("="*40)
    else:
        raise RuntimeError("CUDA unavailable")
except Exception as e:
    print(f"\n⚠️ [경고] GPU를 사용할 수 없습니다: {e}")
    device = torch.device('cpu')

# ==========================================
# 2. 데이터 로드 및 정규화
# ==========================================
DATA_PATH = "./aidata/dataset_output"

print("\n[1] 데이터를 로드 중입니다...")
if not os.path.exists(DATA_PATH):
    print(f"❌ 데이터 폴더({DATA_PATH})가 없습니다.")
    sys.exit(1)

try:
    X_train_np = np.load(os.path.join(DATA_PATH, 'X_train.npy'))
    y_train_np = np.load(os.path.join(DATA_PATH, 'y_train.npy'))
    classes = np.load(os.path.join(DATA_PATH, 'classes.npy'), allow_pickle=True)
except FileNotFoundError:
    print("❌ 필요한 .npy 파일이 없습니다.")
    sys.exit(1)

# --- 데이터 정규화 함수 ---
def normalize_data(X_data):
    """
    입력 데이터를 사람 중심(0,0)으로 이동시키고, 크기를 -1~1로 스케일링
    """
    print("🧹 데이터 정규화(Normalization) 진행 중...")
    N, T, D = X_data.shape
    
    if D % 3 != 0:
        print(f"⚠️ 경고: Feature Dim({D})이 3의 배수가 아닙니다. 정규화를 스킵합니다.")
        return X_data
        
    X_reshaped = X_data.reshape(N, T, -1, 3) 
    
    # 0이 아닌 값만 유효한 랜드마크로 간주
    mask = np.any(X_reshaped != 0, axis=3, keepdims=True)
    
    # 중심점(Mean) 계산
    sum_vals = np.sum(X_reshaped, axis=2, keepdims=True)
    count_vals = np.sum(mask, axis=2, keepdims=True)
    count_vals[count_vals == 0] = 1 
    mean_vals = sum_vals / count_vals 
    
    # Centering
    X_centered = (X_reshaped - mean_vals) * mask
    
    # Scaling
    max_vals = np.max(np.abs(X_centered), axis=(2, 3), keepdims=True)
    max_vals[max_vals == 0] = 1 
    
    X_norm = X_centered / max_vals
    
    return X_norm.reshape(N, T, D)

# 정규화 실행
X_train_np = normalize_data(X_train_np)

# 데이터 형태 확인
num_samples, seq_len, input_dim = X_train_np.shape
num_classes = len(classes)

print(f"\n📊 데이터셋 정보 (정규화 완료):")
print(f"   - 샘플 수: {num_samples}")
print(f"   - 시퀀스 길이: {seq_len}")
print(f"   - 입력 차원: {input_dim}")
print(f"   - 클래스 수: {num_classes}")

# PyTorch Tensor로 변환
X_train = torch.FloatTensor(X_train_np)
y_train = torch.LongTensor(y_train_np)

# DataLoader
BATCH_SIZE = 32
dataset = TensorDataset(X_train, y_train)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ==========================================
# 3. 모델 설계 (Bi-directional LSTM)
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
        self.dropout = nn.Dropout(0.3)
        
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        x = self.feature_extract(x) 
        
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

model = SignLanguageBiLSTM(input_dim, 512, num_classes, seq_len).to(device)

# ==========================================
# 4. 학습 설정 및 Resume 로직
# ==========================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

# [이어하기 로직]
start_epoch = 0
best_loss = float('inf')

if RESUME_TRAINING and os.path.exists(CHECKPOINT_PATH):
    print(f"\n🔄 기존 모델({CHECKPOINT_PATH})을 발견했습니다. 학습을 이어갑니다...")
    try:
        # 모델 가중치 로드
        model.load_state_dict(torch.load(CHECKPOINT_PATH))
        print("✅ 모델 가중치 로드 성공!")
        # 참고: 정확한 resume을 위해서는 optimizer 상태도 불러와야 하지만,
        # 학습률 리셋 효과(Warm restart)를 위해 optimizer는 새로 시작합니다.
    except Exception as e:
        print(f"⚠️ 모델 로드 실패 (처음부터 다시 시작합니다): {e}")

history = {'loss': [], 'acc': []}

print(f"\n🚀 [2] 학습을 시작합니다 (총 {EPOCHS} Epochs)...")
model.train() 

for epoch in range(EPOCHS):
    epoch_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
    
    for batch_X, batch_y in progress_bar:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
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
    
    avg_loss = epoch_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    history['loss'].append(avg_loss)
    history['acc'].append(accuracy)
    
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
    
    scheduler.step(avg_loss)
    
    # Loss가 더 떨어지면 저장 (덮어쓰기)
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"💾 Best Model Saved (Loss: {best_loss:.4f})")
    
    if avg_loss < 0.0001:
        print("🎉 조기 종료")
        break

# 결과 저장
print("\n[3] 학습 완료.")
torch.save(model.state_dict(), "final_model.pth")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history['loss'], label='Loss')
plt.title('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history['acc'], label='Accuracy')
plt.title('Accuracy')
plt.legend()
plt.savefig('training_history_extended.png')
print("📊 그래프 저장 완료")