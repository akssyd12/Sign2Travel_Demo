import os
import sys
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==================================================================================
# [서버 환경 진단 및 에러 분석]
# 라이브러리 로드 시 발생하는 에러를 구체적으로 분석하여 가이드를 제공합니다.
# ==================================================================================

# 0. 라이브러리 로드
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
        print("   설명: 현재 설치된 PyTorch가 서버의 최신 CUDA 버전을 인식하지 못합니다.")
    
    elif "libnccl.so.2" in error_msg:
        print("👉 원인: GPU 통신 라이브러리(NCCL) 누락")
        print("   설명: 멀티 GPU 통신에 필수적인 파일이 설치되지 않았거나 경로를 못 찾고 있습니다.")
        print("         보통 '--user' 설치 시 의존성 패키지가 꼬였을 때 발생합니다.")
        
    elif "libcublas.so" in error_msg:
        print("👉 원인: BLAS 선형대수 라이브러리 누락")
        print("   설명: 행렬 연산을 담당하는 핵심 부품이 없습니다.")
    
    else:
        print("👉 원인: 알 수 없는 호환성 문제")

    print("\n💡 [확실한 해결 방법]")
    print("기존에 꼬인 패키지를 모두 지우고, 의존성 파일이 포함된 버전을 강제로 재설치해야 합니다.")
    print("아래 명령어를 터미널에 복사해서 실행하세요 (한 줄씩 차례대로):")
    
    print("\n# 1. 기존 패키지 제거 (충돌 방지)")
    print("pip uninstall -y torch torchvision torchaudio")
    
    print("\n# 2. 호환 버전 재설치 (NCCL, cuBLAS 등 모든 부품 포함)")
    print("pip install --user --force-reinstall torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121")
    
    print("\n(설치가 완료되면 다시 python train_model.py를 실행하세요)")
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
    print("   CPU 모드로 실행합니다. (학습 속도가 매우 느릴 수 있습니다)")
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
BATCH_SIZE = 128
dataset = TensorDataset(X_train, y_train)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ==========================================
# 3. 모델 설계 (Bi-directional LSTM)
# ==========================================
class SignLanguageBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, seq_len):
        super(SignLanguageBiLSTM, self).__init__()
        
        # 정규화된 데이터이므로 BatchNorm 사용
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
        # 1. 차원 축소
        x = self.feature_extract(x) 
        
        # 2. 유효 길이 계산 (Padding Masking)
        non_zero_frames = (x.abs().sum(dim=2) > 0).long()
        lengths = non_zero_frames.sum(dim=1)
        lengths = torch.clamp(lengths, min=1).cpu()

        # 3. LSTM Packing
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
# 4. 학습 설정 및 실행
# ==========================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

EPOCHS = 100
history = {'loss': [], 'acc': []}
best_loss = float('inf')

print("\n🚀 [2] 학습을 시작합니다...")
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
    
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "best_model.pth")
        print(f"💾 Best Model Saved")
    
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
plt.savefig('training_history.png')
print("📊 그래프 저장 완료")