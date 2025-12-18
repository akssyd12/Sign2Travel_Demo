import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import copy

# --- [설정] ---
actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '메뉴', '무엇', '식당',
    '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', 'None'
])

DATA_PATH = os.path.join('/home/t25331/v0.5src/ai/Raw_Videos_Mobile/MP_Data_New_v2_60frame')
sequence_length = 60  # 키포인트 추출 시 사용한 프레임 수에 맞춰 변경

# 학습 하이퍼파라미터
BATCH_SIZE = 32
LEARNING_RATE = 0.0005  # 학습률 낮춤 (더 안정적)
NUM_EPOCHS = 400
EARLY_STOPPING_PATIENCE = 50  # 50 에폭 동안 개선 없으면 중단
DROPOUT_RATE = 0.3  # 드롭아웃 추가

# 1. 데이터 불러오기
label_map = {label:num for num, label in enumerate(actions)}
sequences_data, labels = [], []

print("데이터 개수 파악 및 로딩 시작...")

# [단계 1] 진행바를 위해 전체 폴더 개수 먼저 세기
total_folders = 0
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    if os.path.exists(action_path):
        total_folders += len(os.listdir(action_path))
    else:
        print(f"[경고] {action} 폴더가 경로에 없습니다: {action_path}")

# [단계 2] 실제 데이터 로딩
with tqdm(total=total_folders, desc="데이터 로딩 중", unit="seq") as pbar:
    for action in actions:
        sequence = 0
        while True:
            folder_path = os.path.join(DATA_PATH, action, str(sequence))
            if not os.path.exists(folder_path):
                break

            window = []
            try:
                is_valid = True
                for frame_num in range(sequence_length):
                    file_path = os.path.join(folder_path, "{}.npy".format(frame_num))
                    if not os.path.exists(file_path):
                        is_valid = False
                        break

                if is_valid:
                    for frame_num in range(sequence_length):
                        res = np.load(os.path.join(folder_path, "{}.npy".format(frame_num)))
                        window.append(res)
                    sequences_data.append(window)
                    labels.append(label_map[action])
            except Exception as e:
                pass

            sequence += 1
            pbar.set_postfix({'Action': action, 'Seq': sequence})
            pbar.update(1)

X = np.array(sequences_data)
y = np.array(labels)

# 데이터 로드 결과 확인
print(f"\n총 로드된 데이터 개수: {len(X)}개")
unique, counts = np.unique(y, return_counts=True)
print("클래스별 분포:")
for i, count in zip(unique, counts):
    print(f" - {actions[i]}: {count}개")

if len(X) == 0:
    print("!! 데이터가 없습니다. 경로를 확인하세요.")
    exit()

# 2. 데이터 정규화 (각 프레임별로 정규화)
print("\n데이터 정규화 중...")
X_reshaped = X.reshape(-1, X.shape[-1])  # (N*T, features)
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X_reshaped)
X_normalized = X_normalized.reshape(X.shape)  # (N, T, features)
print("✅ 정규화 완료")

# 3. 데이터 분할 (Train / Validation / Test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X_normalized, y, test_size=0.2, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(f"\n데이터 분할:")
print(f"  Train: {len(X_train)}개")
print(f"  Validation: {len(X_val)}개")
print(f"  Test: {len(X_test)}개")

# 4. 클래스 불균형 처리 (Weighted Loss)
class_counts = np.bincount(y_train)
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(class_weights)  # 정규화
class_weights_tensor = torch.FloatTensor(class_weights).cuda() if torch.cuda.is_available() else torch.FloatTensor(class_weights)

# 5. PyTorch용 텐서 변환 및 데이터셋 생성
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.LongTensor(y_train)
X_val_tensor = torch.FloatTensor(X_val)
y_val_tensor = torch.LongTensor(y_val)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.LongTensor(y_test)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 6. 개선된 모델 설계
class ImprovedLSTMModel(nn.Module):
    def __init__(self, num_classes, input_size=258, hidden_size1=128, hidden_size2=256, hidden_size3=128, dropout_rate=0.3):
        super(ImprovedLSTMModel, self).__init__()
        
        # LSTM 레이어들 (더 큰 hidden size)
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True, bidirectional=False)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True, bidirectional=False)
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True, bidirectional=False)
        
        # 드롭아웃 추가
        self.dropout = nn.Dropout(dropout_rate)
        
        # Fully Connected 레이어들
        self.fc1 = nn.Linear(hidden_size3, 128)
        self.bn1 = nn.BatchNorm1d(128)  # 배치 정규화 추가
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, num_classes)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        # LSTM 레이어들
        x, _ = self.lstm1(x)
        x = self.dropout(x)  # LSTM 출력에 드롭아웃
        
        x, _ = self.lstm2(x)
        x = self.dropout(x)
        
        _, (hidden, _) = self.lstm3(x)
        x = hidden[-1]  # 마지막 hidden state 사용
        
        # Fully Connected 레이어들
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

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"\n사용 장치: {device}")

model = ImprovedLSTMModel(num_classes=len(actions), dropout_rate=DROPOUT_RATE).to(device)

# 7. 학습 설정
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)  # Weighted Loss
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)  # Weight decay 추가
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=15
)  # 학습률 스케줄러

# 8. Early Stopping을 위한 변수
best_val_f1 = 0.0
best_model_state = None
patience_counter = 0

print("\n학습 시작...")
print("=" * 80)

for epoch in range(NUM_EPOCHS):
    # ========== Train ==========
    model.train()
    train_loss = 0.0
    train_preds = []
    train_targets = []

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        
        # Gradient Clipping (폭발하는 gradient 방지)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_preds.extend(predicted.cpu().numpy())
        train_targets.extend(targets.cpu().numpy())

    train_loss /= len(train_loader)
    train_acc = accuracy_score(train_targets, train_preds)
    train_f1 = f1_score(train_targets, train_preds, average='weighted')

    # ========== Validation ==========
    model.eval()
    val_loss = 0.0
    val_preds = []
    val_targets = []

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            val_preds.extend(predicted.cpu().numpy())
            val_targets.extend(targets.cpu().numpy())

    val_loss /= len(val_loader)
    val_acc = accuracy_score(val_targets, val_preds)
    val_f1 = f1_score(val_targets, val_preds, average='weighted')

    # 학습률 스케줄러 업데이트
    scheduler.step(val_f1)

    # Early Stopping 체크
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_model_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
    else:
        patience_counter += 1

    # 진행 상황 출력
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}]')
        print(f'  Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}')
        print(f'  Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | Best: {best_val_f1:.4f}')
        print(f'  LR: {optimizer.param_groups[0]["lr"]:.6f} | Patience: {patience_counter}/{EARLY_STOPPING_PATIENCE}')
        print("-" * 80)

    # Early Stopping
    if patience_counter >= EARLY_STOPPING_PATIENCE:
        print(f"\n⏹️  Early Stopping! {EARLY_STOPPING_PATIENCE} 에폭 동안 개선 없음")
        print(f"   최고 Validation F1: {best_val_f1:.4f}")
        break

# 최고 모델 로드
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    print("\n✅ 최고 모델로 복원 완료")

print("\n학습 완료!")

# 9. 최종 테스트셋 평가
model.eval()
test_preds = []
test_targets = []

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        test_preds.extend(predicted.cpu().numpy())
        test_targets.extend(targets.cpu().numpy())

final_acc = accuracy_score(test_targets, test_preds)
final_f1 = f1_score(test_targets, test_preds, average='weighted')

print(f"\n{'='*80}")
print(f"[최종 테스트셋 결과]")
print(f"{'='*80}")
print(f"Accuracy: {final_acc:.4f}")
print(f"F1 Score (weighted): {final_f1:.4f}")
print(f"\n[클래스별 상세 결과]")
print(classification_report(test_targets, test_preds, target_names=actions))
print(f"{'='*80}")

# 10. 모델 저장
save_path = 'improved_model.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'scaler': scaler,
    'sequence_length': sequence_length,
    'actions': actions,
    'test_acc': final_acc,
    'test_f1': final_f1
}, save_path)
print(f"\n✅ 모델 저장됨: {save_path}")

