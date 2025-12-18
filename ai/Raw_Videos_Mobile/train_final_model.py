import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score # [추가] 평가 지표 라이브러리
from tqdm import tqdm

# --- [설정] ---
actions = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신', '메뉴', '무엇', '식당',
     '안녕하세요', '약국', '어디', '이곳', '잃어버리다', '최고', '화장실', 'None'
])


DATA_PATH = os.path.join('/home/t25331/v0.5src/ai/Raw_Videos_Mobile/MP_Data_New')
sequence_length = 30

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

# 2. PyTorch용 텐서 변환 및 데이터셋 생성
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y)

X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.LongTensor(y_train)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.LongTensor(y_test)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 3. 모델 설계 (LSTM)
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

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치: {device}")

model = LSTMModel(num_classes=len(actions)).to(device)

# 4. 학습 설정
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. 학습 루프 (Acc, F1 추가)
num_epochs = 300 # [수정] 에폭 500으로 증가

print("\n학습 시작...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    # 에폭마다 모든 예측값과 정답을 모을 리스트
    all_preds = []
    all_targets = []

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 정확도 계산을 위해 예측값(가장 높은 확률의 인덱스) 추출
        _, predicted = torch.max(outputs, 1)

        # 리스트에 저장 (GPU 텐서를 CPU로 옮겨야 sklearn 사용 가능)
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    if (epoch + 1) % 10 == 0:
        epoch_loss = running_loss / len(train_loader)

        # Sklearn을 이용해 정확도와 F1 Score 계산
        epoch_acc = accuracy_score(all_targets, all_preds)
        # weighted: 클래스 불균형을 고려하여 가중 평균 계산
        epoch_f1 = f1_score(all_targets, all_preds, average='weighted')

        print(f'Epoch [{epoch+1}/{num_epochs}] '
              f'Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | F1: {epoch_f1:.4f}')

print("학습 완료!")

# 6. 최종 테스트셋 평가 (중요: 학습 데이터 말고 테스트 데이터 점수 확인)
model.eval() # 평가 모드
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

print(f"\n[최종 테스트셋 결과]")
print(f"Accuracy: {final_acc:.4f}")
print(f"F1 Score: {final_f1:.4f}")

# 7. 모델 저장
save_path = 'final_final_model.pt'
torch.save(model.state_dict(), save_path)
print(f"모델 저장됨: {save_path}")