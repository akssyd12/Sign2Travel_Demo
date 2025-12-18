#test_sign2speech.py
import os
# [설정] 로그 억제
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"

import torch
import torch.nn as nn
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from feature_extractor import extract_keypoints_from_video
from call_llm import convert_gloss_to_text

# =========================================================
# [설정] 데이터 경로 및 파라미터
# =========================================================
DATASET_PATH = "./aidata/dataset_augmented"
CLASSES_FILE = os.path.join(DATASET_PATH, "classes.npy")
MODEL_PATH = "./best_model_augmented.pth"
VIDEO_PATH = "./aidata/IMG_6010.mp4" 

# [중요] 비교 분석에서 91% 유사도를 기록한 설정값입니다.
# 이 설정이 꺼져 있어서 인식이 안 됐던 것입니다.
ROTATE_VIDEO_90 = True   
FLIP_VIDEO = True       

INPUT_SIZE = 1599   
HIDDEN_SIZE = 128   
SEQ_LEN = 407       

# =========================================================
# [Index -> Gloss 매핑 로드]
# =========================================================
if os.path.exists(CLASSES_FILE):
    try:
        classes = np.load(CLASSES_FILE, allow_pickle=True)
        IDX_TO_GLOSS = {i: str(c) for i, c in enumerate(classes)}
        NUM_CLASSES = len(classes)
        print(f"✅ 클래스 로드 완료: {NUM_CLASSES}개 단어")
    except Exception as e:
        print(f"❌ 클래스 로드 실패: {e}")
        sys.exit(1)
else:
    print(f"❌ 오류: 클래스 파일을 찾을 수 없습니다: {CLASSES_FILE}")
    sys.exit(1)

# =========================================================
# [1] Bi-LSTM 모델 클래스 (학습 코드와 동일해야 함)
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
# [2] 메인 파이프라인
# =========================================================
def run_pipeline():
    print("\n=== Sign2Speech 파이프라인 시작 ===")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")

    # 모델 초기화
    model = SignLanguageBiLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES, SEQ_LEN).to(device)
    
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            print(f"✅ 모델 로드 성공")
        except Exception as e:
            print(f"❌ 모델 로드 오류: {e}")
            return
    else:
        print(f"⚠️ 모델 파일 없음: {MODEL_PATH}")
        return
    
    model.eval()

    # Step 1: 특징 추출 (보정 옵션 전달)
    # 비교 분석에서 확인한 성공 옵션(ROTATE=True, FLIP=True)을 여기서 적용합니다.
    input_tensor = extract_keypoints_from_video(
        VIDEO_PATH, 
        seq_len=SEQ_LEN, 
        input_size=INPUT_SIZE,
        rotate_90=ROTATE_VIDEO_90,     # [중요]
        flip_horizontal=FLIP_VIDEO     # [중요]
    )
    input_tensor = input_tensor.to(device)

    # Step 2: 예측
    with torch.no_grad():
        outputs = model(input_tensor) 
        predicted_idx = torch.argmax(outputs, dim=1).item()
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence = probs[0][predicted_idx].item()

    # Step 3: 결과 출력
    print(f"\n🔍 예측 인덱스: {predicted_idx}")
    print(f"📊 신뢰도(Confidence): {confidence:.4f}")
    
    if predicted_idx in IDX_TO_GLOSS:
        predicted_word = IDX_TO_GLOSS[predicted_idx]
        predicted_glosses = [predicted_word]
    else:
        predicted_glosses = []
        print(f"⚠️ Unknown Index: {predicted_idx}")
    
    print(f"🗣️  예측 단어: {predicted_glosses}")

    # Step 4: LLM 변환
    if predicted_glosses:
        print("\n🤖 LLM 문장 생성 요청 중...")
        final_sentence = convert_gloss_to_text(predicted_glosses)
    else:
        final_sentence = "(예측 실패)"

    print("\n" + "="*40)
    print("🎬  최종 결과 (Final Result)")
    print("="*40)
    print(f"📝 번역 결과 : \"{final_sentence}\"")
    print("="*40)

if __name__ == "__main__":
    run_pipeline()