# test_video_recognition.py
"""
비디오 파일 전체를 한 번에 처리하여 수어 인식
기존 test_sign2speech.py와 동일한 방식으로 작동
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn

# 로그 억제
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"

AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(AI_BASE_DIR)

from feature_extractor import extract_keypoints_from_video

# =========================================================
# 설정 (test_sign2speech.py와 동일)
# =========================================================
DATASET_PATH = os.path.join(AI_BASE_DIR, "aidata/dataset_augmented")
CLASSES_FILE = os.path.join(DATASET_PATH, "classes.npy")
MODEL_PATH = os.path.join(AI_BASE_DIR, "best_model_augmented.pth")

# [중요] 비교 분석에서 91% 유사도를 기록한 설정값
ROTATE_VIDEO_90 = True   
FLIP_VIDEO = True       

INPUT_SIZE = 1599   
HIDDEN_SIZE = 128   
SEQ_LEN = 407       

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
# 메인 함수
# =========================================================
def recognize_video(video_path: str):
    """
    비디오 파일 전체를 처리하여 단어 인식
    """
    print("="*60)
    print("비디오 파일 수어 인식")
    print("="*60)
    print(f"비디오 파일: {video_path}")
    
    if not os.path.exists(video_path):
        print(f"❌ 비디오 파일을 찾을 수 없습니다: {video_path}")
        return None
    
    # 클래스 로드
    if not os.path.exists(CLASSES_FILE):
        print(f"❌ 클래스 파일을 찾을 수 없습니다: {CLASSES_FILE}")
        return None
    
    classes = np.load(CLASSES_FILE, allow_pickle=True)
    idx_to_gloss = {i: str(c) for i, c in enumerate(classes)}
    num_classes = len(classes)
    print(f"✅ 클래스 로드 완료: {num_classes}개 단어")
    
    # 모델 로드
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
        return None
    
    model = SignLanguageBiLSTM(INPUT_SIZE, HIDDEN_SIZE, num_classes, SEQ_LEN).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"✅ 모델 로드 완료")
    
    # 비디오 정보
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    cap.release()
    
    print(f"\n비디오 정보:")
    print(f"  - FPS: {fps:.2f}")
    print(f"  - 총 프레임: {total_frames}")
    print(f"  - 재생 시간: {duration:.2f}초")
    print(f"\n전처리 옵션:")
    print(f"  - 회전 90도: {ROTATE_VIDEO_90}")
    print(f"  - 좌우 반전: {FLIP_VIDEO}")
    
    # 키포인트 추출
    print(f"\n📝 키포인트 추출 중...")
    input_tensor = extract_keypoints_from_video(
        video_path, 
        seq_len=SEQ_LEN, 
        input_size=INPUT_SIZE,
        rotate_90=ROTATE_VIDEO_90,
        flip_horizontal=FLIP_VIDEO
    )
    input_tensor = input_tensor.to(device)
    
    print(f"✅ 키포인트 추출 완료 (shape: {input_tensor.shape})")
    
    # 예측
    print(f"\n🔍 모델 예측 중...")
    with torch.no_grad():
        outputs = model(input_tensor) 
        probs = torch.nn.functional.softmax(outputs, dim=1)
        predicted_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_idx].item()
        
        # Top-5 예측
        top5_probs, top5_indices = torch.topk(probs, 5, dim=1)
    
    # 결과 출력
    predicted_word = idx_to_gloss.get(predicted_idx, "UNKNOWN")
    
    print("\n" + "="*60)
    print("인식 결과")
    print("="*60)
    print(f"예측 단어: {predicted_word}")
    print(f"신뢰도: {confidence:.2%}")
    print(f"\nTop-5 예측:")
    for i in range(5):
        idx = top5_indices[0][i].item()
        prob = top5_probs[0][i].item()
        word = idx_to_gloss.get(idx, "UNKNOWN")
        marker = "✅" if i == 0 else "  "
        print(f"{marker} {i+1}. {word} ({prob:.2%})")
    print("="*60)
    
    return {
        "word": predicted_word,
        "confidence": confidence,
        "top5": [(idx_to_gloss.get(top5_indices[0][i].item(), "UNKNOWN"), 
                  top5_probs[0][i].item()) 
                 for i in range(5)]
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='비디오 파일로 수어 인식')
    parser.add_argument('video', nargs='?', default=None,
                       help='비디오 파일 경로')
    args = parser.parse_args()
    
    # 비디오 파일 경로 결정
    if args.video:
        video_path = args.video
    else:
        # 기본 비디오 파일들
        default_videos = [
            os.path.join(AI_BASE_DIR, "aidata/IMG_6010.mp4"),
            os.path.join(AI_BASE_DIR, "aidata/test_video.mp4"),
        ]
        
        video_path = None
        for vf in default_videos:
            if os.path.exists(vf):
                video_path = vf
                break
        
        if not video_path:
            print("❌ 테스트할 비디오 파일을 찾을 수 없습니다.")
            print("사용법: python test_video_recognition.py [비디오_파일_경로]")
            return
    
    result = recognize_video(video_path)
    
    if result:
        # "안녕하세요" 관련 단어인지 확인
        hello_words = ["안녕", "안녕하세요", "안녕하십니까"]
        if any(hw in result["word"] for hw in hello_words):
            print("\n✅ '안녕하세요' 관련 단어가 인식되었습니다!")
        elif result["confidence"] < 0.5:
            print("\n⚠️  신뢰도가 낮습니다. 다른 단어일 수 있습니다.")


if __name__ == "__main__":
    main()

