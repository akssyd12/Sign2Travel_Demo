# add_nothing_class.py
"""
"nothing" 클래스를 기존 데이터셋에 추가하는 스크립트
- 의미 없는 동작 (차렷 자세, 뒷짐진 자세, 수어 동작을 하려다 마는 자세, 머리 긁는 자세 등)의 키포인트 JSON 파일들을 수집
- 기존 데이터셋에 "nothing" 클래스를 추가하여 재학습 가능하도록 함
"""

import os 
import json
import numpy as np
import shutil
from pathlib import Path

# =========================================================
# 설정
# =========================================================
KEYPOINTS_DIR = "./aidata/keypoints"  # nothing 클래스 JSON 파일들이 있는 디렉토리
NOTHING_CLASS_NAME = "nothing"  # 클래스 이름
DATASET_OUTPUT_DIR = "./aidata/dataset_augmented"  # 기존 데이터셋 경로
NOTHING_JSON_DIR = "./aidata/keypoints/nothing"  # nothing 클래스 JSON 파일들이 모여있는 디렉토리

# =========================================================
# 1. nothing 클래스 JSON 파일 수집
# =========================================================
def collect_nothing_json_files(nothing_dir: str) -> list:
    """
    nothing 디렉토리에서 모든 JSON 파일 경로를 수집
    
    Returns:
        list: JSON 파일 경로 리스트
    """
    if not os.path.exists(nothing_dir):
        print(f"⚠️  '{nothing_dir}' 디렉토리가 없습니다.")
        print(f"   nothing 클래스 JSON 파일들을 이 디렉토리에 넣어주세요.")
        print(f"   예: 차렷 자세, 뒷짐진 자세, 머리 긁는 자세 등의 키포인트 JSON 파일들")
        return []
    
    json_files = []
    for root, dirs, files in os.walk(nothing_dir):
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))
    
    print(f"📂 nothing 클래스 JSON 파일 {len(json_files)}개 발견")
    return json_files


# =========================================================
# 2. 기존 데이터셋에 nothing 클래스 추가
# =========================================================
def add_nothing_class_to_dataset(nothing_json_files: list, dataset_dir: str):
    """
    nothing 클래스를 기존 데이터셋에 추가
    
    Args:
        nothing_json_files: nothing 클래스 JSON 파일 경로 리스트
        dataset_dir: 기존 데이터셋 디렉토리
    """
    if not nothing_json_files:
        print("❌ nothing 클래스 JSON 파일이 없습니다.")
        return False
    
    # 기존 데이터셋 로드
    X_train_path = os.path.join(dataset_dir, 'X_train.npy')
    y_train_path = os.path.join(dataset_dir, 'y_train.npy')
    classes_path = os.path.join(dataset_dir, 'classes.npy')
    
    if not all(os.path.exists(p) for p in [X_train_path, y_train_path, classes_path]):
        print("❌ 기존 데이터셋 파일을 찾을 수 없습니다.")
        print(f"   필요한 파일: {X_train_path}, {y_train_path}, {classes_path}")
        return False
    
    print("\n📊 기존 데이터셋 로드 중...")
    X_train = np.load(X_train_path, mmap_mode='r')
    y_train = np.load(y_train_path)
    classes = np.load(classes_path, allow_pickle=True)
    
    print(f"   기존 샘플 수: {len(X_train)}")
    print(f"   기존 클래스 수: {len(classes)}")
    print(f"   입력 형태: {X_train.shape}")
    
    # nothing 클래스가 이미 있는지 확인
    if NOTHING_CLASS_NAME in classes:
        nothing_idx = np.where(classes == NOTHING_CLASS_NAME)[0][0]
        print(f"\n⚠️  '{NOTHING_CLASS_NAME}' 클래스가 이미 존재합니다 (인덱스: {nothing_idx})")
        response = input("   기존 nothing 클래스를 덮어쓰시겠습니까? (y/n): ")
        if response.lower() != 'y':
            print("   취소되었습니다.")
            return False
    else:
        nothing_idx = len(classes)
        print(f"\n✅ '{NOTHING_CLASS_NAME}' 클래스를 새로 추가합니다 (인덱스: {nothing_idx})")
    
    # nothing 클래스 JSON 파일들에서 키포인트 추출
    print(f"\n📝 nothing 클래스 키포인트 추출 중...")
    
    # 기존 데이터셋의 차원 정보 확인
    seq_len = X_train.shape[1]
    feature_dim = X_train.shape[2]
    
    print(f"   시퀀스 길이: {seq_len}")
    print(f"   특징 차원: {feature_dim}")
    
    # nothing 샘플 저장용 리스트
    nothing_samples = []
    
    for json_file in nothing_json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            frames_data = data.get('data', [])
            if not frames_data:
                print(f"   ⚠️  빈 데이터: {json_file}")
                continue
            
            # 프레임을 벡터로 변환
            def frame_to_vector(frame: dict) -> list:
                vec = []
                def add_arr(key, count):
                    arr = frame.get(key)
                    if arr:
                        for i in range(count):
                            if i < len(arr):
                                lm = arr[i]
                                vec.extend([lm.get("x", 0.0), lm.get("y", 0.0), lm.get("z", 0.0)])
                            else:
                                vec.extend([0.0, 0.0, 0.0])
                    else:
                        vec.extend([0.0] * (count * 3))
                
                # 기존 데이터셋과 동일한 순서: face, pose, left_hand, right_hand
                add_arr("face", 468)
                add_arr("pose", 23)  # 또는 33, 기존 데이터셋에 맞춰야 함
                add_arr("left_hand", 21)
                add_arr("right_hand", 21)
                return vec
            
            # 시퀀스 생성
            seq = [frame_to_vector(fr) for fr in frames_data[:seq_len]]
            
            # 패딩
            while len(seq) < seq_len:
                seq.append([0.0] * feature_dim)
            
            # 차원 확인
            if len(seq[0]) != feature_dim:
                print(f"   ⚠️  차원 불일치: {json_file} (예상: {feature_dim}, 실제: {len(seq[0])})")
                continue
            
            nothing_samples.append(seq)
            print(f"   ✅ 처리됨: {os.path.basename(json_file)} ({len(frames_data)} 프레임)")
            
        except Exception as e:
            print(f"   ❌ 오류 ({json_file}): {e}")
            continue
    
    if not nothing_samples:
        print("❌ nothing 클래스 샘플을 추출할 수 없습니다.")
        return False
    
    print(f"\n✅ nothing 클래스 샘플 {len(nothing_samples)}개 추출 완료")
    
    # 기존 데이터셋에 추가
    print(f"\n📦 데이터셋에 추가 중...")
    
    # 메모리 맵 모드에서 일반 배열로 변환
    X_train_new = np.array(X_train, dtype=np.float16)
    y_train_new = np.array(y_train, dtype=np.int64)
    
    # nothing 샘플 추가
    nothing_array = np.array(nothing_samples, dtype=np.float16)
    X_train_new = np.vstack([X_train_new, nothing_array])
    
    # nothing 라벨 추가
    nothing_labels = np.full(len(nothing_samples), nothing_idx, dtype=np.int64)
    y_train_new = np.concatenate([y_train_new, nothing_labels])
    
    # 클래스 목록 업데이트
    if NOTHING_CLASS_NAME not in classes:
        classes_new = np.append(classes, NOTHING_CLASS_NAME)
    else:
        classes_new = classes.copy()
    
    # 백업 생성
    backup_dir = os.path.join(dataset_dir, 'backup_before_nothing')
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)
        print(f"\n💾 백업 생성 중: {backup_dir}")
        shutil.copy(X_train_path, os.path.join(backup_dir, 'X_train.npy'))
        shutil.copy(y_train_path, os.path.join(backup_dir, 'y_train.npy'))
        shutil.copy(classes_path, os.path.join(backup_dir, 'classes.npy'))
        print("   백업 완료")
    
    # 새 데이터셋 저장
    print(f"\n💾 새 데이터셋 저장 중...")
    np.save(X_train_path, X_train_new)
    np.save(y_train_path, y_train_new)
    np.save(classes_path, classes_new)
    
    print(f"\n✅ 완료!")
    print(f"   총 샘플 수: {len(X_train_new)} (기존: {len(X_train)}, 추가: {len(nothing_samples)})")
    print(f"   총 클래스 수: {len(classes_new)} (기존: {len(classes)}, 추가: 1)")
    print(f"   nothing 클래스 인덱스: {nothing_idx}")
    
    return True


# =========================================================
# 메인 실행
# =========================================================
def main():
    print("="*60)
    print("nothing 클래스 추가 스크립트")
    print("="*60)
    print("\n이 스크립트는 기존 데이터셋에 'nothing' 클래스를 추가합니다.")
    print("'nothing' 클래스는 수어가 아닌 일반 동작을 의미합니다.")
    print("예: 차렷 자세, 뒷짐진 자세, 머리 긁는 자세 등\n")
    
    # nothing JSON 파일 수집
    nothing_files = collect_nothing_json_files(NOTHING_JSON_DIR)
    
    if not nothing_files:
        print("\n💡 사용 방법:")
        print(f"   1. '{NOTHING_JSON_DIR}' 디렉토리를 생성하세요")
        print(f"   2. 의미 없는 동작의 키포인트 JSON 파일들을 그 디렉토리에 넣으세요")
        print(f"   3. 이 스크립트를 다시 실행하세요")
        return
    
    # 데이터셋에 추가
    success = add_nothing_class_to_dataset(nothing_files, DATASET_OUTPUT_DIR)
    
    if success:
        print("\n" + "="*60)
        print("다음 단계:")
        print("="*60)
        print("1. train_augmented.py를 실행하여 모델을 재학습하세요")
        print("2. 재학습된 모델을 사용하여 실시간 인식을 테스트하세요")
        print("3. realtime_sign_recognition.py에서 nothing 클래스를 필터링하도록 설정하세요")
    else:
        print("\n❌ nothing 클래스 추가에 실패했습니다.")


if __name__ == "__main__":
    main()

