"""
data_augmentation_plus.py
- 원본 데이터를 더 많이 증강하기 위한 별도 스크립트 (기존 파일 보존)
- 설정만 바꿔 다른 폴더/파일명으로 저장 가능
"""

import os
import numpy as np
from tqdm import tqdm
import gc

# ----------------------------
# 설정 (필요에 맞게 수정)
# ----------------------------
INPUT_PATH = "./aidata/dataset_output"          # 원본 npy 경로
OUTPUT_PATH = "./aidata/dataset_augmented_v2"   # 증강 결과 저장 경로(새 폴더)
AUGMENT_FACTOR = 8                              # 원본 1 + 증강 8 = 9배
CHUNK_SIZE = 500                                # 메모리 최적화용
TARGET_SEQ_LEN = 150                            # 프레임 샘플링 목표 길이 (100~150)
REDUCE_FACE = True                              # 얼굴 좌표 축소 여부 (468→70)

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ----------------------------
# 얼굴 랜드마크 축소: 최소한의 중요한 포인트만 선택 (노이즈 감소)
# ----------------------------
# 사용자 제공 인덱스 (최소한의 중요한 특징만)
LEFT_EYE_MIN = [33, 159, 145, 133]
RIGHT_EYE_MIN = [263, 386, 374, 362]
RIGHT_EYEBROW_MIN = [70, 63, 105]
LEFT_EYEBROW_MIN = [336, 296, 334]
NOSE_CENTER_MIN = [1, 0]
# 입 정보 추가: 기본 4개 + 입술 안쪽 라인 및 두께 관련 포인트 추가 (총 10개)
MOUTH_MIN = [61, 291, 13, 14, 78, 95, 88, 178, 87, 317]  # 입술 외곽 + 안쪽 라인

FACE_MIN_IDX = sorted(list(set(
    LEFT_EYE_MIN + RIGHT_EYE_MIN +
    RIGHT_EYEBROW_MIN + LEFT_EYEBROW_MIN +
    NOSE_CENTER_MIN + MOUTH_MIN
)))
# 약 25개 얼굴 포인트 (입 정보 강화)

POSE_UPPER_IDX = list(range(11, 17))  # 상반신 Pose (6개: 어깨, 팔꿈치, 손목)
# 원본 데이터는 23개만 저장되어 있으므로 23, 24는 사용 불가
HAND_ALL_IDX = list(range(21))  # 각 손 21개

# 차원 계산:
FACE_DIM = len(FACE_MIN_IDX) * 3  # 약 25 * 3 = 75
POSE_DIM = len(POSE_UPPER_IDX) * 4  # 6 * 4 = 24 (visibility 포함)
HAND_DIM = len(HAND_ALL_IDX) * 3  # 21 * 3 = 63
TOTAL_FEATURE_DIM = FACE_DIM + POSE_DIM + HAND_DIM * 2  # 75 + 24 + 126 = 225 차원

print(f"📊 피처 차원 정보:")
print(f"   - Face: {len(FACE_MIN_IDX)}개 포인트 × 3 = {FACE_DIM}차원")
print(f"   - Pose: {len(POSE_UPPER_IDX)}개 포인트 × 4 = {POSE_DIM}차원 (visibility 포함)")
print(f"   - Hand: {len(HAND_ALL_IDX)}개 포인트 × 3 × 2 = {HAND_DIM * 2}차원")
print(f"   - 총: {TOTAL_FEATURE_DIM}차원")

# ----------------------------
# 전처리 함수들 (얼굴 축소 + 프레임 샘플링)
# ----------------------------
def extract_features_fixed_length(face_landmarks, pose_landmarks, left_hand_landmarks, right_hand_landmarks):
    """
    MediaPipe 결과에서 고정 길이 피처 벡터 추출 (항상 233차원 보장)
    - Face나 Pose가 감지되지 않아도 0으로 채워서 고정 길이 유지
    """
    feats = []
    
    # (A) Face 최소 피처 (항상 FACE_DIM 차원)
    if face_landmarks and len(face_landmarks.landmark) >= max(FACE_MIN_IDX) + 1:
        for i in FACE_MIN_IDX:
            p = face_landmarks.landmark[i]
            feats.extend([p.x, p.y, p.z])
    else:
        # Face가 없으면 0으로 채움
        feats.extend([0.0, 0.0, 0.0] * len(FACE_MIN_IDX))
    
    # (B) Pose 상반신 피처 (항상 POSE_DIM 차원)
    if pose_landmarks and len(pose_landmarks.landmark) >= max(POSE_UPPER_IDX) + 1:
        for i in POSE_UPPER_IDX:
            p = pose_landmarks.landmark[i]
            feats.extend([p.x, p.y, p.z, p.visibility])  # visibility 포함
    else:
        # Pose가 없으면 0으로 채움
        feats.extend([0.0, 0.0, 0.0, 0.0] * len(POSE_UPPER_IDX))
    
    # (C) Hands 피처 (항상 HAND_DIM * 2 차원)
    def add_hand_features(hand_landmarks):
        if hand_landmarks and len(hand_landmarks.landmark) >= 21:
            for i in HAND_ALL_IDX:
                p = hand_landmarks.landmark[i]
                feats.extend([p.x, p.y, p.z])
        else:
            # 손이 감지 안 되면 0으로 채움
            feats.extend([0.0, 0.0, 0.0] * len(HAND_ALL_IDX))
    
    add_hand_features(left_hand_landmarks)
    add_hand_features(right_hand_landmarks)
    
    # 고정 길이 확인
    assert len(feats) == TOTAL_FEATURE_DIM, f"피처 길이 오류: {len(feats)} != {TOTAL_FEATURE_DIM}"
    
    return np.array(feats, dtype=np.float32)

def reduce_face_landmarks(data):
    """
    최소한의 중요한 좌표만 선택 (노이즈 감소)
    data shape: (T, 1599) = (T, Face(468*3) + Pose(23*3) + Left(21*3) + Right(21*3))
    return: (T, 233) = (T, Face(25*3) + Pose(8*4) + Left(21*3) + Right(21*3))
    """
    T = data.shape[0]
    # 원본 구조 분해
    face_start = 0
    face_end = 468 * 3
    pose_start = face_end
    pose_end = pose_start + 23 * 3
    left_start = pose_end
    left_end = left_start + 21 * 3
    right_start = left_end
    right_end = right_start + 21 * 3
    
    # Face: 468개 → FACE_MIN_IDX만 선택
    face_full = data[:, face_start:face_end].reshape(T, 468, 3)  # (T, 468, 3)
    face_reduced = face_full[:, FACE_MIN_IDX, :].reshape(T, FACE_DIM)  # (T, 75)
    
    # Pose: 23개 → POSE_UPPER_IDX만 선택 + visibility 추가
    pose_full = data[:, pose_start:pose_end].reshape(T, 23, 3)  # (T, 23, 3)
    pose_selected = pose_full[:, POSE_UPPER_IDX, :]  # (T, 6, 3)
    pose_flat = pose_selected.reshape(T, len(POSE_UPPER_IDX) * 3)  # (T, 18)
    # visibility 추가 (원본 데이터에 없으므로 1.0으로 가정)
    visibility = np.ones((T, len(POSE_UPPER_IDX)), dtype=np.float32)
    pose_with_vis = np.concatenate([pose_flat, visibility], axis=1)  # (T, 24)
    
    # Hand: 전체 21개 유지
    left_hand = data[:, left_start:left_end]  # (T, 63)
    right_hand = data[:, right_start:right_end]  # (T, 63)
    
        # 재조합: Face(75) + Pose(24) + Left(63) + Right(63) = 225
    reduced = np.concatenate([face_reduced, pose_with_vis, left_hand, right_hand], axis=1)
    return reduced.astype(np.float32)

def sample_frames(data, target_len=TARGET_SEQ_LEN):
    """
    프레임 샘플링: 긴 시퀀스는 균등 샘플링, 짧은 시퀀스는 패딩
    data shape: (T, D)
    return: (target_len, D)
    """
    T, D = data.shape
    if T > target_len:
        # 균등 간격 샘플링
        indices = np.linspace(0, T - 1, target_len, dtype=int)
        return data[indices]
    elif T < target_len:
        # 패딩
        pad = np.zeros((target_len - T, D), dtype=np.float32)
        return np.vstack([data, pad])
    return data

# ----------------------------
# 증강 함수들
# ----------------------------
def add_noise(data, noise_level=0.02):
    return data + np.random.normal(0, noise_level, data.shape)

def scale_data(data, scale_range=(0.8, 1.2)):
    scale = np.random.uniform(*scale_range)
    return data * scale

def rotate_data(data, angle_range=(-10, 10)):
    theta = np.deg2rad(np.random.uniform(*angle_range))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T, D = data.shape
    if D % 3 != 0:
        return data
    reshaped = data.reshape(T, -1, 3)
    rotated = np.dot(reshaped, rot)
    return rotated.reshape(T, D)

def time_stretch(data, min_ratio=0.9, max_ratio=1.1, target_len=None):
    """프레임 보간으로 속도 변환."""
    T, D = data.shape
    ratio = np.random.uniform(min_ratio, max_ratio)
    new_T = max(1, int(T * ratio))
    # 선형 보간
    orig_idx = np.linspace(0, T - 1, num=T)
    new_idx = np.linspace(0, T - 1, num=new_T)
    stretched = np.empty((new_T, D), dtype=np.float32)
    for d in range(D):
        stretched[:, d] = np.interp(new_idx, orig_idx, data[:, d])
    if target_len:
        if new_T > target_len:
            stretched = stretched[:target_len]
        elif new_T < target_len:
            pad = np.zeros((target_len - new_T, D), dtype=np.float32)
            stretched = np.vstack([stretched, pad])
    return stretched

def random_frame_dropout(data, drop_prob=0.1, target_len=None):
    """일부 프레임을 0으로 만들어서 누락/드롭 효과."""
    mask = np.random.rand(len(data)) > drop_prob
    dropped = data.copy()
    dropped[~mask] = 0.0
    if target_len:
        if len(dropped) > target_len:
            dropped = dropped[:target_len]
        elif len(dropped) < target_len:
            pad = np.zeros((target_len - len(dropped), dropped.shape[1]), dtype=np.float32)
            dropped = np.vstack([dropped, pad])
    return dropped

def mirror_coordinates(data):
    """
    좌우 반전 (미러링): x 좌표를 반전하고, 왼손/오른손을 교환
    data shape: (T, 405) = Face(70*3) + Pose(23*3) + Left(21*3) + Right(21*3)
    """
    T, D = data.shape
    if D % 3 != 0:
        return data
    
    data_reshaped = data.reshape(T, -1, 3)  # (T, N_points, 3)
    
    # x 좌표 반전
    data_reshaped[:, :, 0] = -data_reshaped[:, :, 0]
    
    # 왼손/오른손 교환
    # Face(70) + Pose(23) = 93개
    # Left(21) + Right(21) = 42개
    face_pose_dim = 70 + 23
    left_start = face_pose_dim
    left_end = left_start + 21
    right_start = left_end
    right_end = right_start + 21
    
    # 왼손과 오른손 교환
    left_hand = data_reshaped[:, left_start:left_end, :].copy()
    right_hand = data_reshaped[:, right_start:right_end, :].copy()
    data_reshaped[:, left_start:left_end, :] = right_hand
    data_reshaped[:, right_start:right_end, :] = left_hand
    
    return data_reshaped.reshape(T, D)

# ----------------------------
# 메인
# ----------------------------
def main():
    print("📂 원본 데이터 로드 중...")
    try:
        X_origin = np.load(os.path.join(INPUT_PATH, "X_train.npy"), mmap_mode="r")
        y_origin = np.load(os.path.join(INPUT_PATH, "y_train.npy"))
        classes = np.load(os.path.join(INPUT_PATH, "classes.npy"), allow_pickle=True)
    except FileNotFoundError:
        print("❌ 원본 데이터가 없습니다.")
        return

    num_samples, seq_len, feature_dim = X_origin.shape
    
    # 전처리 후 차원 계산
    if REDUCE_FACE:
        new_feature_dim = TOTAL_FEATURE_DIM  # Face(25*3=75) + Pose(6*4=24) + Left(21*3=63) + Right(21*3=63) = 225
        print(f"   - 좌표 축소: 1599 → {new_feature_dim} 차원 (Face 최소화+입강화 + Pose 상반신 + Hand 전체)")
    else:
        new_feature_dim = feature_dim
    
    new_seq_len = TARGET_SEQ_LEN
    print(f"   - 프레임 샘플링: {seq_len} → {new_seq_len} 프레임")
    
    total_samples = num_samples * (1 + AUGMENT_FACTOR)
    print(f"   - 원본 크기: {X_origin.shape} ({X_origin.nbytes/1e9:.2f} GB)")
    print(f"   - 예상 결과 크기: ({total_samples}, {new_seq_len}, {new_feature_dim})")

    output_x_path = os.path.join(OUTPUT_PATH, "X_train.npy")
    X_final = np.lib.format.open_memmap(
        output_x_path, mode="w+", dtype=np.float16, shape=(total_samples, new_seq_len, new_feature_dim)
    )

    cursor = 0
    # 1) 원본 복사 (전처리 적용)
    print("   [1/2] 원본 복사 및 전처리...")
    for i in tqdm(range(0, num_samples, CHUNK_SIZE)):
        end = min(i + CHUNK_SIZE, num_samples)
        chunk = np.array(X_origin[i:end], dtype=np.float32)  # (N, T, D)
        
        processed_chunk = []
        for sample in chunk:
            # 얼굴 축소
            if REDUCE_FACE:
                sample = reduce_face_landmarks(sample)
            # 프레임 샘플링
            sample = sample_frames(sample, target_len=new_seq_len)
            processed_chunk.append(sample.astype(np.float16))
        
        if processed_chunk:
            proc_arr = np.stack(processed_chunk, axis=0)
            X_final[cursor : cursor + len(proc_arr)] = proc_arr
            cursor += len(proc_arr)
        del chunk, processed_chunk
        gc.collect()

    # 2) 증강 생성 (전처리 적용)
    print(f"   [2/2] 증강 생성 x{AUGMENT_FACTOR} ...")
    for factor in range(AUGMENT_FACTOR):
        print(f"    ↳ Pass {factor+1}")
        for i in tqdm(range(0, num_samples, CHUNK_SIZE)):
            end = min(i + CHUNK_SIZE, num_samples)
            chunk = np.array(X_origin[i:end], dtype=np.float32)
            augmented = []
            for sample in chunk:
                # 얼굴 축소 (증강 전에 적용)
                if REDUCE_FACE:
                    sample = reduce_face_landmarks(sample)
                
                # 프레임 샘플링 (증강 전에 적용)
                sample = sample_frames(sample, target_len=new_seq_len)
                
                # 시간/공간/노이즈 조합 (이미 샘플링된 데이터에 적용)
                # 다양한 증강 기법을 랜덤하게 조합
                if np.random.rand() < 0.5:
                    sample = time_stretch(sample, 0.9, 1.1, target_len=new_seq_len)
                sample = scale_data(sample, (0.85, 1.15))
                if np.random.rand() < 0.5:
                    sample = rotate_data(sample, (-10, 10))
                if np.random.rand() < 0.3:  # 좌우 반전 (30% 확률)
                    sample = mirror_coordinates(sample)
                sample = add_noise(sample, noise_level=0.02)
                if np.random.rand() < 0.3:
                    sample = random_frame_dropout(sample, drop_prob=0.1, target_len=new_seq_len)
                
                # 최종 프레임 길이 확인 (증강 후 길이가 달라질 수 있음)
                sample = sample_frames(sample, target_len=new_seq_len)
                augmented.append(sample.astype(np.float16))
            if augmented:
                aug_arr = np.stack(augmented, axis=0)
                X_final[cursor : cursor + len(aug_arr)] = aug_arr
                cursor += len(aug_arr)
            del chunk, augmented
            gc.collect()

    X_final.flush()
    # 라벨/클래스 저장
    y_final = np.concatenate([y_origin] * (1 + AUGMENT_FACTOR), axis=0)
    np.save(os.path.join(OUTPUT_PATH, "y_train.npy"), y_final)
    np.save(os.path.join(OUTPUT_PATH, "classes.npy"), classes)
    # 호환용 빈 파일
    np.save(os.path.join(OUTPUT_PATH, "X_test.npy"), np.array([]))
    np.save(os.path.join(OUTPUT_PATH, "y_test.npy"), np.array([]))

    print(f"\n✅ 증강 완료: {OUTPUT_PATH}")
    print(f"   - 총 샘플 수: {total_samples}")


if __name__ == "__main__":
    main()

