import os
import numpy as np
from tqdm import tqdm
import gc

# ==========================================
# 설정
# ==========================================
INPUT_PATH = "./aidata/dataset_output"
OUTPUT_PATH = "./aidata/dataset_augmented"
AUGMENT_FACTOR = 2  # 원본(1) + 증강(2) = 총 3배
CHUNK_SIZE = 1000   # 한 번에 처리할 데이터 개수 (메모리 최적화 핵심)

os.makedirs(OUTPUT_PATH, exist_ok=True)

def add_noise(data, noise_level=0.02):
    noise = np.random.normal(0, noise_level, data.shape)
    return data + noise

def scale_data(data, scale_range=(0.8, 1.2)):
    # 스칼라 값 하나를 랜덤으로 뽑아서 전체에 곱함
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return data * scale

def rotate_data(data, angle_range=(-15, 15)):
    theta = np.deg2rad(np.random.uniform(angle_range[0], angle_range[1]))
    c, s = np.cos(theta), np.sin(theta)
    rotation_matrix = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    
    # (Seq, Land, 3) 형태로 변환 후 회전
    N_frames, D_dims = data.shape
    if D_dims % 3 != 0: return data
    
    reshaped = data.reshape(N_frames, -1, 3)
    rotated = np.dot(reshaped, rotation_matrix)
    return rotated.reshape(N_frames, D_dims)

def main():
    print("📂 원본 데이터 정보 확인 중...")
    try:
        # mmap_mode='r': 데이터를 램에 다 올리지 않고 디스크에서 읽기만 함 (메모리 절약)
        X_origin = np.load(os.path.join(INPUT_PATH, 'X_train.npy'), mmap_mode='r')
        y_origin = np.load(os.path.join(INPUT_PATH, 'y_train.npy'))
        classes = np.load(os.path.join(INPUT_PATH, 'classes.npy'), allow_pickle=True)
    except FileNotFoundError:
        print("❌ 원본 데이터가 없습니다.")
        return

    num_samples, seq_len, feature_dim = X_origin.shape
    total_samples = num_samples * (1 + AUGMENT_FACTOR)
    
    print(f"   - 원본 크기: {X_origin.shape} ({X_origin.nbytes / 1e9:.2f} GB)")
    print(f"   - 예상 결과 크기: ({total_samples}, {seq_len}, {feature_dim})")
    
    # ---------------------------------------------------------
    # [핵심 최적화] 결과 파일을 디스크에 미리 생성 (Memory Mapping)
    # 램을 쓰지 않고 하드디스크 공간을 바로 배열처럼 사용함
    # ---------------------------------------------------------
    output_x_path = os.path.join(OUTPUT_PATH, 'X_train.npy')
    print(f"\n💾 디스크 기반 배열 생성 중 (RAM 사용량 최소화)...")
    
    # 디스크에 빈 파일 생성 (쓰기 모드)
    X_final = np.lib.format.open_memmap(
        output_x_path, 
        mode='w+', 
        dtype=np.float16, 
        shape=(total_samples, seq_len, feature_dim)
    )

    # 1. 원본 데이터 복사 (Chunk 단위로)
    print("   [1/2] 원본 데이터 복사 중...")
    cursor = 0
    for i in tqdm(range(0, num_samples, CHUNK_SIZE)):
        end = min(i + CHUNK_SIZE, num_samples)
        # 필요한 만큼만 램에 로드
        chunk = X_origin[i:end] 
        X_final[cursor:cursor + len(chunk)] = chunk
        cursor += len(chunk)
        
    # 2. 증강 데이터 생성 및 저장
    print(f"   [2/2] 데이터 증강 시작 (x{AUGMENT_FACTOR})...")
    
    for factor in range(AUGMENT_FACTOR):
        print(f"    ↳ Pass {factor+1} 진행 중...")
        for i in tqdm(range(0, num_samples, CHUNK_SIZE)):
            end = min(i + CHUNK_SIZE, num_samples)
            
            # 원본 청크 로드
            chunk = np.array(X_origin[i:end]) # mmap -> numpy array
            
            augmented_chunk = []
            for sample in chunk:
                # 연산을 위해 float32 변환
                sample = sample.astype(np.float32)
                
                # 증강 적용
                sample = scale_data(sample)
                if np.random.rand() > 0.5:
                    sample = rotate_data(sample)
                sample = add_noise(sample)
                
                # 다시 float16으로 압축
                augmented_chunk.append(sample.astype(np.float16))
            
            # 디스크에 쓰기
            chunk_len = len(augmented_chunk)
            X_final[cursor : cursor + chunk_len] = augmented_chunk
            cursor += chunk_len
            
            # 메모리 정리
            del chunk, augmented_chunk
            gc.collect()

    # 변경사항 디스크에 강제 저장
    X_final.flush()
    
    # 라벨(y) 데이터 처리 (라벨은 용량이 작으므로 메모리에서 처리)
    print("\n📦 라벨 데이터 병합 중...")
    y_final = np.concatenate([y_origin] * (1 + AUGMENT_FACTOR), axis=0)
    
    np.save(os.path.join(OUTPUT_PATH, 'y_train.npy'), y_final)
    np.save(os.path.join(OUTPUT_PATH, 'classes.npy'), classes)
    
    # 호환용 빈 파일
    np.save(os.path.join(OUTPUT_PATH, 'X_test.npy'), np.array([]))
    np.save(os.path.join(OUTPUT_PATH, 'y_test.npy'), np.array([]))

    print(f"\n✅ 증강 완료! 최종 데이터가 '{OUTPUT_PATH}'에 저장되었습니다.")
    print(f"   - 총 샘플 수: {total_samples}")

if __name__ == "__main__":
    main()