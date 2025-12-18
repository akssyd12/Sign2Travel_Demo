import os
import json
import numpy as np
import glob
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 설정 변수
# ==========================================
DATA_PATH = "./aidata/keypoints" 
OUTPUT_PATH = "./aidata/dataset_output"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# MediaPipe 표준 랜드마크 개수 (Fallback용)
# 감지에 실패했을 때를 대비한 기본값입니다.
DEFAULT_DIMS = {
    'face': 468,
    'pose': 33,        # 사용자 데이터에 따라 23개일 수도 있음 (자동 감지됨)
    'left_hand': 21,
    'right_hand': 21
}

def get_component_size(frame_data, key):
    """
    한 프레임 내 특정 컴포넌트(face, pose 등)의 포인트 개수를 반환
    """
    if key in frame_data and isinstance(frame_data[key], list):
        # 비어있지 않은 리스트라면 길이 반환
        if len(frame_data[key]) > 0:
            return len(frame_data[key])
    return 0

def extract_features(frame_data, dims_config):
    """
    설정된 차원(dims_config)에 맞춰 키포인트를 추출하고,
    데이터가 없으면 해당 크기만큼 0으로 채움 (Zero-padding)
    """
    frame_vector = []
    
    # 순서: Face -> Pose -> Left -> Right
    components = ['face', 'pose', 'left_hand', 'right_hand']
    
    if not isinstance(frame_data, dict):
        # 프레임 데이터 자체가 깨진 경우 전체 0 채우기
        total_dim = sum(dims_config[k] * 3 for k in components)
        return [0] * total_dim

    for comp in components:
        target_count = dims_config[comp] # 목표 포인트 개수 (예: 33)
        current_data = frame_data.get(comp)
        
        extracted = []
        if isinstance(current_data, list):
            for point in current_data:
                if isinstance(point, dict):
                    extracted.extend([point.get('x', 0), point.get('y', 0), point.get('z', 0)])
                else:
                    extracted.extend([0, 0, 0])
        
        # 실제 추출된 개수와 목표 개수 비교
        # 1. 데이터가 목표보다 적거나 없을 때 -> 0으로 채움
        expected_len = target_count * 3
        current_len = len(extracted)
        
        if current_len < expected_len:
            extracted.extend([0] * (expected_len - current_len))
        
        # 2. 데이터가 목표보다 많을 때 -> 자름 (혹시 모를 예외 처리)
        elif current_len > expected_len:
            extracted = extracted[:expected_len]
            
        frame_vector.extend(extracted)
        
    return frame_vector

def main():
    json_files = glob.glob(os.path.join(DATA_PATH, "**/*.json"), recursive=True)
    print(f"총 {len(json_files)}개의 파일을 발견했습니다.")
    
    if len(json_files) == 0:
        print("데이터 파일이 없습니다. 경로를 확인해주세요.")
        return

    # ==========================================
    # [Pass 1] 데이터셋 스캔 (통계 및 차원 감지 + URL 기반 그룹화)
    # ==========================================
    print("\n[Pass 1/3] 데이터셋 분석 중 (최대 길이 및 차원 자동 감지 + URL 그룹화)...")
    
    max_frame_len = 0
    valid_files = [] 
    labels = []
    
    # URL 기반 그룹화: 같은 video_url을 가진 단어들을 하나의 그룹으로
    url_to_words = {}  # {video_url: [word1, word2, ...]}
    file_to_url = {}   # {file_path: video_url}
    file_to_word = {}  # {file_path: word}
    
    # 감지된 차원 정보를 저장할 딕셔너리
    detected_dims = {
        'face': 0,
        'pose': 0,
        'left_hand': 0,
        'right_hand': 0
    }
    
    for file_path in tqdm(json_files):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = json.load(f)
            
            word = content.get('word')
            if not word: continue
                
            data_frames = content.get('data', [])
            if not isinstance(data_frames, list) or len(data_frames) == 0: continue
            
            # video_url 추출 (없으면 파일 경로를 URL로 사용)
            video_url = content.get('video_url', file_path)
            
            # 1. 최대 길이 갱신
            current_len = len(data_frames)
            if current_len > max_frame_len:
                max_frame_len = current_len
            
            # 2. 컴포넌트별 차원 감지 (아직 감지 안 된 부분이 있다면 확인)
            # 모든 컴포넌트의 차원을 찾을 때까지 프레임을 훑어봄
            for frame in data_frames:
                for comp in detected_dims.keys():
                    if detected_dims[comp] == 0:
                        size = get_component_size(frame, comp)
                        if size > 0:
                            detected_dims[comp] = size
            
            # 3. URL 기반 그룹화
            if video_url not in url_to_words:
                url_to_words[video_url] = []
            url_to_words[video_url].append(word)
            file_to_url[file_path] = video_url
            file_to_word[file_path] = word
            
            valid_files.append(file_path)
            labels.append(word)
            
        except Exception:
            continue
            
    # 감지되지 않은 차원은 기본값(DEFAULT_DIMS) 사용
    for comp in detected_dims:
        if detected_dims[comp] == 0:
            print(f"⚠️ '{comp}' 데이터를 발견하지 못했습니다. 기본값({DEFAULT_DIMS[comp]})을 사용합니다.")
            detected_dims[comp] = DEFAULT_DIMS[comp]

    # 최종 Feature Dimension 계산
    total_feature_dim = sum(detected_dims[k] * 3 for k in detected_dims)
    
    # ==========================================
    # [Pass 1.5] URL 기반 그룹 ID 생성
    # ==========================================
    print("\n[Pass 1.5/3] URL 기반 그룹 생성 중...")
    
    # 그룹 ID 할당: 같은 URL을 가진 단어들을 하나의 그룹으로
    url_to_group_id = {}
    group_id_to_glosses = {}  # {group_id: [gloss1, gloss2, ...]}
    group_id_counter = 0
    
    for url, words in url_to_words.items():
        # 중복 제거 및 정렬
        unique_words = sorted(list(set(words)))
        if len(unique_words) > 0:
            url_to_group_id[url] = group_id_counter
            group_id_to_glosses[group_id_counter] = unique_words
            group_id_counter += 1
    
    # 파일별 그룹 ID 할당
    file_to_group_id = {}
    for file_path in valid_files:
        url = file_to_url.get(file_path)
        if url and url in url_to_group_id:
            file_to_group_id[file_path] = url_to_group_id[url]
        else:
            # URL이 없거나 매핑되지 않은 경우, 단일 단어를 그룹으로
            word = file_to_word.get(file_path)
            if word:
                file_to_group_id[file_path] = group_id_counter
                group_id_to_glosses[group_id_counter] = [word]
                group_id_counter += 1
    
    print(f"   - 총 그룹 수: {len(group_id_to_glosses)}")
    print(f"   - 단일 글로스 그룹: {sum(1 for g in group_id_to_glosses.values() if len(g) == 1)}")
    print(f"   - 다중 글로스 그룹: {sum(1 for g in group_id_to_glosses.values() if len(g) > 1)}")
    if len(group_id_to_glosses) > 0:
        multi_groups = [g for g in group_id_to_glosses.values() if len(g) > 1]
        if multi_groups:
            print(f"   - 예시 다중 그룹: {multi_groups[:3]}")
    
    print(f"\n🚀 분석 결과:")
    print(f"   - 최대 프레임(MAX_FRAME_LEN): {max_frame_len}")
    print(f"   - 감지된 구조: {detected_dims}")
    print(f"   - 최종 입력 차원(FEATURE_DIM): {total_feature_dim}")
    print(f"   - 유효한 파일 개수: {len(valid_files)}")

    # ==========================================
    # [Pass 2] 메모리 할당 및 데이터 로드
    # ==========================================
    num_samples = len(valid_files)
    
    print(f"\n[Pass 2/3] 메모리 할당 중... (dtype=float16)")
    # 미리 0으로 초기화된 배열 생성 (Padding 효과)
    X = np.zeros((num_samples, max_frame_len, total_feature_dim), dtype=np.float16)
    
    print("데이터 변환 및 적재 중...")
    
    # 그룹 ID 라벨 저장용
    group_labels = []
    
    for idx, file_path in enumerate(tqdm(valid_files)):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = json.load(f)
            
            data_frames = content.get('data', [])
            
            # 각 프레임을 벡터로 변환
            # detected_dims 정보를 넘겨주어 정확한 크기로 추출하도록 함
            temp_frames = []
            for frame in data_frames:
                frame_vec = extract_features(frame, detected_dims)
                temp_frames.append(frame_vec)
            
            # Numpy 변환
            seq_np = np.array(temp_frames, dtype=np.float16)
            
            # X 배열에 할당 (앞부분부터 채우고 나머지는 0 유지)
            seq_len = len(seq_np)
            
            # 안전장치: 혹시 Pass 1 때보다 긴 데이터가 들어오면 자름
            if seq_len > max_frame_len:
                seq_np = seq_np[:max_frame_len]
                seq_len = max_frame_len
                
            X[idx, :seq_len, :] = seq_np
            
            # 그룹 ID 할당
            group_id = file_to_group_id.get(file_path, 0)
            group_labels.append(group_id)
            
        except Exception as e:
            print(f"Error at index {idx} ({file_path}): {e}")
            continue

    print(f"\n최종 데이터 형태(X): {X.shape}, 타입: {X.dtype}")
    
    # ==========================================
    # 라벨 인코딩 및 저장 (그룹 ID 사용)
    # ==========================================
    print("\n[Pass 3/3] 그룹 ID 라벨 저장 중...")
    
    # 그룹 ID를 라벨로 사용
    y = np.array(group_labels, dtype=np.int64)
    
    # 그룹 ID → 글로스 리스트 매핑 저장
    # classes.npy는 그룹 ID의 리스트로 저장 (각 그룹의 대표 글로스)
    # gloss_groups.json은 전체 매핑 저장
    classes = []
    for group_id in sorted(group_id_to_glosses.keys()):
        glosses = group_id_to_glosses[group_id]
        # 대표 글로스는 첫 번째 단어 사용
        classes.append(glosses[0])
    
    classes = np.array(classes, dtype=object)
    
    # 그룹 매핑 JSON 저장
    gloss_groups_dict = {}
    for group_id, glosses in group_id_to_glosses.items():
        gloss_groups_dict[str(group_id)] = glosses
    
    gloss_groups_path = os.path.join(OUTPUT_PATH, 'gloss_groups.json')
    with open(gloss_groups_path, 'w', encoding='utf-8') as f:
        json.dump(gloss_groups_dict, f, ensure_ascii=False, indent=2)
    
    print("전체 데이터를 학습 데이터로 저장합니다.")
    
    X_test = np.array([])
    y_test = np.array([])

    np.save(os.path.join(OUTPUT_PATH, 'X_train.npy'), X)
    np.save(os.path.join(OUTPUT_PATH, 'X_test.npy'), X_test)
    np.save(os.path.join(OUTPUT_PATH, 'y_train.npy'), y)
    np.save(os.path.join(OUTPUT_PATH, 'y_test.npy'), y_test)
    np.save(os.path.join(OUTPUT_PATH, 'classes.npy'), classes)
    
    print(f"\n저장 완료: {OUTPUT_PATH}")
    print(f"   - 그룹 매핑 파일: {gloss_groups_path}")
    print(f"   - 총 그룹 수: {len(group_id_to_glosses)}")
    print(f"   - 단일 글로스 그룹: {sum(1 for g in group_id_to_glosses.values() if len(g) == 1)}")
    print(f"   - 다중 글로스 그룹: {sum(1 for g in group_id_to_glosses.values() if len(g) > 1)}")

if __name__ == "__main__":
    main()