import cv2
import numpy as np
import os
import re
import mediapipe as mp

# --- 설정 ---
PERSON_FOLDER = "화장실"   # Raw_Videos 폴더 안에 있는 실제 폴더 이름
ACTION_NAME = "화장실"    # 저장될 클래스(단어) 이름 (MP_Data_New 폴더 안에 생성됨)

# 경로 설정
RAW_VIDEO_PATH = os.path.join("Raw_Videos", PERSON_FOLDER)   # 읽어올 경로: Raw_Videos/나
OUTPUT_DATA_PATH = os.path.join("MP_Data_New_v2_60frame")   # 저장할 상위 경로

sequence_length = 60    # LSTM 시퀀스 길이
USE_ACTION_SEGMENT = True
ACTION_START_SEC = 0.5  # 0.5초부터 추출

# MediaPipe 설정
mp_holistic = mp.solutions.holistic

# --- (1) 전처리 및 헬퍼 함수들은 기존과 동일하게 유지 ---
def extract_keypoints(results):
    pose = results.pose_landmarks
    if pose:
        left_shoulder = pose.landmark[11]
        right_shoulder = pose.landmark[12]
        center_x = (left_shoulder.x + right_shoulder.x) / 2
        center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_width = np.linalg.norm(
            np.array([left_shoulder.x, left_shoulder.y]) -
            np.array([right_shoulder.x, right_shoulder.y])
        )
        if shoulder_width == 0: shoulder_width = 1

        pose_row = []
        for res in pose.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            pose_row.extend([norm_x, norm_y, res.z, res.visibility])
        pose_data = np.array(pose_row).flatten()
    else:
        pose_data = np.zeros(33 * 4)

    def normalize_hand(landmarks):
        if not landmarks: return np.zeros(21 * 3)
        row = []
        for res in landmarks.landmark:
            norm_x = (res.x - center_x) / shoulder_width if pose else 0
            norm_y = (res.y - center_y) / shoulder_width if pose else 0
            row.extend([norm_x, norm_y, res.z])
        return np.array(row).flatten()

    lh = normalize_hand(results.left_hand_landmarks)
    rh = normalize_hand(results.right_hand_landmarks)
    return np.concatenate([pose_data, lh, rh])

def safe_mkdir(path: str):
    os.makedirs(path, exist_ok=True)

def get_total_frames_and_fps(cap: cv2.VideoCapture):
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6: fps = 30.0
    return total_frames, fps

def build_sample_indices(total_frames: int, fps: float):
    if total_frames <= 0: return [0] * sequence_length

    if USE_ACTION_SEGMENT:
        start_idx = int(round(ACTION_START_SEC * fps))
        end_idx = total_frames - 1
        start_idx = max(0, min(start_idx, total_frames - 1))
        end_idx = max(0, min(end_idx, total_frames - 1))
        if end_idx < start_idx: start_idx, end_idx = end_idx, start_idx
        if (end_idx - start_idx) < 2:
            print(f"   ⚠️ 경고: 동작 구간이 너무 짧습니다. 전체 구간을 사용합니다.")
            start_idx, end_idx = 0, total_frames - 1
    else:
        start_idx, end_idx = 0, total_frames - 1

    if (end_idx - start_idx + 1) < sequence_length:
        indices = list(range(start_idx, end_idx + 1))
        while len(indices) < sequence_length:
            indices.append(end_idx)
        indices = indices[:sequence_length]
    else:
        indices = np.linspace(start_idx, end_idx, num=sequence_length)
        indices = np.round(indices).astype(int)
    
    return np.clip(indices, 0, total_frames - 1).tolist()

def read_frame_at(cap: cv2.VideoCapture, frame_index: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    return ret, frame

def sort_key_for_action(filename: str):
    # 파일명 정렬 로직 (나_0.mp4 등)
    base = os.path.splitext(filename)[0]
    # 숫자만 추출하거나 파일명 그대로 정렬
    m = re.search(r"(\d+)$", base)
    if m:
        return int(m.group(1))
    return base

# --- (2) 메인 실행 로직 수정 ---
# Holistic 모델 로드
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    
    # 1. 대상 폴더가 실제로 있는지 확인
    if not os.path.exists(RAW_VIDEO_PATH):
        print(f"❌ 오류: 비디오 폴더를 찾을 수 없습니다 -> {RAW_VIDEO_PATH}")
        exit()

    # 2. 해당 폴더 안의 .mp4 파일만 가져오기 (폴더 반복문 제거함)
    videos = [v for v in os.listdir(RAW_VIDEO_PATH) if v.lower().endswith('.mp4')]
    
    # 3. 파일명 정렬 (0, 1, 2... 순서)
    videos = sorted(videos, key=sort_key_for_action)

    print(f"📂 '{ACTION_NAME}' (폴더: {PERSON_FOLDER}) 변환 시작... (총 {len(videos)}개 영상)")
    print(f"   📍 저장 경로: {os.path.join(OUTPUT_DATA_PATH, ACTION_NAME)}")

    for video_idx, video_name in enumerate(videos):
        video_path = os.path.join(RAW_VIDEO_PATH, video_name)
        cap = cv2.VideoCapture(video_path)

        total_frames, fps = get_total_frames_and_fps(cap)
        video_duration = total_frames / fps if fps > 0 else 0
        sample_indices = build_sample_indices(total_frames, fps)

        # 저장 폴더 생성: MP_Data_New/나/0, MP_Data_New/나/1 ...
        save_folder = os.path.join(OUTPUT_DATA_PATH, ACTION_NAME, str(video_idx))
        safe_mkdir(save_folder)

        last_good_keypoints = None

        for saved_cnt, frame_index in enumerate(sample_indices):
            ret, frame = read_frame_at(cap, frame_index)

            if not ret or frame is None:
                if last_good_keypoints is None:
                    keypoints = np.zeros(33*4 + 21*3 + 21*3, dtype=np.float32)
                else:
                    keypoints = last_good_keypoints
            else:
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image)
                keypoints = extract_keypoints(results).astype(np.float32)
                last_good_keypoints = keypoints

            npy_path = os.path.join(save_folder, str(saved_cnt))
            np.save(npy_path, keypoints)

        cap.release()

        # 진행 상황 출력
        current_count = video_idx + 1
        if current_count % 5 == 0 or current_count == len(videos):
            print(f"   ✅ {current_count}/{len(videos)} 완료 ({video_name}, {video_duration:.1f}초)")

print("\n✅ 모든 변환이 완료되었습니다!")