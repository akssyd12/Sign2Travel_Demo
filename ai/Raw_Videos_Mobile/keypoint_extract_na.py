import os
import re
import cv2
import numpy as np
import mediapipe as mp

# =========================
# 설정
# =========================
PERSON_FOLDER = "화장실"   # Raw_Videos/나 폴더
ACTION_NAME = "화장실"    # 단어(클래스) 이름도 나로 저장

RAW_VIDEO_PATH = os.path.join("Raw_Videos", PERSON_FOLDER)   # Raw_Videos/나
OUTPUT_DATA_PATH = os.path.join("MP_Data_New", ACTION_NAME)  # MP_Data_New/나

sequence_length = 30

# 촬영 구조 반영(추천): 0~0.5 차렷, 0.5~2.5 동작, 2.5~3 차렷
USE_ACTION_SEGMENT = True
ACTION_START_SEC = 0.5
ACTION_END_SEC = 2.5

mp_holistic = mp.solutions.holistic

# =========================
# 키포인트 추출(258)
# =========================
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
        if shoulder_width == 0:
            shoulder_width = 1

        pose_row = []
        for res in pose.landmark:
            norm_x = (res.x - center_x) / shoulder_width
            norm_y = (res.y - center_y) / shoulder_width
            pose_row.extend([norm_x, norm_y, res.z, res.visibility])
        pose_data = np.array(pose_row, dtype=np.float32).flatten()
    else:
        pose_data = np.zeros(33 * 4, dtype=np.float32)

    def normalize_hand(landmarks):
        if not landmarks:
            return np.zeros(21 * 3, dtype=np.float32)
        row = []
        for res in landmarks.landmark:
            norm_x = (res.x - center_x) / shoulder_width if pose else 0
            norm_y = (res.y - center_y) / shoulder_width if pose else 0
            row.extend([norm_x, norm_y, res.z])
        return np.array(row, dtype=np.float32).flatten()

    lh = normalize_hand(results.left_hand_landmarks)
    rh = normalize_hand(results.right_hand_landmarks)

    # (33*4) + (21*3) + (21*3) = 258
    return np.concatenate([pose_data, lh, rh]).astype(np.float32)

# =========================
# 유틸
# =========================
def get_total_frames_and_fps(cap: cv2.VideoCapture):
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6:
        fps = 30.0
    return total_frames, fps

def build_sample_indices(total_frames: int, fps: float):
    if total_frames <= 0:
        return [0] * sequence_length

    if USE_ACTION_SEGMENT:
        start_idx = int(round(ACTION_START_SEC * fps))
        end_idx = int(round(ACTION_END_SEC * fps))
        start_idx = max(0, min(start_idx, total_frames - 1))
        end_idx = max(0, min(end_idx, total_frames - 1))
        if end_idx < start_idx:
            start_idx, end_idx = end_idx, start_idx
        # 동작 구간이 너무 짧으면 전체 구간 fallback
        if (end_idx - start_idx) < 2:
            start_idx, end_idx = 0, total_frames - 1
    else:
        start_idx, end_idx = 0, total_frames - 1

    idx = np.linspace(start_idx, end_idx, num=sequence_length)
    idx = np.clip(np.round(idx).astype(int), 0, total_frames - 1)
    return idx.tolist()

def read_frame_at(cap: cv2.VideoCapture, frame_index: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    return cap.read()

# ✅ 파일 정렬: 나_숫자.mp4 먼저 숫자순, 그 다음 KakaoTalk 등은 파일명순
def sort_key(filename: str):
    base = os.path.splitext(filename)[0]
    m = re.match(r"^나_(\d+)$", base)
    if m:
        return (0, int(m.group(1)))   # 나_0, 나_1, ...
    return (1, base.lower())          # 그 외(KakaoTalk_...)는 뒤로

# =========================
# 실행
# =========================
print("RAW_VIDEO_PATH =", os.path.abspath(RAW_VIDEO_PATH))
if not os.path.exists(RAW_VIDEO_PATH):
    raise FileNotFoundError(f"❌ 폴더가 없습니다: {RAW_VIDEO_PATH}")

mp4_files = [f for f in os.listdir(RAW_VIDEO_PATH) if f.lower().endswith(".mp4")]
mp4_files = sorted(mp4_files, key=sort_key)

print(f"Found mp4: {len(mp4_files)} files")
if len(mp4_files) == 0:
    raise RuntimeError("❌ mp4 파일이 없습니다.")

os.makedirs(OUTPUT_DATA_PATH, exist_ok=True)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    converted = 0

    for video_idx, video_name in enumerate(mp4_files):
        video_path = os.path.join(RAW_VIDEO_PATH, video_name)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ VideoCapture 실패: {video_name}")
            continue

        total_frames, fps = get_total_frames_and_fps(cap)
        if total_frames <= 0:
            print(f"⚠️ 프레임 수 0(코덱/파일 문제 가능): {video_name}")
            cap.release()
            continue

        sample_indices = build_sample_indices(total_frames, fps)

        # 저장: MP_Data_New/나/<video_idx>/0.npy~29.npy
        save_folder = os.path.join(OUTPUT_DATA_PATH, str(video_idx))
        os.makedirs(save_folder, exist_ok=True)

        last_good = None

        for saved_cnt, frame_index in enumerate(sample_indices):
            ret, frame = read_frame_at(cap, frame_index)

            if not ret or frame is None:
                keypoints = last_good if last_good is not None else np.zeros(258, dtype=np.float32)
            else:
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image)
                keypoints = extract_keypoints(results)
                last_good = keypoints

            np.save(os.path.join(save_folder, f"{saved_cnt}.npy"), keypoints)

        cap.release()
        converted += 1

        if converted % 10 == 0:
            print(f"✅ 진행: {converted}/{len(mp4_files)}  (최근 처리: {video_name})")

print(f"✅ 완료! 변환된 영상 수: {converted}/{len(mp4_files)}")
print(f"📁 출력 폴더: {os.path.abspath(OUTPUT_DATA_PATH)}")
