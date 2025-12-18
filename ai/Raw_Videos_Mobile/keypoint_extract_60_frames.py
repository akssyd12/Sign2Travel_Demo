import cv2
import numpy as np
import os
import re
import mediapipe as mp

# --- 설정 ---
RAW_VIDEO_PATH = 'Raw_Videos'       # 녹화한 영상이 있는 폴더
OUTPUT_DATA_PATH = 'MP_Data_New_v2_60frame'    # 최종 npy 저장될 폴더
sequence_length = 60                # LSTM에 넣을 프레임 수 (60프레임 = 2초 @ 30fps)

# ✅ 0.5초부터 각 영상의 끝까지 60프레임 추출 (효과적인 균일 샘플링)
# 영상 구조: 차렷(0~0.5초) -> 수어 동작(0.5초~끝)
USE_ACTION_SEGMENT = True
ACTION_START_SEC = 0.5   # 수어 동작 시작 시점 (차렷 제외)
# ACTION_END_SEC는 각 영상의 실제 길이에 따라 자동 계산됨

# MediaPipe 설정
mp_holistic = mp.solutions.holistic


# 전처리 함수 (기존과 동일)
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
        pose_data = np.array(pose_row).flatten()
    else:
        pose_data = np.zeros(33 * 4)

    def normalize_hand(landmarks):
        if not landmarks:
            return np.zeros(21 * 3)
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
    # 일부 코덱에서 fps가 0으로 나올 수 있어 fallback
    if fps is None or fps <= 1e-6:
        fps = 30.0
    return total_frames, fps


def build_sample_indices(total_frames: int, fps: float):
    """
    ✅ 효과적인 60프레임 추출 방법: 균일 샘플링 (Uniform Sampling)
    
    방법:
    1. 0.5초부터 영상 끝까지의 구간을 60개로 균등 분할
    2. np.linspace를 사용하여 전체 동작을 고르게 커버
    3. 영상이 60프레임보다 짧으면 마지막 프레임 반복
    
    장점:
    - 전체 동작을 고르게 샘플링 (정보 손실 최소화)
    - 시작/중간/끝 모든 구간을 균등하게 커버
    - 30프레임 대비 2배의 정보량 확보
    """
    if total_frames <= 0:
        return [0] * sequence_length

    if USE_ACTION_SEGMENT:
        # 0.5초부터 시작
        start_idx = int(round(ACTION_START_SEC * fps))
        
        # 영상의 끝까지 (마지막 프레임 인덱스)
        end_idx = total_frames - 1

        # cap frame index는 [0, total_frames-1]
        start_idx = max(0, min(start_idx, total_frames - 1))
        end_idx = max(0, min(end_idx, total_frames - 1))

        # start <= end 보장
        if end_idx < start_idx:
            start_idx, end_idx = end_idx, start_idx

        # 동작 구간이 너무 짧으면 전체 구간 fallback (예외 처리)
        if (end_idx - start_idx) < 2:
            print(f"   ⚠️ 경고: 동작 구간이 너무 짧습니다. 전체 구간을 사용합니다.")
            start_idx, end_idx = 0, total_frames - 1
    else:
        start_idx, end_idx = 0, total_frames - 1

    # ✅ 핵심: np.linspace로 정확히 60개 인덱스를 균일하게 샘플링
    # 이 방법이 가장 효과적입니다:
    # - 전체 구간을 60개로 균등 분할
    # - 시작부터 끝까지 고르게 커버
    # - 빠른 동작과 느린 동작 모두 균등하게 샘플링
    
    if (end_idx - start_idx + 1) < sequence_length:
        # 영상이 60프레임보다 짧은 경우: 마지막 프레임 반복
        indices = list(range(start_idx, end_idx + 1))
        # 부족한 만큼 마지막 프레임 반복
        while len(indices) < sequence_length:
            indices.append(end_idx)
        indices = indices[:sequence_length]
    else:
        # 영상이 충분히 긴 경우: 균일 샘플링 (가장 효과적)
        indices = np.linspace(start_idx, end_idx, num=sequence_length)
        indices = np.round(indices).astype(int)

    # 범위 클램프
    indices = np.clip(indices, 0, total_frames - 1)
    return indices.tolist()


def read_frame_at(cap: cv2.VideoCapture, frame_index: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    return ret, frame

# ✅ 파일 정렬: <action>_숫자.mp4 먼저 숫자순, 그 다음 KakaoTalk 등은 파일명순
def sort_key_for_action(action: str, filename: str):
    base = os.path.splitext(filename)[0]
    m = re.match(rf"^{re.escape(action)}_(\d+)$", base)
    if m:
        return (0, int(m.group(1)))   # 예: 화장실_0, 화장실_1, ...
    return (1, base.lower())          # 그 외(KakaoTalk_...)는 뒤로



# 변환 시작
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:

    # Raw_Videos 폴더 내의 모든 행동(단어) 폴더 탐색
    actions = sorted(os.listdir(RAW_VIDEO_PATH))  # ✅ 재현성

    for action in actions:
        video_folder = os.path.join(RAW_VIDEO_PATH, action)
        if not os.path.isdir(video_folder):
            continue

        # ✅ mp4만 + 정렬(재현성)
        videos = [v for v in os.listdir(video_folder) if v.lower().endswith('.mp4')]
        videos = sorted(videos, key=lambda f: sort_key_for_action(action, f))

        print(f"📂 '{action}' 변환 시작... (총 {len(videos)}개 영상)")
        print(f"   📍 추출 구간: {ACTION_START_SEC}초부터 각 영상의 끝까지 ({sequence_length}프레임 균일 샘플링)")

        for video_idx, video_name in enumerate(videos):
            video_path = os.path.join(video_folder, video_name)
            cap = cv2.VideoCapture(video_path)

            total_frames, fps = get_total_frames_and_fps(cap)
            video_duration = total_frames / fps if fps > 0 else 0
            sample_indices = build_sample_indices(total_frames, fps)

            # 저장 폴더 생성 (예: MP_Data_New/화장실/0)
            save_folder = os.path.join(OUTPUT_DATA_PATH, action, str(video_idx))
            safe_mkdir(save_folder)

            last_good_keypoints = None

            for saved_cnt, frame_index in enumerate(sample_indices):
                ret, frame = read_frame_at(cap, frame_index)

                if not ret or frame is None:
                    # ✅ 프레임을 못 읽으면 마지막 정상 키포인트로 채우기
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

            # ▼▼▼ [여기 추가] 진행 상황 출력 코드 ▼▼▼
            # 10개마다 혹은 마지막 영상일 때 출력
            current_count = video_idx + 1
            if current_count % 10 == 0 or current_count == len(videos):
                action_frames = len(sample_indices)
                print(f"   ✅ 진행 중: {current_count}/{len(videos)} 완료 (방금 처리: {video_name}, 길이: {video_duration:.2f}초, 추출: {action_frames}프레임)")
            # ▲▲▲ [여기까지] ▲▲▲

print("✅ 모든 변환이 완료되었습니다! 이제 학습시키세요.")
print(f"📌 추출 구간: {ACTION_START_SEC}초부터 각 영상의 끝까지 ({sequence_length}프레임 균일 샘플링)")
print(f"💡 효과: 30프레임 대비 2배 정보량, 전체 동작을 고르게 커버")
print(f"⚠️ 주의: train_final_model.py의 sequence_length를 {sequence_length}로 변경해야 합니다!")

