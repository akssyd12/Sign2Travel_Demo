import cv2
import mediapipe as mp
import numpy as np
import os
import requests
import json
import re
from tqdm import tqdm
from google.colab import drive

# 1. 구글 드라이브 마운트
drive.mount('/content/drive')

# --- [설정 변경: 폴더 구조] ---
PROJECT_FOLDER = 'SignLanguage_Project'
# 결과를 저장할 '상위 폴더'
BASE_PATH = os.path.join('/content/drive/MyDrive', PROJECT_FOLDER)

# 낱개 파일들이 들어갈 '전용 폴더' 생성 (예: keypoints_data_part_2)
KEYPOINT_SAVE_FOLDER = os.path.join(BASE_PATH, 'keypoints_data_part_1')

# 폴더가 없으면 만듭니다.
if not os.path.exists(KEYPOINT_SAVE_FOLDER):
    os.makedirs(KEYPOINT_SAVE_FOLDER)
    print(f"📂 저장할 폴더를 생성했습니다: {KEYPOINT_SAVE_FOLDER}")
else:
    print(f"📂 저장할 폴더가 이미 있습니다: {KEYPOINT_SAVE_FOLDER}")

# 입력 파일 (URL 목록)
INPUT_FILE = '/content/drive/MyDrive/sign_language_part_1.json'
ERROR_LOG_FILE = os.path.join(BASE_PATH, 'error_logs_part_1.json')
TEMP_VIDEO = 'temp_process_part_1.mp4'

# MediaPipe 모델 초기화
mp_holistic = mp.solutions.holistic

# --- [도구 함수들] ---

# [도구 1] 파일명 청소부 (특수문자 제거)
# 윈도우나 리눅스에서는 파일명에 \ / : * ? " < > | 를 쓸 수 없습니다.
def clean_filename(filename):
    return re.sub(r'[\\/*?:"<>|]', "", filename)

# [도구 2] URL 추출 (기존 동일)
def get_video_url(page_url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(page_url, headers=headers, timeout=10)
        mp4_pattern = r"(http://sldict\.korean\.go\.kr/multimedia/[^\s\"']+\.mp4)"
        match = re.search(mp4_pattern, response.text)
        if match: return match.group(1)
        preview_pattern = r"value=\"(http://sldict\.korean\.go\.kr/multimedia/[^\s\"']+\.jpg)\""
        preview_match = re.search(preview_pattern, response.text)
        if preview_match:
            img_url = preview_match.group(1)
            if "105X105.jpg" in img_url: return img_url.replace("105X105.jpg", "700X466.mp4")
        return None
    except: return None

# [도구 3] 키포인트 추출 (Y반전 + 하체제거 적용됨)
def extract_keypoints_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames_data = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)

            frame_info = {"frame_index": frame_idx}

            # 1. Face (Y 반전 X)
            if results.face_landmarks:
                frame_info['face'] = [{'x': round(lm.x, 4), 'y': round(lm.y, 4), 'z': round(lm.z, 4)} for lm in results.face_landmarks.landmark]

            # 2. Pose (상체만 + Y 반전 X)
            if results.pose_landmarks:
                pose_list = []
                for i, lm in enumerate(results.pose_landmarks.landmark):
                    if i < 23: # 하체 제거
                        pose_list.append({'x': round(lm.x, 4), 'y': round(lm.y, 4), 'z': round(lm.z, 4)})
                frame_info['pose'] = pose_list

            # 3. Hands (Y 반전 X)
            if results.left_hand_landmarks:
                frame_info['left_hand'] = [{'x': round(lm.x, 4), 'y': round(lm.y, 4), 'z': round(lm.z, 4)} for lm in results.left_hand_landmarks.landmark]
            if results.right_hand_landmarks:
                frame_info['right_hand'] = [{'x': round(lm.x, 4), 'y': round(lm.y, 4), 'z': round(lm.z, 4)} for lm in results.right_hand_landmarks.landmark]

            if 'pose' in frame_info or 'left_hand' in frame_info or 'right_hand' in frame_info:
                frames_data.append(frame_info)
            frame_idx += 1

    cap.release()
    return frames_data

# --- [메인 실행 로직] ---

if os.path.exists(INPUT_FILE):
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        target_data = json.load(f)
    print(f"[Part 1] 처리할 목록: {len(target_data)}개")
else:
    print(f"🚨 오류: 입력 파일({INPUT_FILE})이 없습니다.")
    target_data = []

error_logs = []

print(f"\n--- [Part 1] 개별 파일 저장 시작 ---")

for item in tqdm(target_data):
    word = item['word']

    # 1. 파일명 만들기 (특수문자 제거)
    safe_filename = clean_filename(word) + ".json"
    save_path = os.path.join(KEYPOINT_SAVE_FOLDER, safe_filename)

    # [스마트 기능] 이미 작업한 파일이면 건너뛰기! (이어하기 기능)
    if os.path.exists(save_path):
        continue

    page_url = item['url']

    try:
        video_url = get_video_url(page_url)

        if not video_url:
            error_logs.append({'word': word, 'reason': 'URL Not Found'})
            continue

        with requests.get(video_url, stream=True) as r:
            r.raise_for_status()
            with open(TEMP_VIDEO, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        keypoints = extract_keypoints_from_video(TEMP_VIDEO)

        if keypoints:
            # 2. 결과 데이터 구조 만들기
            final_data = {
                'word': word,
                'video_url': video_url,
                'total_frames': len(keypoints),
                'data': keypoints
            }

            # 3. [바로 저장] 리스트에 담지 않고 바로 파일로 씁니다.
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(final_data, f, ensure_ascii=False, indent=2) # 보기 좋게 indent 추가
        else:
             error_logs.append({'word': word, 'reason': 'No Landmarks Detected'})

    except Exception as e:
        error_logs.append({'word': word, 'reason': str(e)})

    finally:
        if os.path.exists(TEMP_VIDEO):
            os.remove(TEMP_VIDEO)

# 에러 로그 저장
if error_logs:
    with open(ERROR_LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(error_logs, f, ensure_ascii=False, indent=2)

print(f"\n✅ 작업 완료!")
print(f"파일들이 저장된 폴더: {KEYPOINT_SAVE_FOLDER}")