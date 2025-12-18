import os
import json
import requests
from bs4 import BeautifulSoup
import cv2
import mediapipe as mp


########################################
# 1) HTML → mp4 URL 추출
########################################
def get_video_url(page_url):
    response = requests.get(page_url)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    mp4_tag = soup.find("source", {"type": "video/mp4"})
    if mp4_tag is None:
        print(f"[WARN] mp4 not found for {page_url}")
        return None

    video_url = mp4_tag["src"]

    if video_url.startswith("/"):
        video_url = "https://sldict.korean.go.kr" + video_url

    return video_url


########################################
# 2) mp4 다운로드
########################################
def download_video(video_url, save_path):
    r = requests.get(video_url, stream=True)
    r.raise_for_status()

    with open(save_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)


########################################
# 3) Mediapipe 키포인트 추출 (Face 포함)
########################################
mp_holistic = mp.solutions.holistic

def extract_keypoints(video_path):
    cap = cv2.VideoCapture(video_path)
    keyframe_list = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=2,
        refine_face_landmarks=True  # Face Mesh 정교함 ↑
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)

            frame_kps = {
                "pose": [],
                "left_hand": [],
                "right_hand": [],
                "face": []
            }

            if res.pose_landmarks:
                for lm in res.pose_landmarks.landmark:
                    frame_kps["pose"].append([lm.x, lm.y, lm.z])

            if res.left_hand_landmarks:
                for lm in res.left_hand_landmarks.landmark:
                    frame_kps["left_hand"].append([lm.x, lm.y, lm.z])

            if res.right_hand_landmarks:
                for lm in res.right_hand_landmarks.landmark:
                    frame_kps["right_hand"].append([lm.x, lm.y, lm.z])

            if res.face_landmarks:
                for lm in res.face_landmarks.landmark:
                    frame_kps["face"].append([lm.x, lm.y, lm.z])

            keyframe_list.append(frame_kps)

    cap.release()
    return keyframe_list


########################################
# 4) 전체 파이프라인 실행
########################################
def process_dataset(json_path, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        word = item["word"]
        url = item["url"]

        print(f"\n===== Processing '{word}' =====")
        print(f"URL: {url}")

        # mp4 URL 추출
        mp4_url = get_video_url(url)
        if mp4_url is None:
            continue
        print(f"mp4 URL → {mp4_url}")

        # 저장 폴더 준비
        save_folder = os.path.join(output_dir, word)
        os.makedirs(save_folder, exist_ok=True)

        video_path = os.path.join(save_folder, f"{word}.mp4")
        json_path_out = os.path.join(save_folder, f"{word}.json")

        # 영상 다운로드
        print("Downloading video...")
        download_video(mp4_url, video_path)

        # 키포인트 추출
        print("Extracting keypoints...")
        keypoints = extract_keypoints(video_path)

        # JSON 저장
        result = {
            "word": word,
            "dictionary_url": url,
            "video_url": mp4_url,
            "keypoints": keypoints
        }

        with open(json_path_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"Saved: {json_path_out}")

        # 스토리지 절약 → mp4 삭제
        print("Removing downloaded video to save storage...")
        os.remove(video_path)

        print(f"Done: {word}")


########################################
# 5) 실행부
########################################
if __name__ == "__main__":
    # 실행 위치 기준으로 JSON 파일 경로 설정
    json_input = "aidata/수어공공데이터.json"

    process_dataset(json_input, output_dir="aidata/output")
