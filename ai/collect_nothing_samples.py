# collect_nothing_samples.py
"""
nothing 클래스 샘플 수집을 위한 도우미 스크립트
카메라로 의미 없는 동작을 촬영하고 키포인트를 추출하여 JSON 파일로 저장
"""

import os
import sys
import cv2
import json
import numpy as np
import mediapipe as mp
from datetime import datetime

# 로그 억제
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"

AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(AI_BASE_DIR, "aidata/keypoints/nothing")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# MediaPipe 설정
mp_holistic = mp.solutions.holistic

# =========================================================
# 키포인트 추출 함수
# =========================================================
def extract_keypoints_from_frame(frame, holistic):
    """
    단일 프레임에서 키포인트 추출
    """
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = holistic.process(image)
    
    frame_data = {}
    
    # Face
    if results.face_landmarks:
        frame_data["face"] = [
            {"x": round(lm.x, 4), "y": round(lm.y, 4), "z": round(lm.z, 4)}
            for lm in results.face_landmarks.landmark
        ]
    
    # Pose (23개만 사용)
    if results.pose_landmarks:
        pose_list = []
        for i, lm in enumerate(results.pose_landmarks.landmark):
            if i < 23:
                pose_list.append({"x": round(lm.x, 4), "y": round(lm.y, 4), "z": round(lm.z, 4)})
        frame_data["pose"] = pose_list
    
    # Left Hand
    if results.left_hand_landmarks:
        frame_data["left_hand"] = [
            {"x": round(lm.x, 4), "y": round(lm.y, 4), "z": round(lm.z, 4)}
            for lm in results.left_hand_landmarks.landmark
        ]
    
    # Right Hand
    if results.right_hand_landmarks:
        frame_data["right_hand"] = [
            {"x": round(lm.x, 4), "y": round(lm.y, 4), "z": round(lm.z, 4)}
            for lm in results.right_hand_landmarks.landmark
        ]
    
    return frame_data


# =========================================================
# 메인 함수
# =========================================================
def main():
    print("="*60)
    print("nothing 클래스 샘플 수집 도구")
    print("="*60)
    print("\n사용법:")
    print("  - 's' 키: 현재 프레임부터 녹화 시작")
    print("  - 'e' 키: 녹화 종료 및 저장")
    print("  - 'q' 키: 프로그램 종료")
    print("\n의미 없는 동작 예시:")
    print("  - 차렷 자세")
    print("  - 뒷짐진 자세")
    print("  - 머리 긁는 동작")
    print("  - 수어 동작을 하려다 마는 자세")
    print("  - 팔짱 끼는 자세")
    print("  - 기타 수어가 아닌 일반 동작")
    print("="*60)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 카메라를 열 수 없습니다.")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    is_recording = False
    frames_data = []
    sample_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 키포인트 추출
            frame_keypoints = extract_keypoints_from_frame(frame, holistic)
            
            # 녹화 중이면 프레임 저장
            if is_recording:
                if frame_keypoints.get("pose") or frame_keypoints.get("left_hand") or frame_keypoints.get("right_hand"):
                    frame_keypoints["frame_index"] = len(frames_data)
                    frames_data.append(frame_keypoints)
            
            # 화면에 표시
            status_text = "녹화 중..." if is_recording else "대기 중"
            color = (0, 0, 255) if is_recording else (0, 255, 0)
            cv2.putText(frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            if is_recording:
                cv2.putText(frame, f"프레임: {len(frames_data)}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.putText(frame, "s:시작 e:종료 q:종료", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Nothing Class Sample Collector', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                if not is_recording:
                    is_recording = True
                    frames_data = []
                    print("\n📹 녹화 시작...")
            elif key == ord('e'):
                if is_recording:
                    is_recording = False
                    
                    if len(frames_data) > 0:
                        # JSON 저장
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"nothing_{timestamp}.json"
                        filepath = os.path.join(OUTPUT_DIR, filename)
                        
                        output_data = {
                            "word": "nothing",
                            "source": "camera_collection",
                            "total_frames": len(frames_data),
                            "data": frames_data
                        }
                        
                        with open(filepath, 'w', encoding='utf-8') as f:
                            json.dump(output_data, f, ensure_ascii=False, indent=2)
                        
                        sample_count += 1
                        print(f"✅ 저장 완료: {filename} ({len(frames_data)} 프레임)")
                        print(f"   경로: {filepath}")
                    else:
                        print("⚠️  저장할 프레임이 없습니다.")
                    
                    frames_data = []
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        holistic.close()
        
        print("\n" + "="*60)
        print(f"총 {sample_count}개의 nothing 샘플을 수집했습니다.")
        print(f"저장 위치: {OUTPUT_DIR}")
        print("\n다음 단계:")
        print("1. add_nothing_class.py를 실행하여 데이터셋에 nothing 클래스를 추가하세요")
        print("2. train_augmented.py를 실행하여 모델을 재학습하세요")
        print("="*60)


if __name__ == "__main__":
    main()

