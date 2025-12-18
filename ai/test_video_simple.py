# test_video_simple.py
"""
간단한 비디오 인식 테스트
기존 test_sign2speech.py와 동일한 방식 (전체 비디오를 한 번에 처리)
"""

import os
import sys

# 로그 억제
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"

AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(AI_BASE_DIR)

# 기존 test_sign2speech.py를 직접 실행
if __name__ == "__main__":
    print("="*60)
    print("비디오 파일 수어 인식 테스트")
    print("="*60)
    print("기존 test_sign2speech.py를 사용합니다.")
    print("="*60 + "\n")
    
    # test_sign2speech.py의 run_pipeline 함수 직접 호출
    import test_sign2speech as s2s
    
    # 비디오 경로 설정
    video_path = os.path.join(AI_BASE_DIR, "aidata/IMG_6010.mp4")
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"❌ 비디오 파일을 찾을 수 없습니다: {video_path}")
        sys.exit(1)
    
    # VIDEO_PATH를 임시로 변경
    original_video_path = s2s.VIDEO_PATH
    s2s.VIDEO_PATH = video_path
    
    print(f"비디오 파일: {video_path}\n")
    
    try:
        # run_pipeline 함수 실행
        s2s.run_pipeline()
    finally:
        # 원래 경로로 복원
        s2s.VIDEO_PATH = original_video_path

