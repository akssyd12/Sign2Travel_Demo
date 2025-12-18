# test_with_video.py
"""
비디오 파일로 수어 인식 테스트
카메라가 없는 서버 환경에서도 테스트 가능
"""

import os
import sys
import cv2

AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(AI_BASE_DIR)

from realtime_sign_recognition_improved import ImprovedRealtimeSignRecognizer

def main():
    # 사용 가능한 비디오 파일 확인
    video_files = [
        os.path.join(AI_BASE_DIR, "aidata/IMG_6010.mp4"),
        os.path.join(AI_BASE_DIR, "aidata/test_video.mp4"),
    ]
    
    # 존재하는 비디오 파일 찾기
    video_path = None
    for vf in video_files:
        if os.path.exists(vf):
            video_path = vf
            break
    
    if not video_path:
        print("❌ 테스트할 비디오 파일을 찾을 수 없습니다.")
        print("사용법: python test_with_video.py [비디오_파일_경로]")
        return
    
    print("="*60)
    print("비디오 파일로 수어 인식 테스트")
    print("="*60)
    print(f"비디오 파일: {video_path}")
    print("="*60 + "\n")
    
    # 커맨드라인 인자로 비디오 파일 지정 가능
    if len(sys.argv) > 1:
        if os.path.exists(sys.argv[1]):
            video_path = sys.argv[1]
        else:
            print(f"⚠️  지정한 파일이 없습니다: {sys.argv[1]}")
            print(f"기본 파일 사용: {video_path}")
    
    recognizer = ImprovedRealtimeSignRecognizer()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 비디오 파일을 열 수 없습니다: {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"비디오 정보:")
    print(f"  - FPS: {fps:.2f}")
    print(f"  - 총 프레임: {total_frames}")
    print(f"  - 재생 시간: {duration:.2f}초")
    print("\n처리 중... (프레임별 인식 결과를 출력합니다)\n")
    
    recognized_words = []
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            result = recognizer.process_frame(frame)
            
            # 인식 완료 시
            if result["recognized"]:
                word = result["word"]
                confidence = result["confidence"]
                time_sec = frame_count / fps if fps > 0 else 0
                print(f"✅ [{time_sec:.2f}초] 단어 인식: {word} (신뢰도: {confidence:.2%})")
                recognized_words.append({
                    "word": word,
                    "confidence": confidence,
                    "time": time_sec,
                    "frame": frame_count
                })
                recognizer.reset()
            
            # 주기적으로 상태 출력
            if frame_count % 30 == 0:
                time_sec = frame_count / fps if fps > 0 else 0
                status = "인식 중" if result.get("word") else "대기 중"
                print(f"[{time_sec:.2f}초] {status}: {result['message']}")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  사용자에 의해 중단되었습니다.")
    finally:
        cap.release()
        recognizer.reset()
        
        print("\n" + "="*60)
        print("최종 결과")
        print("="*60)
        if recognized_words:
            print(f"총 {len(recognized_words)}개의 단어가 인식되었습니다:\n")
            for i, word_info in enumerate(recognized_words, 1):
                print(f"{i}. {word_info['word']} (신뢰도: {word_info['confidence']:.2%}, 시간: {word_info['time']:.2f}초)")
            print(f"\n단어 리스트: {[w['word'] for w in recognized_words]}")
        else:
            print("⚠️  인식된 단어가 없습니다.")
            print("\n가능한 원인:")
            print("  1. 신뢰도 임계값이 너무 높음 (현재: 70%)")
            print("  2. 비디오에 수어 동작이 없음")
            print("  3. 프레임 버퍼가 충분히 채워지지 않음")
        print("="*60)


if __name__ == "__main__":
    main()

