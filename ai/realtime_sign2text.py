# realtime_sign2text.py
"""
실시간 카메라 입력을 통한 수어 인식 및 번역 시스템
- 카메라로 수어 입력
- MediaPipe로 키포인트 추출
- AI 모델로 단어 분류
- LLM으로 자연스러운 문장 변환 (한국어 + 영어)
"""

import os
import sys
import cv2
import json
from collections import deque

# 로그 억제
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"

AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(AI_BASE_DIR)

from realtime_sign_recognition import RealtimeSignRecognizer
from llm_helper import convert_gloss_to_text_dict


class RealtimeSign2Text:
    """
    실시간 수어 인식 및 번역 클래스
    """
    def __init__(self):
        self.recognizer = RealtimeSignRecognizer()
        self.recognized_words = []  # 인식된 단어 리스트
        self.is_recording = False   # 현재 단어 인식 중인지 여부
        
    def process_frame(self, frame):
        """
        단일 프레임 처리
        
        Returns:
            dict: {
                "status": str,           # "waiting" | "recognizing" | "recognized"
                "current_word": str,    # 현재 예측 단어
                "confidence": float,    # 신뢰도
                "message": str,          # 상태 메시지
                "recognized_words": List[str]  # 지금까지 인식된 단어 리스트
            }
        """
        result = self.recognizer.process_frame(frame)
        
        if result["recognized"]:
            # 단어 인식 완료
            word = result["word"]
            confidence = result["confidence"]
            
            self.recognized_words.append(word)
            self.recognizer.reset()  # 다음 단어 인식을 위해 리셋
            
            return {
                "status": "recognized",
                "current_word": word,
                "confidence": confidence,
                "message": f"✅ 인식됨: {word} (신뢰도: {confidence:.2%})",
                "recognized_words": self.recognized_words.copy()
            }
        else:
            # 인식 중
            return {
                "status": "recognizing" if len(self.recognized_words) == 0 or self.recognized_words else "waiting",
                "current_word": result.get("word"),
                "confidence": result.get("confidence", 0.0),
                "message": result.get("message", ""),
                "recognized_words": self.recognized_words.copy()
            }
    
    def get_translation(self):
        """
        현재까지 인식된 단어 리스트를 자연스러운 문장으로 변환
        
        Returns:
            dict: {
                "korean": str,
                "english": str,
                "sentence_type": str,
                "gloss_sequence": List[str]
            }
        """
        if not self.recognized_words:
            return {
                "korean": "",
                "english": "",
                "sentence_type": "Statement",
                "gloss_sequence": []
            }
        
        result = convert_gloss_to_text_dict(self.recognized_words)
        result["gloss_sequence"] = self.recognized_words.copy()
        return result
    
    def reset(self):
        """인식 상태 초기화"""
        self.recognized_words.clear()
        self.recognizer.reset()
    
    def clear_last_word(self):
        """마지막 인식된 단어 제거"""
        if self.recognized_words:
            self.recognized_words.pop()
            self.recognizer.reset()


def main():
    """
    메인 실행 함수
    """
    print("="*60)
    print("실시간 수어 인식 및 번역 시스템")
    print("="*60)
    print("사용법:")
    print("  - 카메라 앞에서 수어를 표현하세요")
    print("  - 'r' 키: 인식된 단어 리스트 초기화")
    print("  - 'c' 키: 마지막 단어 제거")
    print("  - 't' 키: 현재 단어 리스트를 문장으로 변환")
    print("  - 'q' 키: 종료")
    print("="*60)
    
    recognizer = RealtimeSign2Text()
    
    # 카메라 초기화
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 카메라를 열 수 없습니다.")
        sys.exit(1)
    
    # 화면 크기 설정
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n📹 카메라 시작...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 프레임 처리
            result = recognizer.process_frame(frame)
            
            # 화면에 정보 표시
            y_offset = 30
            line_height = 25
            
            # 상태 메시지
            cv2.putText(frame, result["message"], (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += line_height
            
            # 현재 예측 단어
            if result.get("current_word"):
                conf_text = f"예측: {result['current_word']} ({result['confidence']:.1%})"
                cv2.putText(frame, conf_text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                y_offset += line_height
            
            # 인식된 단어 리스트
            if result["recognized_words"]:
                words_text = "인식된 단어: " + " → ".join(result["recognized_words"])
                cv2.putText(frame, words_text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y_offset += line_height
            
            # 안내 메시지
            help_text = "r:리셋 c:삭제 t:번역 q:종료"
            cv2.putText(frame, help_text, (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Real-time Sign Recognition & Translation', frame)
            
            # 키 입력 처리
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                recognizer.reset()
                print("\n🔄 인식 상태 초기화")
            elif key == ord('c'):
                recognizer.clear_last_word()
                print(f"\n🗑️  마지막 단어 제거. 현재 단어 리스트: {recognizer.recognized_words}")
            elif key == ord('t'):
                if recognizer.recognized_words:
                    print("\n" + "="*60)
                    print("📝 번역 요청 중...")
                    translation = recognizer.get_translation()
                    print("\n결과:")
                    print(f"  글로스: {translation['gloss_sequence']}")
                    print(f"  한국어: {translation['korean']}")
                    print(f"  영어: {translation['english']}")
                    print(f"  문장 유형: {translation['sentence_type']}")
                    print("="*60)
                else:
                    print("\n⚠️  번역할 단어가 없습니다.")
            
            # 인식 완료 시 콘솔 출력
            if result["status"] == "recognized":
                print(f"\n✅ 단어 인식: {result['current_word']} (신뢰도: {result['confidence']:.2%})")
                print(f"   현재 단어 리스트: {result['recognized_words']}")
                
    except KeyboardInterrupt:
        print("\n\n⚠️  사용자에 의해 중단되었습니다.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # 최종 결과 출력
        if recognizer.recognized_words:
            print("\n" + "="*60)
            print("📊 최종 인식 결과")
            print("="*60)
            print(f"인식된 단어 리스트: {recognizer.recognized_words}")
            
            print("\n📝 번역 요청 중...")
            translation = recognizer.get_translation()
            print("\n번역 결과:")
            print(f"  한국어: {translation['korean']}")
            print(f"  영어: {translation['english']}")
            print(f"  문장 유형: {translation['sentence_type']}")
            print("="*60)
        
        print("\n👋 프로그램을 종료합니다.")


if __name__ == "__main__":
    main()

