#!/usr/bin/env python3
"""
ai_worker.py의 eng2sign 기능을 테스트하는 스크립트
사용자 입력을 받아서 영상 출력이 잘 되는지 확인
"""
import json
import subprocess
import sys
import os

# ai_worker.py 경로
AI_WORKER_PATH = os.path.join(os.path.dirname(__file__), "ai_worker.py")

def test_eng2sign(text):
    """
    eng2sign 기능 테스트
    
    Args:
        text: 입력할 영어 문장
    """
    print(f"\n{'='*60}")
    print(f"🧪 테스트 시작: '{text}'")
    print(f"{'='*60}\n")
    
    # 요청 JSON 생성
    request = {
        "requestId": "test_001",
        "type": "eng2sign",
        "data": {
            "text": text,
            "inputType": "TEXT"
        }
    }
    
    # ai_worker.py 실행
    try:
        process = subprocess.Popen(
            [sys.executable, AI_WORKER_PATH],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # 요청 전송
        request_json = json.dumps(request, ensure_ascii=False)
        stdout, stderr = process.communicate(input=request_json + "\n", timeout=300)
        
        # 결과 출력
        print("📤 요청:")
        print(json.dumps(request, ensure_ascii=False, indent=2))
        print("\n" + "-"*60)
        
        if stderr:
            print("📋 로그 (stderr):")
            print(stderr)
            print("-"*60)
        
        if stdout:
            print("📥 응답:")
            try:
                response = json.loads(stdout.strip())
                print(json.dumps(response, ensure_ascii=False, indent=2))
                
                # 결과 분석
                if response.get("success"):
                    result = response.get("result", {})
                    print("\n✅ 성공!")
                    print(f"   - 글로스 토큰: {result.get('glossTokens', [])}")
                    print(f"   - 한국어 문장: {result.get('koreanIntermediate', 'N/A')}")
                    print(f"   - 영어 문장: {result.get('englishText', 'N/A')}")
                    print(f"   - 영상 URL: {result.get('videoUrl', 'N/A')}")
                    
                    # 영상 파일 존재 확인
                    video_url = result.get('videoUrl', '')
                    if video_url:
                        video_path = os.path.join(
                            os.path.dirname(os.path.dirname(__file__)),
                            video_url.lstrip('/')
                        )
                        if os.path.exists(video_path):
                            file_size = os.path.getsize(video_path)
                            print(f"   - 영상 파일 크기: {file_size / 1024 / 1024:.2f} MB")
                            print(f"   ✅ 영상 파일 생성 확인됨!")
                        else:
                            print(f"   ⚠️ 영상 파일을 찾을 수 없습니다: {video_path}")
                else:
                    print("\n❌ 실패!")
                    print(f"   - 에러 코드: {response.get('errorCode', 'N/A')}")
                    print(f"   - 메시지: {response.get('message', 'N/A')}")
            except json.JSONDecodeError:
                print("⚠️ JSON 파싱 실패:")
                print(stdout)
        else:
            print("⚠️ 응답이 없습니다.")
        
        print(f"\n{'='*60}\n")
        
    except subprocess.TimeoutExpired:
        print("❌ 타임아웃: 5분 내에 응답이 없습니다.")
        process.kill()
    except Exception as e:
        print(f"❌ 오류 발생: {e}")


def main():
    """메인 함수"""
    print("="*60)
    print("🎬 eng2sign 기능 테스트")
    print("="*60)
    
    # 사용자 입력 받기
    if len(sys.argv) > 1:
        # 명령줄 인자로 입력
        test_text = " ".join(sys.argv[1:])
        print(f"\n📝 명령줄에서 받은 입력: '{test_text}'")
    else:
        # 대화형 입력
        print("\n💡 사용법:")
        print("   1. 명령줄: python test_eng2sign.py 'how are you doing?'")
        print("   2. 대화형: python test_eng2sign.py")
        print()
        test_text = input("영어 문장을 입력하세요: ").strip()
        
        if not test_text:
            print("⚠️ 입력이 없어 기본 테스트 문장을 사용합니다.")
            test_text = "how are you doing?"
    
    # 테스트 실행
    test_eng2sign(test_text)


if __name__ == "__main__":
    main()




