import os
from groq import Groq
import json
import re  # 텍스트 청소를 위한 도구

# ---------------------------------------------------------
# [1] 기본 경로 설정 (이 파일 기준)
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# .env 파일 경로 (이 파일과 같은 폴더에 있다고 가정)
ENV_PATH = os.path.join(BASE_DIR, ".env")


def load_env_from_file(env_path: str):
    """
    .env 파일을 직접 읽어서 os.environ에 넣는 간단한 로더.
    - 형식: KEY=VALUE
    - #으로 시작하는 줄은 주석으로 처리
    - 이미 os.environ에 값이 있으면 덮어쓰지 않음(서버 환경변수 우선)
    """
    if not os.path.exists(env_path):
        print(f"ℹ️ [.env] 파일이 없습니다: {env_path} (환경변수만 사용)")
        return

    print(f"🔐 [.env] 파일 로드: {env_path}")
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            # 양쪽 따옴표 제거
            value = value.strip().strip('"').strip("'")

            # 이미 OS 환경변수에 있으면 .env 값으로 덮어쓰지 않음
            if key not in os.environ:
                os.environ[key] = value


# ---------------------------------------------------------
# [2] .env 로드 후, GROQ_API_KEY 가져오기
# ---------------------------------------------------------
load_env_from_file(ENV_PATH)

MY_API_KEY = os.environ.get("GROQ_API_KEY")

if not MY_API_KEY:
    # 여기서 에러 메시지만 출력하고 종료하거나, 예외를 던질 수 있음
    raise RuntimeError(
        "❌ [Error] GROQ_API_KEY가 설정되지 않았습니다.\n"
        "   - .env 파일(같은 폴더)에 다음 형식으로 추가하세요:\n"
        "       GROQ_API_KEY=여기에_API_키\n"
        "   - 또는 서버 환경변수에 GROQ_API_KEY를 설정하세요."
    )

# ---------------------------------------------------------
# [3] Groq 클라이언트 생성
# ---------------------------------------------------------
client = Groq(api_key=MY_API_KEY)

# 프롬프트 파일 경로 (요청하신 경로 반영)
PROMPT_ENG2KSL = os.path.join(BASE_DIR, "prompts/eng2ksl.txt")
PROMPT_KSL2ENG = os.path.join(BASE_DIR, "prompts/ksl2eng.txt")


def read_file(path):
    """파일 읽기 함수"""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"❌ [Error] 파일을 찾을 수 없습니다: {path}")
        return None


# --- [2. 테스트 함수 정의] ---

def test_eng_to_ksl():
    print("\n" + "="*50)
    print("🚀 [Test 1] 영어 -> 수어 (ENG2KSL)")
    print("="*50)
    
    system_prompt = read_file(PROMPT_ENG2KSL)
    if not system_prompt:
        return

    input_text = "where is your seat?"
    print(f"📥 입력 텍스트: \"{input_text}\"")

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Input: \"{input_text}\""}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        result = json.loads(response.choices[0].message.content)
        print("✅ [성공] 결과:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"❌ [실패] 에러 발생: {e}")


def test_ksl_to_eng():
    print("\n" + "="*50)
    print("🚀 [Test 2] 수어 -> 영어 (KSL2ENG)")
    print("="*50)

    system_prompt = read_file(PROMPT_KSL2ENG)
    if not system_prompt:
        return

    # 수어 단어 리스트 (한글 텍스트 나열)
    gloss_list = ['나', '짐', '놓아두다', '비행기']
    print(f"📥 입력 리스트: {gloss_list}")

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Input: {str(gloss_list)}"}
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        result = json.loads(response.choices[0].message.content)
        print("✅ [성공] 결과:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"❌ [실패] 에러 발생: {e}")


# --- [3. 메인 실행] ---
if __name__ == "__main__":
    print(f"📂 실행 위치: {BASE_DIR}")
    
    test_eng_to_ksl()
    test_ksl_to_eng()
