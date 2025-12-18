import os
import json
from groq import Groq

# ---------------------------------------------------------
# [설정] 경로 및 API 키
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
PROMPT_ENG2KSL = os.path.join(BASE_DIR, "prompts/eng2ksl_update.txt")
PROMPT_KSL2ENG = os.path.join(BASE_DIR, "prompts/ksl2eng.txt")

def load_env_from_file(env_path: str):
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# call_llm.py (추가 부분)

PROMPT_ENSEMBLE = os.path.join(BASE_DIR, "prompts/ensemble_ksl.txt")

def generate_sentence_from_dual_gloss(list_30fps: list, list_60fps: list):
    """
    두 모델의 글로스 리스트를 받아 LLM을 통해 최종 문장을 생성합니다.
    """
    if not client:
        print("❌ [Error] Groq API Key가 설정되지 않았습니다.")
        return None

    system_prompt = read_file(PROMPT_ENSEMBLE)
    if not system_prompt:
        return None

    # LLM에 보낼 입력 데이터 구성
    user_input_json = {
        "model_30fps": list_30fps,
        "model_60fps": list_60fps
    }
    
    print(f"🤖 [LLM] 앙상블 분석 요청:\n - A: {list_30fps}\n - B: {list_60fps}")

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_input_json, ensure_ascii=False)}
            ],
            temperature=0.2, # 분석이므로 창의성보다는 논리성 중요
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        return json.loads(content)

    except Exception as e:
        print(f"❌ [LLM] 앙상블 API 호출 중 에러 발생: {e}")
        return None
    
    
# 환경 변수 로드
load_env_from_file(ENV_PATH)
MY_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=MY_API_KEY) if MY_API_KEY else None

def read_file(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"❌ [Error] 프롬프트 파일을 찾을 수 없습니다: {path}")
        return None

# ---------------------------------------------------------
# [핵심] 외부에서 호출할 함수
# ---------------------------------------------------------
def convert_text_to_gloss(input_text: str):
    """
    영어 텍스트를 입력받아 LLM을 통해 수어 글로스(단어) 리스트를 반환합니다.
    Example Input: "Where is your seat?"
    Example Output: ["당신", "좌석", "어디"]
    """
    if not client:
        print("❌ [Error] Groq API Key가 설정되지 않았습니다.")
        return []

    system_prompt = read_file(PROMPT_ENG2KSL)
    if not system_prompt:
        return []

    print(f"🤖 [LLM] 번역 요청: \"{input_text}\"")

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Input: \"{input_text}\""}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        
        # 응답 파싱
        content = response.choices[0].message.content
        result_json = json.loads(content)
        
        # 프롬프트가 어떤 키(key)로 리스트를 주는지에 따라 수정 필요
        # 보통 {"gloss_list": [...]} 또는 {"glosses": [...]} 형태라고 가정
        # 여기서는 JSON 안의 첫 번째 리스트 값을 찾아서 반환하도록 유연하게 처리
        for key, value in result_json.items():
            if isinstance(value, list):
                print(f"✅ [LLM] 변환 완료: {value}")
                return value
        
        # 리스트를 못 찾은 경우
        print(f"⚠️ [LLM] JSON에서 리스트를 찾지 못함: {result_json}")
        return []

    except Exception as e:
        print(f"❌ [LLM] API 호출 중 에러 발생: {e}")
        return []

# ---------------------------------------------------------
# [기능 2] Gloss -> Text (신규 추가)
# ---------------------------------------------------------
def convert_gloss_to_text(gloss_list: list):
    """
    수어 글로스 리스트 -> 자연스러운 영어 문장
    Example Input: ["YOU", "SEAT", "WHERE"]
    Example Output: "Where is your seat?"
    """
    if not client:
        print("❌ [Error] Groq API Key가 설정되지 않았습니다.")
        return ""

    system_prompt = read_file(PROMPT_KSL2ENG)
    if not system_prompt:
        # 프롬프트 파일이 없으면 그냥 이어붙여서 리턴 (Fallback)
        return " ".join(gloss_list)

    print(f"🤖 [LLM] 작문 요청 (Gloss->Text): {gloss_list}")

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Input: {str(gloss_list)}"}
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        result_json = json.loads(content)

        # 예상되는 JSON 키: "english_text" 또는 "translated_text" 등
        # 유연하게 문자열 값을 찾아서 반환
        for key, value in result_json.items():
            if isinstance(value, str):
                print(f"✅ [LLM] 작문 완료: \"{value}\"")
                return value
        
        print(f"⚠️ [LLM] 문자열 반환 실패: {result_json}")
        return " ".join(gloss_list)

    except Exception as e:
        print(f"❌ [LLM] API 호출 중 에러 발생: {e}")
        return " ".join(gloss_list)
# 테스트용 실행 블록
if __name__ == "__main__":
    test_res = convert_text_to_gloss("Where is your seat?")
    print("Test Result:", test_res)