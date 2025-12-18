# llm_helper.py
"""
LLM 호출을 위한 헬퍼 함수
기존 call_llm.py를 수정하지 않고 새로운 기능 추가
"""

import os
import json
from groq import Groq

# ---------------------------------------------------------
# 설정
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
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


def convert_gloss_to_text_dict(gloss_list: list) -> dict:
    """
    수어 글로스 리스트 -> 자연스러운 한국어 문장 및 영어 문장 (딕셔너리 형태)
    
    Args:
        gloss_list: 수어 글로스 단어 리스트 (예: ["화장실", "어디"])
    
    Returns:
        dict: {
            "korean": str,           # 자연스러운 한국어 문장
            "english": str,          # 자연스러운 영어 문장
            "sentence_type": str     # "Question" | "Request" | "Statement"
        }
    """
    if not client:
        print("❌ [Error] Groq API Key가 설정되지 않았습니다.")
        fallback = " ".join(gloss_list)
        return {
            "korean": fallback,
            "english": fallback,
            "sentence_type": "Statement"
        }

    system_prompt = read_file(PROMPT_KSL2ENG)
    if not system_prompt:
        fallback = " ".join(gloss_list)
        return {
            "korean": fallback,
            "english": fallback,
            "sentence_type": "Statement"
        }

    print(f"🤖 [LLM] 작문 요청 (Gloss->Text Dict): {gloss_list}")

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Input: {json.dumps(gloss_list, ensure_ascii=False)}"}
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        result_json = json.loads(content)

        # 프롬프트에 따라 "natural_korean"과 "natural_english" 키 사용
        korean_text = result_json.get("natural_korean", "")
        english_text = result_json.get("natural_english", "")
        sentence_type = result_json.get("sentence_type", "Statement")
        
        # 키를 찾지 못한 경우 유연하게 처리
        if not korean_text or not english_text:
            for key, value in result_json.items():
                if isinstance(value, str) and not korean_text:
                    korean_text = value
                elif isinstance(value, str) and not english_text:
                    english_text = value
        
        # Fallback
        if not korean_text:
            korean_text = " ".join(gloss_list)
        if not english_text:
            english_text = " ".join(gloss_list)
        
        print(f"✅ [LLM] 작문 완료:")
        print(f"   한국어: \"{korean_text}\"")
        print(f"   영어: \"{english_text}\"")
        print(f"   문장 유형: {sentence_type}")
        
        return {
            "korean": korean_text,
            "english": english_text,
            "sentence_type": sentence_type
        }

    except Exception as e:
        print(f"❌ [LLM] API 호출 중 에러 발생: {e}")
        fallback = " ".join(gloss_list)
        return {
            "korean": fallback,
            "english": fallback,
            "sentence_type": "Statement"
        }


if __name__ == "__main__":
    # 테스트
    test_gloss = ["화장실", "어디"]
    result = convert_gloss_to_text_dict(test_gloss)
    print("\n결과:")
    print(json.dumps(result, ensure_ascii=False, indent=2))

