# sign2text_handler.py
"""
JSON 키포인트 데이터를 받아서 수어를 인식하고 문장으로 변환하는 핸들러
기존 ai_worker.py의 handle_sign2text를 대체하는 새로운 구현
"""

import os
import sys
import json
from typing import Dict, List

# 절대 경로 설정
AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(AI_BASE_DIR)

from realtime_sign_recognition import predict_from_keypoints_json
from llm_helper import convert_gloss_to_text_dict


def handle_sign2text_from_json(keypoints_json: dict) -> Dict:
    """
    JSON 형태의 키포인트 데이터를 받아서 수어를 인식하고 문장으로 변환
    
    Args:
        keypoints_json: {
            "data": [
                {
                    "frame_index": 0,
                    "pose": [{"x": 0.1, "y": 0.2, "z": 0.3}, ...],
                    "face": [{"x": 0.1, "y": 0.2, "z": 0.3}, ...],
                    "left_hand": [{"x": 0.1, "y": 0.2, "z": 0.3}, ...],
                    "right_hand": [{"x": 0.1, "y": 0.2, "z": 0.3}, ...]
                },
                ...
            ]
        }
    
    Returns:
        {
            "success": bool,
            "result": {
                "koreanTokens": List[str],      # 인식된 글로스 단어 리스트
                "koreanSentence": str,          # 자연스러운 한국어 문장
                "englishSentence": str,         # 자연스러운 영어 문장
                "confidence": float,            # 인식 신뢰도
                "sentenceType": str             # "Question" | "Request" | "Statement"
            },
            "errorCode": str (optional),
            "message": str (optional)
        }
    """
    try:
        # 1. 키포인트로부터 단어 예측
        prediction_result = predict_from_keypoints_json(keypoints_json)
        
        gloss_sequence = prediction_result.get("glossSequence", [])
        confidence = prediction_result.get("confidence", 0.0)
        
        if not gloss_sequence:
            return {
                "success": False,
                "errorCode": "NO_RECOGNITION",
                "message": f"수어를 인식할 수 없습니다. (신뢰도: {confidence:.2%})"
            }
        
        print(f"[SIGN2TEXT] 인식된 단어: {gloss_sequence}, 신뢰도: {confidence:.2%}")
        
        # 2. 글로스 리스트를 자연스러운 문장으로 변환
        text_result = convert_gloss_to_text_dict(gloss_sequence)
        
        korean_sentence = text_result.get("korean", "")
        english_sentence = text_result.get("english", "")
        sentence_type = text_result.get("sentence_type", "Statement")
        
        return {
            "success": True,
            "result": {
                "koreanTokens": gloss_sequence,
                "koreanSentence": korean_sentence,
                "englishSentence": english_sentence,
                "confidence": float(confidence),
                "sentenceType": sentence_type
            }
        }
        
    except Exception as e:
        print(f"[SIGN2TEXT] 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "errorCode": "EXCEPTION",
            "message": str(e)
        }


def handle_sign2text_from_json_file(json_file_path: str) -> Dict:
    """
    JSON 파일 경로를 받아서 처리하는 래퍼 함수
    
    Args:
        json_file_path: 키포인트 JSON 파일 경로
    
    Returns:
        handle_sign2text_from_json과 동일한 형식의 결과
    """
    if not os.path.exists(json_file_path):
        return {
            "success": False,
            "errorCode": "FILE_NOT_FOUND",
            "message": f"파일을 찾을 수 없습니다: {json_file_path}"
        }
    
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            keypoints_json = json.load(f)
        
        return handle_sign2text_from_json(keypoints_json)
        
    except json.JSONDecodeError as e:
        return {
            "success": False,
            "errorCode": "INVALID_JSON",
            "message": f"JSON 파싱 오류: {e}"
        }
    except Exception as e:
        return {
            "success": False,
            "errorCode": "EXCEPTION",
            "message": str(e)
        }


if __name__ == "__main__":
    # 테스트 코드
    import sys
    
    if len(sys.argv) > 1:
        json_path = sys.argv[1]
        print(f"📂 JSON 파일 처리: {json_path}")
        result = handle_sign2text_from_json_file(json_path)
        print("\n" + "="*50)
        print("결과:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("사용법: python sign2text_handler.py <keypoints_json_file_path>")
        print("\n예시:")
        print("  python sign2text_handler.py ./aidata/keypoints/화장실.json")

