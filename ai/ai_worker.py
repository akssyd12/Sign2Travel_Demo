# ai_worker.py
import sys
import json
import os
import uuid

# ---- 절대 stdout 사용 금지! ----
class SafeStdout:
    def write(self, msg):
        sys.stderr.write("[BLOCKED-STDOUT] " + msg)
        sys.stderr.flush()

    def flush(self):
        pass

REAL_STDOUT = sys.__stdout__
sys.stdout = SafeStdout()

AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(AI_BASE_DIR)

from call_llm import convert_gloss_to_text
from final_speech2sign import run_speech2sign
from final_sign2speech import run_sign2speech

VIDEO_DIR = "/home/t25331/v0.5src/videos/generated"


def log(msg: str):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def split_ko_en(text: str):
    if not isinstance(text, str):
        return "", ""
    if "|||" in text:
        ko, en = text.split("|||", 1)
        return ko.strip(), en.strip()
    return text.strip(), text.strip()


def _as_str_list(x):
    """list[str]로 최대한 안전하게 정리"""
    if not isinstance(x, list):
        return []
    out = []
    for v in x:
        if isinstance(v, str):
            s = v.strip()
            if s:
                out.append(s)
    return out


def _merge_unique(seq):
    """순서 유지 중복 제거"""
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _compute_confidence_from_two(raw30, raw60):
    """
    모델 2개의 '합의도' 기반 pseudo-confidence
    """
    s30 = set([x for x in raw30 if x and x != "None"])
    s60 = set([x for x in raw60 if x and x != "None"])
    if not s30 and not s60:
        return 0.0
    if s30 and s60:
        inter = len(s30 & s60)
        uni = len(s30 | s60)
        return round(inter / uni, 4) if uni > 0 else 0.0
    return 0.25


def _pick_text(pipeline_result: dict, candidates: list[str]) -> str:
    """pipeline_result에서 여러 키 후보로 문자열 뽑기"""
    for k in candidates:
        v = pipeline_result.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


# --------------------------
# HANDLERS
# --------------------------
def handle_ping(data):
    return {"success": True, "result": {"status": "PONG"}}


def handle_sign2text(data):
    return {
        "success": True,
        "result": {
            "koreanTokens": ["더미", "토큰"],
            "koreanSentence": "이 엔드포인트는 아직 구현되지 않았습니다.",
            "englishSentence": "This endpoint is not implemented yet.",
            "confidence": 0.0,
        },
    }


def handle_eng2sign(data):
    text = data.get("text")
    input_type = data.get("inputType", "TEXT")

    if input_type == "TEXT" and not text:
        return {"success": False, "errorCode": "NO_TEXT", "message": "text is required"}

    try:
        pipeline = run_speech2sign(text, VIDEO_DIR)

        if not pipeline.get("success"):
            return {
                "success": False,
                "errorCode": "SPEECH2SIGN_PIPELINE_ERROR",
                "message": pipeline.get("message", "speech2sign pipeline failed"),
            }

        gloss_tokens = pipeline["glossTokens"]
        video_filename = pipeline["videoFilename"]
        video_url = f"/videos/generated/{video_filename}"

        raw_text = convert_gloss_to_text(gloss_tokens)
        korean_text, english_text = split_ko_en(raw_text)

        return {
            "success": True,
            "result": {
                "koreanIntermediate": korean_text,
                "glossTokens": gloss_tokens,
                "videoUrl": video_url,
                "englishText": english_text,
            },
        }

    except Exception as e:
        log(f"[ENG2SIGN] Exception: {e}")
        return {"success": False, "errorCode": "EXCEPTION", "message": str(e)}


def handle_signVideo2text(data):
    video_path = data.get("videoPath")

    if not video_path:
        return {"success": False, "errorCode": "NO_VIDEO_PATH", "message": "videoPath is required"}

    if not os.path.exists(video_path):
        log(f"[SIGN_VIDEO2TEXT] File not found: {video_path}")
        return {
            "success": False,
            "errorCode": "VIDEO_NOT_FOUND",
            "message": f"file not found: {video_path}",
        }

    try:
        log(f"[SIGN_VIDEO2TEXT] Start pipeline for {video_path}")

        pipeline_result = run_sign2speech(video_path)
        if not isinstance(pipeline_result, dict):
            return {
                "success": False,
                "errorCode": "BAD_PIPELINE_RESULT",
                "message": "run_sign2speech returned non-dict",
            }

        # ✅ 디버깅: run_sign2speech가 실패를 리턴했는지 로그로 남김
        if pipeline_result.get("success") is False:
            log(f"[SIGN_VIDEO2TEXT] run_sign2speech success=False, message={pipeline_result.get('message')}")

        # (1) gloss sequence: 신버전(final_glosses) + 구버전(glossSequence) 둘 다 지원
        gloss_seq = _as_str_list(pipeline_result.get("final_glosses"))
        if not gloss_seq:
            gloss_seq = _as_str_list(pipeline_result.get("glossSequence"))

        # raw 모델 결과도 있으면 fallback으로 사용
        raw30 = _as_str_list(pipeline_result.get("raw_30fps"))
        raw60 = _as_str_list(pipeline_result.get("raw_60fps"))

        if not gloss_seq:
            combined = [x for x in (raw30 + raw60) if x and x != "None"]
            gloss_seq = _merge_unique(combined)

        if not gloss_seq:
            return {"success": False, "errorCode": "NO_GLOSS", "message": "no gloss predicted from video"}

        # (2) 문장: 다양한 키 호환 처리
        korean_text = _pick_text(pipeline_result, [
            "korean_text",
            "natural_korean",
            "koreanText",
            "koreanSentence",
            "korean_sentence",
            "translated_korean",
        ])
        english_text = _pick_text(pipeline_result, [
            "english_text",
            "natural_english",
            "englishText",
            "englishSentence",
            "english_sentence",
            "translated_english",
        ])

        # 둘 다 비었으면 gloss -> LLM 문장 생성 fallback
        if not korean_text and not english_text:
            raw_text = convert_gloss_to_text(gloss_seq)
            korean_text, english_text = split_ko_en(raw_text)

        # 그래도 비었으면 최소한 한국어는 gloss 나열이라도 채움
        if not korean_text:
            korean_text = " ".join(gloss_seq)
        if not english_text:
            english_text = ""

        # (3) confidence
        conf = pipeline_result.get("confidence", None)
        try:
            confidence = float(conf) if conf is not None else float(_compute_confidence_from_two(raw30, raw60))
        except Exception:
            confidence = float(_compute_confidence_from_two(raw30, raw60))

        return {
            "success": True,
            "result": {
                "koreanTokens": gloss_seq,
                "koreanSentence": korean_text,
                "englishSentence": english_text,
                "confidence": confidence,
            },
        }

    except Exception as e:
        log(f"[SIGN_VIDEO2TEXT] Exception: {e}")
        return {"success": False, "errorCode": "SIGN2SPEECH_PIPELINE_ERROR", "message": str(e)}


handlers = {
    "ping": handle_ping,
    "sign2text": handle_sign2text,
    "eng2sign": handle_eng2sign,
    "signVideo2text": handle_signVideo2text,
}


def main():
    log("AI Worker started.")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("requestId") or str(uuid.uuid4())

            task_type = req.get("type") or req.get("action")
            data = req.get("data") if req.get("data") is not None else req.get("payload", {})
            if data is None:
                data = {}

            handler = handlers.get(task_type)
            if handler is None:
                resp = {
                    "requestId": req_id,
                    "success": False,
                    "errorCode": "UNKNOWN_TASK",
                    "message": f"unknown task: {task_type}",
                }
            else:
                resp = handler(data)
                resp["requestId"] = req_id

        except Exception as e:
            log(f"[MAIN ERROR] {e}")
            resp = {
                "requestId": req_id,
                "success": False,
                "errorCode": "MAIN_EXCEPTION",
                "message": str(e),
            }

        REAL_STDOUT.write(json.dumps(resp, ensure_ascii=False) + "\n")
        REAL_STDOUT.flush()


if __name__ == "__main__":
    main()
