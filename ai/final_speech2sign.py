# final_speech2sign.py
"""
ENG Text -> Gloss -> (DB search) Keypoint JSON paths -> OpenCV render mp4

요구사항:
- 텍스트를 코드 내부에 하드코딩하지 않는다.
- ai_worker.py가 run_speech2sign(text, output_dir)로 호출하면
  mp4를 output_dir(/home/t25331/v0.5src/videos/generated)에 저장하고
  파일명(videoFilename) + glossTokens 등을 dict로 반환한다.
"""

from __future__ import annotations

import os
import sys
import uuid
from typing import Any, Dict, List, Tuple

# 모듈 import 문제 방지
AI_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(AI_BASE_DIR)

from call_llm import convert_text_to_gloss
from search_db import find_best_match
from opencv_vis import visualize_keypoints


def _log(msg: str) -> None:
    # ai_worker가 stdout(JSON)을 쓰므로, 로깅은 stderr만
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def _safe_str(x: Any) -> str:
    return x if isinstance(x, str) else ""


def _resolve_path(path: str) -> str:
    """DB에 상대경로가 들어있을 수도 있어서 AI_BASE_DIR 기준으로 보정"""
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(AI_BASE_DIR, path)


def build_keypoint_path_list(gloss_tokens: List[str]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    gloss 토큰 리스트 -> keypoint json 경로 리스트 + 매칭 메타
    search_db.find_best_match() 반환(dict) 기준으로 파싱
    """
    keypoint_paths: List[str] = []
    match_meta: List[Dict[str, Any]] = []

    for gloss in gloss_tokens:
        g = _safe_str(gloss).strip()
        if not g:
            continue

        result = find_best_match(g)  # dict or None
        if not result or not result.get("keypoint_path"):
            match_meta.append({
                "inputGloss": g,
                "matchedGloss": None,
                "similarity": None,
                "keypointPath": None,
                "status": "NO_MATCH",
            })
            continue

        kp = _resolve_path(_safe_str(result.get("keypoint_path")).strip())
        mg = result.get("matched_gloss")
        sim = result.get("similarity_score")

        if kp and os.path.exists(kp):
            keypoint_paths.append(kp)
            match_meta.append({
                "inputGloss": g,
                "matchedGloss": mg,
                "similarity": float(sim) if sim is not None else None,
                "keypointPath": kp,
                "status": "OK",
            })
        else:
            match_meta.append({
                "inputGloss": g,
                "matchedGloss": mg,
                "similarity": float(sim) if sim is not None else None,
                "keypointPath": kp,
                "status": "FILE_NOT_FOUND",
            })

    return keypoint_paths, match_meta


def run_speech2sign(
    input_text: str,
    output_dir: str,
    *,
    fps: int = 45,
    headless: bool = True,
) -> Dict[str, Any]:
    """
    ai_worker.py에서 호출하는 엔트리포인트

    Returns:
      {
        "success": True/False,
        "message": "...",
        "glossTokens": [...],
        "videoFilename": "...mp4",
        "videoPath": "/abs/path/...mp4",
        "matchMeta": [...],
      }
    """
    text = _safe_str(input_text).strip()
    if not text:
        return {"success": False, "message": "input_text is empty"}
    if not output_dir:
        return {"success": False, "message": "output_dir is required"}

    os.makedirs(output_dir, exist_ok=True)
    _log(f"[speech2sign] start. text='{text[:120]}'")

    # 1) LLM: text -> gloss list
    gloss_list = convert_text_to_gloss(text)  # call_llm.py 기준 list, 실패시 []
    if not gloss_list:
        return {"success": False, "message": "convert_text_to_gloss returned empty list"}

    gloss_tokens = [str(t).strip() for t in gloss_list if str(t).strip()]
    if not gloss_tokens:
        return {"success": False, "message": "glossTokens empty after normalization"}

    _log(f"[speech2sign] glossTokens={gloss_tokens}")

    # 2) DB 검색
    keypoint_paths, match_meta = build_keypoint_path_list(gloss_tokens)
    if not keypoint_paths:
        return {
            "success": False,
            "message": "no valid keypoint paths (all missing or no matches)",
            "glossTokens": gloss_tokens,
            "matchMeta": match_meta,
        }

    # 3) mp4 생성
    video_filename = f"generated_{uuid.uuid4().hex}.mp4"
    video_path = os.path.join(output_dir, video_filename)

    _log(f"[speech2sign] render mp4 -> {video_path}")
    out_path = visualize_keypoints(
        keypoint_paths,
        fps=fps,
        save_video=True,
        output_path=video_path,
        headless=headless,
        debug_frame_count=0,  # 서버에 debug png 남기지 않음
        verbose=False,
    )

    if not out_path or not os.path.exists(out_path):
        return {
            "success": False,
            "message": "video rendering failed (output file not found)",
            "glossTokens": gloss_tokens,
            "matchMeta": match_meta,
        }

    _log(f"[speech2sign] done. saved={out_path}")

    return {
        "success": True,
        "message": "ok",
        "glossTokens": gloss_tokens,
        "videoFilename": os.path.basename(out_path),
        "videoPath": out_path,
        "matchMeta": match_meta,
    }


# 로컬 테스트용
if __name__ == "__main__":
    if len(sys.argv) < 2:
        _log("Usage: python final_speech2sign.py \"Your sentence\"")
        sys.exit(1)

    test_text = " ".join(sys.argv[1:])
    out = run_speech2sign(test_text, "/home/t25331/v0.5src/videos/generated")
    print(out)
