import os
from call_llm import convert_text_to_gloss
from search_db import find_best_match
from opencv_vis import visualize_keypoints

VIDEO_DIR = "/home/t25331/v0.5src/videos/generated"

def main():
    text = "Where is the police office?"

    print(f"[TEST] input text = {text}")

    # 1) 영어 → 글로스
    gloss_tokens = convert_text_to_gloss(text)
    print("[TEST] gloss tokens:", gloss_tokens)

    if not gloss_tokens:
        print("[TEST] gloss 변환 실패")
        return

    # 2) 글로스 → keypoint path
    keypoint_paths = []
    for g in gloss_tokens:
        res = find_best_match(g)
        if res and res.get("keypoint_path"):
            print(f"  - '{g}' -> {res['matched_gloss']} / {res['keypoint_path']}")
            keypoint_paths.append(res["keypoint_path"])
        else:
            print(f"  - '{g}' 매칭 실패")

    if not keypoint_paths:
        print("[TEST] keypoint path를 하나도 못 찾음")
        return

    # 3) 영상 생성
    os.makedirs(VIDEO_DIR, exist_ok=True)
    output_path = os.path.join(VIDEO_DIR, "test_local_eng2sign.mp4")

    print("[TEST] 영상 생성 시작:", output_path)
    visualize_keypoints(
        keypoint_paths,
        fps=45,
        save_video=True,
        output_path=output_path,
        headless=True,
    )
    print("[TEST] 완료")

if __name__ == "__main__":
    main()
