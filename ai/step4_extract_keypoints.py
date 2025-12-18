# step4_extract_keypoints.py
import argparse
import cv2
import mediapipe as mp
import json
import os

mp_holistic = mp.solutions.holistic

HAND_LM = 21
FACE_LM = 468
POSE_LM_UPPER = 23  # 0~22까지만 저장(하체 제거)

def rotate_frame(frame, rotate_deg: int):
    if rotate_deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate_deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame  # 0

def lm_list_to_dicts(landmarks, with_visibility=False, limit=None):
    if landmarks is None:
        return None
    out = []
    for i, lm in enumerate(landmarks.landmark):
        if limit is not None and i >= limit:
            break
        d = {"x": round(lm.x, 4), "y": round(lm.y, 4), "z": round(lm.z, 4)}
        if with_visibility:
            d["visibility"] = round(getattr(lm, "visibility", 0.0), 4)
        out.append(d)
    return out

def extract_keypoints_from_video(
    video_path: str,
    rotate_deg: int,
    keep_all_frames: bool,
    save_debug_frame: bool,
    det_conf: float,
    trk_conf: float,
    model_complexity: int,
):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames_data = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=model_complexity,
        min_detection_confidence=det_conf,
        min_tracking_confidence=trk_conf,
    ) as holistic:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = rotate_frame(frame, rotate_deg)

            if save_debug_frame and frame_idx == 0:
                cv2.imwrite("debug_frame.jpg", frame)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)

            frame_info = {"frame_index": frame_idx}

            # Face (optional)
            if results.face_landmarks:
                frame_info["face"] = lm_list_to_dicts(results.face_landmarks, with_visibility=False, limit=FACE_LM)

            # Pose: 상체만 (0~22). visibility 포함(없으면 0)
            if results.pose_landmarks:
                frame_info["pose"] = lm_list_to_dicts(results.pose_landmarks, with_visibility=True, limit=POSE_LM_UPPER)

            # Hands
            if results.left_hand_landmarks:
                frame_info["left_hand"] = lm_list_to_dicts(results.left_hand_landmarks, with_visibility=False, limit=HAND_LM)
            if results.right_hand_landmarks:
                frame_info["right_hand"] = lm_list_to_dicts(results.right_hand_landmarks, with_visibility=False, limit=HAND_LM)

            if keep_all_frames:
                # 랜드마크가 하나도 없어도 저장 (시간축 보존)
                frames_data.append(frame_info)
            else:
                # 기존 방식: pose/hand 중 하나라도 있으면 저장
                if ("pose" in frame_info) or ("left_hand" in frame_info) or ("right_hand" in frame_info):
                    frames_data.append(frame_info)

            frame_idx += 1

    cap.release()

    meta = {
        "input_video_path": video_path,
        "rotate_deg": rotate_deg,
        "fps": fps,
        "orig_size": [w, h],
        "frames_total_read": frame_idx,
        "frames_saved": len(frames_data),
        "keep_all_frames": keep_all_frames,
    }

    return meta, frames_data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_mp4", type=str, required=True)
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument("--keep_all_frames", action="store_true", help="랜드마크가 없어도 프레임 저장(시간축 보존)")
    ap.add_argument("--save_debug_frame", action="store_true", help="첫 프레임을 debug_frame.jpg로 저장")
    ap.add_argument("--det_conf", type=float, default=0.5)
    ap.add_argument("--trk_conf", type=float, default=0.5)
    ap.add_argument("--model_complexity", type=int, default=1, choices=[0,1,2])
    args = ap.parse_args()

    meta, frames = extract_keypoints_from_video(
        video_path=args.input_mp4,
        rotate_deg=args.rotate,
        keep_all_frames=args.keep_all_frames,
        save_debug_frame=args.save_debug_frame,
        det_conf=args.det_conf,
        trk_conf=args.trk_conf,
        model_complexity=args.model_complexity,
    )

    out = {"meta": meta, "data": frames}

    out_dir = os.path.dirname(args.output_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("✅ Done")
    print(f"- Input : {args.input_mp4}")
    print(f"- Output: {args.output_json}")
    print(f"- Meta  : {meta}")
    if args.save_debug_frame:
        print("- Wrote : debug_frame.jpg (check orientation)")

if __name__ == "__main__":
    main()
