# opencv_vis.py
from __future__ import annotations

import json
import os
import sys
from typing import List, Generator, Optional

import cv2
import numpy as np

IMAGE_W, IMAGE_H = 540, 640

POSE_COLOR = (255, 255, 0)
CONNECTION_COLOR = (200, 200, 200)
HAND_COLOR = (0, 255, 0)
FACE_COLOR = (0, 255, 255)

POSE_CONNECTIONS = [
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 12),
    (11, 23), (12, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def _log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def load_keypoint_json(json_path: str) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_img_coord(x: float, y: float, w: int = IMAGE_W, h: int = IMAGE_H) -> tuple[int, int]:
    return int(x * w), int(y * h)


def draw_points(img: np.ndarray, keypoints: list[dict], color, radius: int = 3) -> np.ndarray:
    for kp in keypoints:
        x, y = kp.get("x"), kp.get("y")
        if x is None or y is None:
            continue
        cx, cy = to_img_coord(float(x), float(y))
        cv2.circle(img, (cx, cy), radius, color, -1)
    return img


def draw_skeleton(
    img: np.ndarray,
    keypoints: list[dict],
    connections: list[tuple[int, int]],
    color,
    thickness: int = 2,
) -> np.ndarray:
    for a, b in connections:
        if a >= len(keypoints) or b >= len(keypoints):
            continue
        x1, y1 = keypoints[a].get("x"), keypoints[a].get("y")
        x2, y2 = keypoints[b].get("x"), keypoints[b].get("y")
        if x1 is None or y1 is None or x2 is None or y2 is None:
            continue
        p1 = to_img_coord(float(x1), float(y1))
        p2 = to_img_coord(float(x2), float(y2))
        cv2.line(img, p1, p2, color, thickness)
    return img


def is_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def draw_frame_from_data(frame_data: dict, word: Optional[str] = None) -> np.ndarray:
    img = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)

    pose = frame_data.get("pose", [])
    left_hand = frame_data.get("left_hand", [])
    right_hand = frame_data.get("right_hand", [])
    face = frame_data.get("face", [])

    if pose:
        img = draw_points(img, pose, POSE_COLOR, radius=4)
        img = draw_skeleton(img, pose, POSE_CONNECTIONS, CONNECTION_COLOR, thickness=2)

    if face:
        img = draw_points(img, face, FACE_COLOR, radius=2)

    if left_hand:
        img = draw_points(img, left_hand, HAND_COLOR, radius=4)
        img = draw_skeleton(img, left_hand, HAND_CONNECTIONS, HAND_COLOR, thickness=2)

    if right_hand:
        img = draw_points(img, right_hand, HAND_COLOR, radius=4)
        img = draw_skeleton(img, right_hand, HAND_CONNECTIONS, HAND_COLOR, thickness=2)

    if word is not None and is_ascii(word):
        cv2.putText(img, word, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)

    return img


def iter_frames_for_sign(json_path: str) -> Generator[np.ndarray, None, None]:
    if not os.path.exists(json_path):
        _log(f"[iter_frames_for_sign] 파일이 존재하지 않습니다: {json_path}")
        return

    data = load_keypoint_json(json_path)
    if "data" not in data:
        _log(f"[iter_frames_for_sign] 'data' 키가 없습니다: {json_path}")
        return

    frames = data["data"]
    word = data.get("word", os.path.basename(json_path))

    for frame_data in frames:
        yield draw_frame_from_data(frame_data, word=word)


def iter_frames_for_sentence(
    path_list: List[str],
    gap_frames: int = 0,
) -> Generator[np.ndarray, None, None]:
    gap_img = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)

    for json_path in path_list:
        for img in iter_frames_for_sign(json_path):
            yield img
        for _ in range(gap_frames):
            yield gap_img.copy()


def visualize_keypoints(
    keypoint_path_list: List[str],
    fps: int = 25,
    save_video: bool = True,
    output_path: str = "output_sentence.mp4",
    headless: bool = True,
    *,
    debug_frame_count: int = 0,   # 0이면 debug png 저장 안 함
    verbose: bool = False,
) -> Optional[str]:
    if not keypoint_path_list:
        _log("[opencv_vis] visualize_keypoints: 빈 리스트가 넘어왔습니다.")
        return None

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    display_available = ("DISPLAY" in os.environ) and (not headless)

    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (IMAGE_W, IMAGE_H))
        if not writer.isOpened():
            _log(f"[opencv_vis] VideoWriter open 실패. output_path={output_path}")
            return None

    if not display_available:
        frame_count = 0
        for idx, frame in enumerate(iter_frames_for_sentence(keypoint_path_list)):
            if debug_frame_count > 0 and idx < debug_frame_count:
                debug_path = os.path.join(out_dir, f"debug_frame_{idx}.png")
                cv2.imwrite(debug_path, frame)

            if writer is not None:
                if frame.shape[0] != IMAGE_H or frame.shape[1] != IMAGE_W:
                    frame = cv2.resize(frame, (IMAGE_W, IMAGE_H))
                writer.write(frame)
                frame_count += 1

        if writer is not None:
            writer.release()
            if verbose:
                _log(f"[opencv_vis] saved {frame_count} frames -> {output_path}")

        return output_path

    # (옵션) GUI 모드
    delay = int(1000 / max(1, fps))
    window_name = "KSL Sentence"
    cv2.namedWindow(window_name)

    for frame in iter_frames_for_sentence(keypoint_path_list):
        cv2.imshow(window_name, frame)
        if writer is not None:
            writer.write(frame)
        key = cv2.waitKey(delay)
        if key == 27:
            break

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    return output_path
