import os
import sys

# [설정] MediaPipe/TensorFlow 불필요한 로그 억제
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import torch

# [버전 호환성 체크]
try:
    import google.protobuf
except ImportError:
    pass

import mediapipe as mp


def _log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def normalize_sample(x):
    """
    [데이터 정규화 함수]
    MediaPipe 좌표를 모델이 학습한 분포(중심점 기준)로 맞춥니다.
    """
    if x.shape[-1] % 3 != 0:
        return x

    T, D = x.shape
    x_reshaped = x.reshape(T, -1, 3)

    mask = np.any(x_reshaped != 0, axis=2, keepdims=True)

    # 1. Centering (중심점 맞추기)
    sum_vals = np.sum(x_reshaped, axis=1, keepdims=True)
    count_vals = np.sum(mask, axis=1, keepdims=True)
    count_vals[count_vals == 0] = 1
    mean_vals = sum_vals / count_vals

    x_centered = (x_reshaped - mean_vals) * mask

    # 2. Scaling (크기 조절)
    max_vals = np.max(np.abs(x_centered), axis=(1, 2), keepdims=True)
    max_vals[max_vals == 0] = 1

    x_norm = x_centered / max_vals

    return x_norm.reshape(T, D)


def extract_keypoints_from_video(
    video_path,
    seq_len=407,
    input_size=1599,
    rotate_90=False,
    flip_horizontal=False
):
    """
    영상 -> mediapipe holistic 랜드마크 -> (1, seq_len, input_size) tensor

    - rotate_90: True면 시계방향 90도 회전 (모바일 세로 촬영 대응)
    - flip_horizontal: True면 좌우 반전 (셀카 모드 대응)
    """
    _log(f"🎥 [Feature] start: {video_path}")
    _log(f"   -> options: rotate_90={rotate_90}, flip_horizontal={flip_horizontal}")

    if not os.path.exists(video_path):
        _log(f"⚠️ [Feature] file not found: {video_path}")
        return torch.zeros(1, seq_len, input_size)

    mp_holistic = mp.solutions.holistic
    frames_sequence = []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        _log("❌ [Feature] cannot open video")
        return torch.zeros(1, seq_len, input_size)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    try:
        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:

            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if rotate_90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                if flip_horizontal:
                    frame = cv2.flip(frame, 1)

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False

                results = holistic.process(image)

                # (1) Pose: 상체 23개만 사용
                if results.pose_landmarks:
                    pose_objs = results.pose_landmarks.landmark[:23]
                    pose = np.array([[res.x, res.y, res.z] for res in pose_objs]).flatten()
                else:
                    pose = np.zeros(23 * 3)

                # (2) Face
                if results.face_landmarks:
                    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
                else:
                    face = np.zeros(468 * 3)

                # (3) Left Hand
                if results.left_hand_landmarks:
                    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
                else:
                    lh = np.zeros(21 * 3)

                # (4) Right Hand
                if results.right_hand_landmarks:
                    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
                else:
                    rh = np.zeros(21 * 3)

                frame_features = np.concatenate([pose, face, lh, rh])
                frames_sequence.append(frame_features)
                frame_idx += 1

                if frame_idx % 60 == 0 and total_frames > 0:
                    _log(f"   -> progress: {frame_idx}/{total_frames} frames")

    except Exception as e:
        _log(f"❌ [Feature] exception: {e}")
        return torch.zeros(1, seq_len, input_size)

    finally:
        cap.release()

    _log("   -> done extracting landmarks")

    if not frames_sequence:
        _log("⚠️ [Feature] no landmarks detected; returning zeros")
        return torch.zeros(1, seq_len, input_size)

    frames_array = np.array(frames_sequence)
    frames_array = normalize_sample(frames_array)

    current_len = len(frames_array)
    if current_len < seq_len:
        pad_len = seq_len - current_len
        actual_dim = frames_array.shape[1]
        padding = np.zeros((pad_len, actual_dim))
        frames_array = np.vstack((frames_array, padding))
    else:
        frames_array = frames_array[:seq_len, :]

    # 마지막 차원이 input_size가 아닐 경우 안전 보정
    if frames_array.shape[1] < input_size:
        pad = np.zeros((seq_len, input_size - frames_array.shape[1]))
        frames_array = np.hstack((frames_array, pad))
    elif frames_array.shape[1] > input_size:
        frames_array = frames_array[:, :input_size]

    input_tensor = torch.FloatTensor(frames_array).unsqueeze(0)
    return input_tensor
