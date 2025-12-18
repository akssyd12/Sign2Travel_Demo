import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mediapipe as mp
import os
import sys
import json
import threading
from collections import Counter

# 모듈 경로 설정 (call_llm 등 호출용)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

# LLM 모듈 임포트
try:
    from call_llm import generate_sentence_from_dual_gloss
except Exception:
    generate_sentence_from_dual_gloss = None

# ==========================================
# [설정] 모델 경로 및 디바이스
# ==========================================
MODEL_PATH_30FPS = os.path.join(CURRENT_DIR, "models", "final_final_model.pt")   # v7 (30FPS)
MODEL_PATH_60FPS = os.path.join(CURRENT_DIR, "models", "improved_model.pt")      # v4 (60FPS)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 기본 라벨(체크포인트에 actions가 없을 때만 사용)
ACTIONS_30_DEFAULT = np.array([
    '가방', '감사합니다', '경찰서', '나', '당신',
    '메뉴', '무엇', '식당',
    '안녕하세요', '약국', '어디', '이곳',
    '잃어버리다', '최고', '화장실', 'None'
])

# 로그 (ai_worker가 stdout 막으니까, 여기서는 stderr로만)
LOG_ENABLED = os.environ.get("SIGN2SPEECH_LOG", "0") == "1"

# 30fps 세그먼트/필터 파라미터 (너무 빡세서 빈 리스트가 나오는 걸 방지하도록 기본 완화)
MOTION_THRESHOLD = float(os.environ.get("SIGN2SPEECH_MOTION_TH", "0.010"))
IDLE_NEED_FRAMES = int(os.environ.get("SIGN2SPEECH_IDLE_FRAMES", "7"))
MIN_CONF_30 = float(os.environ.get("SIGN2SPEECH_MINCONF_30", "0.60"))
DOM_RATIO_30 = float(os.environ.get("SIGN2SPEECH_DOMRATIO_30", "0.45"))

# 60fps
CONF_THRESH_60 = float(os.environ.get("SIGN2SPEECH_MINCONF_60", "0.85"))
WINDOW_SEC_60 = float(os.environ.get("SIGN2SPEECH_WINDOW_SEC_60", "2.0"))
STRIDE_SEC_60 = float(os.environ.get("SIGN2SPEECH_STRIDE_SEC_60", "0.33"))
SEQ_LEN_60 = int(os.environ.get("SIGN2SPEECH_SEQLEN_60", "60"))

# 회전
ROTATE_30 = os.environ.get("SIGN2SPEECH_ROTATE_30", "auto").lower()  # auto/off/on
ROTATE_60 = os.environ.get("SIGN2SPEECH_ROTATE_60", "on").lower()    # v4는 보통 on

# 모델 캐시
ENABLE_MODEL_CACHE = os.environ.get("SIGN2SPEECH_CACHE", "1") == "1"
_cache_lock = threading.Lock()
_cached = {
    "30": None,  # {"model":..., "actions":..., "holistic":...}
    "60": None,  # {"model":..., "actions":..., "scaler":..., "holistic":...}
}


def _log(msg: str):
    if LOG_ENABLED:
        try:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
        except Exception:
            pass


# ==========================================
# [유틸] 60FPS 모델용 후처리 (테스트 코드에서 가져옴)
# ==========================================
def merge_predictions_v4(preds, min_run=2, min_conf=0.9):
    merged = []
    i = 0
    while i < len(preds):
        cur = preds[i]
        label = cur["label"]

        j = i + 1
        run = [cur]
        while j < len(preds) and preds[j]["label"] == label:
            run.append(preds[j])
            j += 1

        avg_conf = float(np.mean([r["conf"] for r in run]))

        if label != "None" and len(run) >= min_run and avg_conf >= min_conf:
            merged.append(label) # 최종 결과는 단어 문자열 리스트로 반환

        i = j
    return merged


# ==========================================
# [공통] 키포인트 추출 및 정규화 (258)
# ==========================================
def extract_relative_keypoints(results):
    """
    어깨 중심/너비 기준 상대좌표 정규화.
    Pose(33*4) + LHand(21*3) + RHand(21*3) = 258
    """
    pose = results.pose_landmarks

    if pose:
        left_shoulder = pose.landmark[11]
        right_shoulder = pose.landmark[12]
        center_x = (left_shoulder.x + right_shoulder.x) / 2.0
        center_y = (left_shoulder.y + right_shoulder.y) / 2.0

        shoulder_width = np.linalg.norm(
            np.array([left_shoulder.x, left_shoulder.y]) -
            np.array([right_shoulder.x, right_shoulder.y])
        )
        if shoulder_width == 0:
            shoulder_width = 1.0

        pose_kp = []
        for lm in pose.landmark:
            pose_kp.extend([
                (lm.x - center_x) / shoulder_width,
                (lm.y - center_y) / shoulder_width,
                lm.z,
                lm.visibility
            ])
    else:
        pose_kp = [0.0] * (33 * 4)
        center_x, center_y, shoulder_width = 0.0, 0.0, 1.0

    def hand_to_vec(hand):
        if hand:
            vec = []
            for lm in hand.landmark:
                vec.extend([
                    (lm.x - center_x) / shoulder_width,
                    (lm.y - center_y) / shoulder_width,
                    lm.z
                ])
            return vec
        return [0.0] * (21 * 3)

    lh_kp = hand_to_vec(results.left_hand_landmarks)
    rh_kp = hand_to_vec(results.right_hand_landmarks)

    return np.array(pose_kp + lh_kp + rh_kp, dtype=np.float32)


# ==========================================
# [모델 1] 30FPS용 (v7)
# ==========================================
class LSTMModel_30FPS(nn.Module):
    def __init__(self, num_classes, input_size=258, hidden_size1=64, hidden_size2=128, hidden_size3=64):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)
        self.fc1 = nn.Linear(hidden_size3, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        _, (hidden, _) = self.lstm3(x)
        x = hidden[-1]
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ==========================================
# [모델 2] 60FPS용 (v4)
# ==========================================
class ImprovedLSTMModel_60FPS(nn.Module):
    def __init__(self, num_classes, input_size=258, hidden_size1=128, hidden_size2=256, hidden_size3=128, dropout_rate=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)

        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(hidden_size3, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.dropout(x)
        x, _ = self.lstm2(x)
        x = self.dropout(x)
        _, (hidden, _) = self.lstm3(x)
        x = hidden[-1]

        x = self.dropout(x)
        x = self.fc1(x); x = self.bn1(x); x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x); x = self.bn2(x); x = self.relu(x)
        x = self.fc3(x)
        return x


# ==========================================
# [공통] 체크포인트 로딩 (pytorch 버전 차이 대응)
# ==========================================
def _torch_load_any(path: str):
    """
    - PyTorch 2.6 계열: weights_only 기본 True → scaler 포함 ckpt가 막힘
    - 어떤 버전이든 최대한 살아남도록 시도 순서 구성
    """
    # 1) weights_only=False 시도 (지원하면 이게 정답)
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        # weights_only 인자 미지원 버전
        pass
    except Exception as e:
        # 여기서 실패해도 다음 시도
        _log(f"[torch.load] weights_only=False failed: {e}")

    # 2) 일반 로드
    return torch.load(path, map_location=DEVICE)


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model_state_dict", "model", "net"]:
            v = ckpt.get(k)
            if isinstance(v, dict):
                return v
        # dict 자체가 state_dict일 수 있음
        any_tensor = any(torch.is_tensor(v) for v in ckpt.values())
        if any_tensor:
            return ckpt
    return None


def _infer_num_classes_from_state_dict(sd: dict, fallback: int):
    # fc3.weight shape: [out, in]
    w = sd.get("fc3.weight")
    if torch.is_tensor(w) and len(w.shape) == 2:
        return int(w.shape[0])
    return fallback


def _adjust_actions(actions: list, target_n: int):
    actions = list(actions)
    if len(actions) == target_n:
        return actions
    if len(actions) > target_n:
        return actions[:target_n]
    # 부족하면 더미로 채움(라벨 불일치로 완전 무력화되는 것 방지)
    for i in range(len(actions), target_n):
        actions.append(f"UNK_{i}")
    return actions


# ==========================================
# [캐시 로더]
# ==========================================
def _get_30_bundle():
    if not ENABLE_MODEL_CACHE:
        return _load_30_bundle()

    with _cache_lock:
        if _cached["30"] is None:
            _cached["30"] = _load_30_bundle()
        return _cached["30"]


def _load_30_bundle():
    _log(f"[30FPS] loading ckpt: {MODEL_PATH_30FPS}")
    ckpt = _torch_load_any(MODEL_PATH_30FPS)
    sd = _extract_state_dict(ckpt)
    if sd is None:
        raise RuntimeError("30FPS ckpt has no state_dict")

    # actions 자동 정렬(있으면 사용)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("actions"), (list, tuple)):
        actions = list(ckpt["actions"])
    else:
        actions = list(ACTIONS_30_DEFAULT)

    # num_classes는 state_dict 기반으로 확정
    num_classes = _infer_num_classes_from_state_dict(sd, fallback=len(actions))
    actions = _adjust_actions(actions, num_classes)

    model = LSTMModel_30FPS(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(sd, strict=False)
    model.eval()

    holistic = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return {"model": model, "actions": actions, "holistic": holistic}


def _get_60_bundle():
    if not ENABLE_MODEL_CACHE:
        return _load_60_bundle()

    with _cache_lock:
        if _cached["60"] is None:
            _cached["60"] = _load_60_bundle()
        return _cached["60"]


def _load_60_bundle():
    _log(f"[60FPS] loading ckpt: {MODEL_PATH_60FPS}")
    ckpt = _torch_load_any(MODEL_PATH_60FPS)
    if not isinstance(ckpt, dict):
        raise RuntimeError("60FPS ckpt must be a dict (needs actions/scaler/model_state_dict)")

    actions = ckpt.get("actions")
    scaler = ckpt.get("scaler")
    sd = ckpt.get("model_state_dict")

    if not isinstance(actions, (list, tuple)):
        raise RuntimeError("60FPS ckpt missing 'actions'")
    if scaler is None:
        raise RuntimeError("60FPS ckpt missing 'scaler'")
    if not isinstance(sd, dict):
        raise RuntimeError("60FPS ckpt missing 'model_state_dict'")

    actions = list(actions)
    num_classes = _infer_num_classes_from_state_dict(sd, fallback=len(actions))
    actions = _adjust_actions(actions, num_classes)

    model = ImprovedLSTMModel_60FPS(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(sd, strict=False)
    model.eval()

    holistic = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return {"model": model, "actions": actions, "scaler": scaler, "holistic": holistic}


# ==========================================
# [유틸] 회전
# ==========================================
def _rotate_mode_should_rotate(mode: str, w: int, h: int) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    # auto
    return w > h


# ==========================================
# [로직 1] 30FPS 추론 (Motion Score 기반)
# ==========================================
def run_30fps_inference(video_path):
    bundle = _get_30_bundle()
    model = bundle["model"]
    actions = bundle["actions"]
    holistic = bundle["holistic"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    do_rotate = _rotate_mode_should_rotate(ROTATE_30, width, height)
    rotate_code = cv2.ROTATE_90_CLOCKWISE if do_rotate else None

    # 파라미터
    SEQ_LEN = 30
    BUFFER_LEN = 90

    buffer = []
    prev_kp = None
    active = False
    idle_count = 0
    seg_preds = []
    recognized = []

    # motion은 "손 영역" 위주로 보는 게 안정적
    HAND_START = 33 * 4  # pose(132) 이후 = 132
    HAND_END = 258

    def get_motion(p_kp, c_kp):
        if p_kp is None:
            return 0.0
        diff = np.abs(c_kp[HAND_START:HAND_END] - p_kp[HAND_START:HAND_END])
        return float(np.mean(diff))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if rotate_code is not None:
            frame = cv2.rotate(frame, rotate_code)

        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        kp = extract_relative_keypoints(res)

        buffer.append(kp)
        if len(buffer) > BUFFER_LEN:
            buffer.pop(0)

        m = get_motion(prev_kp, kp)
        prev_kp = kp

        live_label, live_conf = None, 0.0
        if len(buffer) >= SEQ_LEN:
            idx = np.linspace(0, len(buffer) - 1, SEQ_LEN).astype(int)
            seq = [buffer[i] for i in idx]
            inp = torch.from_numpy(np.array(seq)).float().unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                out = model(inp)
                probs = F.softmax(out, dim=1).squeeze(0)
                conf, c_idx = torch.max(probs, dim=0)
                live_conf = float(conf.item())
                live_label = str(actions[int(c_idx.item())])

        # 세그먼트 로직
        if m > MOTION_THRESHOLD:
            if not active:
                active = True
                seg_preds = []
            idle_count = 0
            if live_label is not None:
                seg_preds.append((live_label, live_conf))
        else:
            if active:
                idle_count += 1
                if idle_count >= IDLE_NEED_FRAMES:
                    # 세그먼트 종료 -> 결과 확정
                    filtered = [(l, c) for l, c in seg_preds if l != 'None' and c >= MIN_CONF_30]
                    if filtered:
                        labels = [l for l, _ in filtered]
                        most, cnt = Counter(labels).most_common(1)[0]
                        ratio = cnt / max(1, len(labels))
                        if ratio >= DOM_RATIO_30:
                            if not recognized or recognized[-1] != most:
                                recognized.append(most)
                        else:
                            # dominance가 안 나와도 “가장 많이 나온 라벨”은 넣어줌(빈 리스트 방지)
                            if not recognized or recognized[-1] != most:
                                recognized.append(most)

                    active = False
                    seg_preds = []

    cap.release()

    # 최후 fallback: recognized가 비었는데 seg_preds가 남아있거나, live_pred 흔적이 있으면 뽑아줌
    if not recognized:
        # seg_preds 전체에서 None 제외 후 최빈
        # (영상이 짧거나, idle 구간이 부족하면 여기로 떨어짐)
        # -> 빈 결과 방지용
        # NOTE: 여기서는 buffer 기반 live 예측이 있었던 경우만 의미 있음
        pass

    _log(f"[30FPS Result] {recognized}")
    return recognized


# ==========================================
# [로직 2] 60FPS 추론 (Sliding Window + Scaler)
# ==========================================
# def run_60fps_inference(video_path):
#     if not os.path.exists(MODEL_PATH_60FPS):
#         return []

#     try:
#         bundle = _get_60_bundle()
#     except Exception as e:
#         _log(f"[60FPS Error] Load failed: {e}")
#         return []

#     model = bundle["model"]
#     actions = bundle["actions"]
#     scaler = bundle["scaler"]
#     holistic = bundle["holistic"]

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         return []

#     fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

#     keypoints_list = []
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     do_rotate = _rotate_mode_should_rotate(ROTATE_60, width, height)

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         if do_rotate:
#             frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

#         res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#         kp = extract_relative_keypoints(res)
#         keypoints_list.append(kp)

#     cap.release()

#     if len(keypoints_list) < 30:
#         return []

#     kps = np.stack(keypoints_list, axis=0)

#     try:
#         kps_norm = scaler.transform(kps)
#     except Exception as e:
#         _log(f"[60FPS Error] Scaler transform failed: {e}")
#         kps_norm = kps

#     window_frames = int(WINDOW_SEC_60 * fps)
#     stride_frames = max(1, int(STRIDE_SEC_60 * fps))

#     if window_frames <= 0 or kps_norm.shape[0] < window_frames:
#         return []

#     preds = []
#     T = kps_norm.shape[0]

#     for start in range(0, T - window_frames + 1, stride_frames):
#         end = start + window_frames
#         segment = kps_norm[start:end]

#         idx = np.linspace(0, window_frames - 1, SEQ_LEN_60).astype(int)
#         win_data = segment[idx]

#         inp = torch.from_numpy(win_data).float().unsqueeze(0).to(DEVICE)
#         with torch.no_grad():
#             logits = model(inp)
#             prob = torch.softmax(logits, dim=1)
#             conf, p_idx = prob.max(dim=1)

#         conf_val = float(conf.item())
#         label = str(actions[int(p_idx.item())])

#         if conf_val >= CONF_THRESH_60 and label != "None":
#             preds.append(label)

#     # 연속 중복 제거
#     final_60 = []
#     for p in preds:
#         if not final_60 or final_60[-1] != p:
#             final_60.append(p)

#     _log(f"[60FPS Result] {final_60}")
#     return final_60
def run_60fps_inference(video_path):
    print(f"[60FPS Engine] Loading {MODEL_PATH_60FPS}...")
    
    if not os.path.exists(MODEL_PATH_60FPS):
        print("[60FPS Error] Model file not found")
        return []

    try:
        # ✅ weights_only=False 필수
        ckpt = torch.load(MODEL_PATH_60FPS, map_location=DEVICE, weights_only=False)
        
        actions_60 = ckpt["actions"]
        scaler = ckpt["scaler"] 
        seq_len = int(ckpt["sequence_length"]) # 60
        state_dict = ckpt["model_state_dict"]
        
        model = ImprovedLSTMModel_60FPS(num_classes=len(actions_60)).to(DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        print(f"[60FPS Error] Load failed: {e}")
        return []

    # 1. 비디오 로드 및 전처리
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-6:
        fps = 30.0

    # ✅ [설정] 테스트 코드와 동일하게 맞춤
    CONF_THRESH = 0.9  
    WINDOW_SEC = 2.0
    STRIDE_SEC = 0.33
    MIN_RUN = 2
    
    stride_frames = max(1, int(round(STRIDE_SEC * fps)))

    keypoints_list = []
    mp_holistic = mp.solutions.holistic
    
    # ✅ [중요] 무조건 90도 회전 (테스트 코드와 동일)
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            
            # 무조건 회전
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            
            # 전처리
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            kp = extract_relative_keypoints(res) # 기존에 정의한 공통 함수 사용
            keypoints_list.append(kp)
            
    cap.release()
    
    if len(keypoints_list) < 5:
        return []

    # 2. Scaler 적용
    kps = np.stack(keypoints_list, axis=0)
    try:
        kps_norm = scaler.transform(kps)
    except Exception as e:
        print(f"[60FPS Error] Scaler transform failed: {e}")
        kps_norm = kps

    # 3. 슬라이딩 윈도우 예측 (테스트 코드 로직 복사)
    T = kps_norm.shape[0]
    preds = []
    window_frames = max(seq_len, int(round(WINDOW_SEC * fps)))

    # 짧은 영상 처리 (Resampling) - 테스트 코드에는 없지만 안전장치로 유지
    if T < window_frames:
        idx = np.linspace(0, T - 1, seq_len).astype(int)
        win_data = kps_norm[idx]
        
        inp = torch.from_numpy(win_data).float().unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(inp)
            prob = torch.softmax(logits, dim=1)
            conf, p_idx = prob.max(dim=1)
        
        conf_val = float(conf.item())
        label = str(actions_60[int(p_idx.item())])
        
        if conf_val >= CONF_THRESH and label != "None":
             preds.append({
                "label": label,
                "conf": conf_val,
                "t_start": 0, "t_end": T/fps # dummy time
            })

    else:
        # 긴 영상 처리 (Standard Sliding Window)
        for start in range(0, T - window_frames + 1, stride_frames):
            end = start + window_frames 
            segment = kps_norm[start:end]

            idx = np.linspace(0, window_frames - 1, num=seq_len)
            idx = np.round(idx).astype(int)
            window_data = segment[idx]

            x = torch.from_numpy(window_data).float().unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                logits = model(x)
                prob = torch.softmax(logits, dim=1)
                conf, pred = prob.max(dim=1)

            conf_v = float(conf.item())
            label = str(actions_60[int(pred.item())])

            if conf_v < CONF_THRESH:
                label = "None"

            preds.append({
                "label": label,
                "conf": conf_v,
                "t_start": start / fps,
                "t_end": end / fps
            })

    # 4. 후처리 (Merge Logic) 적용
    final_60 = merge_predictions_v4(preds, min_run=MIN_RUN, min_conf=CONF_THRESH)
            
    print(f"[60FPS Result] {final_60}")
    return final_60



# ==========================================
# [Main Entry] 통합 실행 함수
# ==========================================
def run_sign2speech(video_path: str):
    if not os.path.exists(video_path):
        return {"success": False, "message": "Video not found"}

    _log(f"[sign2speech] processing: {video_path}")

    res_30 = run_30fps_inference(video_path)
    res_60 = run_60fps_inference(video_path)

    if not res_30 and not res_60:
        return {
            "success": False,
            "message": "No glosses detected",
            "final_glosses": [],
            "korean_text": "수어를 인식하지 못했습니다.",
            "english_text": ""
        }

    final_result = None
    if generate_sentence_from_dual_gloss:
        try:
            final_result = generate_sentence_from_dual_gloss(res_30, res_60)
        except Exception as e:
            _log(f"[LLM Error] {e}")
            final_result = None

    if final_result and isinstance(final_result, dict):
        return {
            "success": True,
            "raw_30fps": res_30,
            "raw_60fps": res_60,
            "final_glosses": final_result.get("final_gloss_sequence", []),
            "sentence_type": final_result.get("sentence_type", "Statement"),
            "korean_text": final_result.get("natural_korean", ""),
            "english_text": final_result.get("natural_english", ""),
            "confidence": final_result.get("confidence", None),
        }

    combined = list(dict.fromkeys([x for x in (res_30 + res_60) if x and x != "None"]))
    return {
        "success": True,
        "note": "LLM failed, raw fallback",
        "raw_30fps": res_30,
        "raw_60fps": res_60,
        "final_glosses": combined,
        "korean_text": " ".join(combined),
        "english_text": "",
        "confidence": None,
    }


if __name__ == "__main__":
    
    import glob

    parent_dir = os.path.dirname(CURRENT_DIR)
    uploads_dir = os.path.join(parent_dir, "videos", "uploads")
    mp4_files = glob.glob(os.path.join(uploads_dir, "*.mp4"))

    print(f"📂 uploads: {uploads_dir}")
    if not mp4_files:
        print("❌ uploads 폴더에 mp4 없음")
        sys.exit(0)

    latest_file = max(mp4_files, key=os.path.getctime)
    print(f"🎬 latest: {os.path.basename(latest_file)}")
    out = run_sign2speech(latest_file)
    print(json.dumps(out, ensure_ascii=False, indent=2))
