# 테스트 가이드

## 문제 상황
- 비디오 파일(`IMG_6010.mp4`)에서 "안녕하세요"가 나와야 하는데 인식이 안 됨
- 신뢰도가 70% 미만이라서 인식되지 않음
- 비디오가 3.15초로 짧아서 버퍼가 충분히 안 쌓임

## 해결 방법

### 방법 1: 기존 test_sign2speech.py 사용 (권장)

전체 비디오를 한 번에 처리하는 방식으로 더 정확합니다:

```bash
cd /home/t25331/v0.5src/ai
python test_sign2speech.py
```

이 방법은:
- 전체 비디오를 한 번에 처리
- 버퍼 문제 없음
- 더 정확한 인식

### 방법 2: 개선된 실시간 인식 (임계값 조정됨)

임계값을 낮춘 버전으로 테스트:

```bash
python test_with_video.py
```

또는:

```bash
python realtime_sign_recognition_improved.py --video aidata/IMG_6010.mp4
```

**변경 사항:**
- 신뢰도 임계값: 70% → 30%
- 최소 연속 프레임: 15 → 5
- 최소 버퍼 크기: 30 → 10

### 방법 3: 신뢰도 임계값을 더 낮추기

`realtime_sign_recognition_improved.py` 파일에서:

```python
CONFIDENCE_THRESHOLD = 0.2  # 더 낮춤
MIN_CONSECUTIVE_FRAMES = 3   # 더 낮춤
MIN_FRAME_BUFFER = 5         # 더 낮춤
```

## 예상 결과

"안녕하세요" 관련 클래스:
- '안녕'
- '안녕하세요'
- '안녕하십니까'
- '안녕히 가십시오'
- '안녕히 계세요'

이 중 하나가 인식되어야 합니다.

## 디버깅 팁

1. **신뢰도 확인**: Top-5 예측을 확인하여 "안녕하세요"가 상위에 있는지 확인
2. **전처리 옵션**: `ROTATE_VIDEO_90 = True`, `FLIP_VIDEO = True` 확인
3. **비디오 길이**: 비디오가 너무 짧으면 전체 비디오를 한 번에 처리하는 방식 사용

