#test_speech2sign.py
"""
Docstring for v0.5src.ai.test_speech2sign
llm.py에서 eng text 입력받고 -> 번역 및 글로스 리스트 반환
글로스 리스트를 search_db.py에 입력하고 각 리스트 요소마다 가장 유사도 높은 글로스의 키포인트 좌표 파일 path 리턴.
-> 키포인트 좌표 파일 path 리스트겠지?
-> 이 파일 path 리스트를 opencv 시각화.py에 입력되고 각 파일 path에 해당하는 키포인트 좌표를 불러와서 시각화
"""
import sys
import os

# 현재 폴더 경로를 path에 추가 (모듈 import 문제 방지)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 1. 각 모듈의 핵심 함수들을 Import
from call_llm import convert_text_to_gloss       # LLM 번역
from search_db import find_best_match            # DB 유사도 검색 (기존 파일 사용)
from opencv_vis import visualize_keypoints       # 시각화

def run_speech2sign_pipeline(input_text):
    print(f"\n🚀 [Main] 파이프라인 시작 (Input: \"{input_text}\")")
    
    # -------------------------------------------------------
    # 1. LLM: 영어 텍스트 -> 수어 글로스(단어) 리스트 변환
    # -------------------------------------------------------
    gloss_list = convert_text_to_gloss(input_text)
    
    if not gloss_list:
        print("⛔ [Main] LLM 변환 실패로 종료합니다.")
        return

    # -------------------------------------------------------
    # 2. Search DB: 글로스 리스트 -> 키포인트 파일 경로 리스트 변환
    # -------------------------------------------------------
    print("\n🔍 [Main] DB 검색 시작...")
    keypoint_path_list = []
    
    for gloss in gloss_list:
        # search_db.py의 find_best_match 함수 사용
        # 이 함수는 {"matched_gloss": ..., "keypoint_path": ...} 딕셔너리를 반환함
        result = find_best_match(gloss)
        
        if result and result.get('keypoint_path'):
            print(f"  - '{gloss}' -> 매칭: '{result['matched_gloss']}' (유사도: {result['similarity_score']:.2f})")
            keypoint_path_list.append(result['keypoint_path'])
        else:
            print(f"  - ⚠️ '{gloss}'에 대한 매칭 결과를 찾을 수 없습니다. (스킵)")
    
    print(f"✅ [Main] 검색 완료. 총 {len(keypoint_path_list)}개의 파일 경로 확보.")

    # -------------------------------------------------------
    # 3. OpenCV Vis: 경로 리스트 -> 시각화 실행
    # -------------------------------------------------------
    # test_speech2sign.py 안 run_speech2sign_pipeline 마지막 부분

    # 3. OpenCV Vis: 경로 리스트 -> 시각화 실행
    if keypoint_path_list:
        print("🎥 [Main] OpenCV 시각화 시작...")
        # 서버에서는 headless=True, 영상 저장은 True 로 두는 걸 추천
        visualize_keypoints(
            keypoint_path_list,
            fps=45,
            save_video=True,
            output_path="output_sentence.mp4",
            headless=True,   # <= 서버라면 이걸 True 로!
        )
        print("🏁 [Main] 파이프라인 종료.")
    
    else:
        print("⚠️ [Main] 시각화할 데이터가 없어 종료합니다.")

if __name__ == "__main__":
    # 테스트할 문장 입력
    test_sentence = "It delicious"
    
    run_speech2sign_pipeline(test_sentence)
