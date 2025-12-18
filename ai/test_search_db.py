# test_search_db.py
"""
search_db.py 에서 구현한 find_best_match 함수를
간단히 테스트해보기 위한 스크립트.

- 한글/영어 아무 텍스트나 입력해서
  DB에서 가장 유사한 gloss와 keypoint_path를 확인할 수 있음.
- 나중에 문장 단위(gloss 리스트) 테스트를 할 때를 대비해서
  리스트 테스트용 함수도 같이 넣어둠.
"""

from typing import List
from search_db import find_best_match  # 같은 디렉터리에 search_db.py 가 있다고 가정


def test_single_query(query: str) -> None:
    """단일 입력어에 대해 검색 결과를 출력"""
    result = find_best_match(query)

    print("-" * 60)
    print(f"[입력어] {query}")
    if result is None:
        print("  -> 매칭되는 결과를 찾을 수 없습니다.")
    else:
        print(f"[매칭된 gloss] {result['matched_gloss']}")
        print(f"[유사도]       {result['similarity_score']:.4f}")
        print(f"[키포인트 path] {result['keypoint_path']}")
    print("-" * 60)


def test_gloss_list(gloss_list: List[str]) -> None:
    """
    나중에 문장 단위로 gloss 리스트를 받았을 때를 가정한 테스트용 함수.
    각각에 대해 find_best_match 를 돌리고 결과를 한 번에 출력.
    """
    print("=" * 60)
    print("[문장 단위 테스트] gloss 리스트:", gloss_list)
    print("=" * 60)

    for gloss in gloss_list:
        result = find_best_match(gloss)

        if result is None:
            print(f"- 입력 gloss: {gloss:15s} -> 매칭 실패")
        else:
            print(f"- 입력 gloss: {gloss:15s} | "
                  f"매칭: {result['matched_gloss']:15s} | "
                  f"유사도: {result['similarity_score']:.4f} | "
                  f"path: {result['keypoint_path']}")
    print("=" * 60)


if __name__ == "__main__":
    """
    사용 방법:
      1) 그냥 실행하면 인터랙티브 모드.
      2) 한 번에 gloss 리스트를 테스트하고 싶으면,
         아래 example_gloss_list 부분에 리스트를 넣고 주석 해제해서 실행.
    """

    # ---------- 예시: gloss 리스트 한 번에 테스트 ----------
    # example_gloss_list = ["고교생", "선생님", "학교"]
    # test_gloss_list(example_gloss_list)
    # exit(0)
    # -----------------------------------------------------

    # 인터랙티브 테스트 모드
    while True:
        user_input = input("\n검색어를 입력하세요 (종료: q): ").strip()
        if user_input.lower() in ("q", "quit", "exit"):
            print("테스트를 종료합니다.")
            break

        # 단일 텍스트에 대해 테스트
        test_single_query(user_input)