# test_openVis.py
"""
단일 keypoint JSON 파일(예: '어디.json')을
opencv_vis 모듈을 이용해서 시각화 영상으로 뽑아보는 테스트 스크립트.
"""

import os

from opencv_vis import visualize_keypoints

if __name__ == "__main__":
    # 1) 테스트할 JSON 경로
    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_json_path = os.path.join(
        base_dir,
        "aidata",
        "keypoints",
        "keypoints_data_part_3",
        "어디.json",
    )

    print("[test_openVis] 테스트 JSON 경로:", test_json_path)
    print("[test_openVis] 파일 존재 여부:", os.path.exists(test_json_path))

    # 2) 단일 파일을 리스트로 감싸서 전달
    keypoint_path_list = [test_json_path]

    # 3) 시각화 실행
    #    - fps: 25 (필요하면 30, 45로 바꿔도 됨)
    #    - output_path: 결과 영상 파일 이름
    visualize_keypoints(
        keypoint_path_list=keypoint_path_list,
        fps=25,
        save_video=True,
        output_path="test_어디.mp4",
        headless=True,
    )

    print("[test_openVis] 완료. 'test_어디.mp4'를 로컬로 가져가서 재생해보면 된다.")
