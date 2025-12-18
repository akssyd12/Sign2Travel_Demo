import json
import numpy as np
import os
from collections import defaultdict
import matplotlib.pyplot as plt

def analyze_existing_keypoints(json_file_path):
    """기존 키포인트 데이터 품질 분석"""
    
    if not os.path.exists(json_file_path):
        print(f"❌ 파일이 없습니다: {json_file_path}")
        return None
    
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    word = data['word']
    frames = data['data']
    total_frames = len(frames)
    
    print(f"📊 '{word}' 데이터 품질 분석")
    print("="*50)
    
    # 기본 정보
    print(f"총 프레임 수: {total_frames}")
    
    # 키포인트 검출 통계
    stats = {
        'face': 0,
        'pose': 0, 
        'left_hand': 0,
        'right_hand': 0,
        'both_hands': 0,
        'any_hand': 0
    }
    
    hand_sizes = []
    pose_sizes = []
    coordinate_ranges = {'x': [], 'y': [], 'z': []}
    
    for frame in frames:
        # 각 키포인트 존재 여부
        if 'face' in frame:
            stats['face'] += 1
            
        if 'pose' in frame:
            stats['pose'] += 1
            pose_sizes.append(len(frame['pose']))
            
            # 포즈 좌표 범위 분석
            for point in frame['pose']:
                coordinate_ranges['x'].append(point['x'])
                coordinate_ranges['y'].append(point['y']) 
                coordinate_ranges['z'].append(point['z'])
            
        has_left = 'left_hand' in frame
        has_right = 'right_hand' in frame
        
        if has_left:
            stats['left_hand'] += 1
            hand_sizes.append(len(frame['left_hand']))
        if has_right:
            stats['right_hand'] += 1
            hand_sizes.append(len(frame['right_hand']))
            
        if has_left and has_right:
            stats['both_hands'] += 1
        if has_left or has_right:
            stats['any_hand'] += 1
            
        # 손 좌표 범위 분석
        for hand_key in ['left_hand', 'right_hand']:
            if hand_key in frame:
                for point in frame[hand_key]:
                    coordinate_ranges['x'].append(point['x'])
                    coordinate_ranges['y'].append(point['y'])
                    coordinate_ranges['z'].append(point['z'])
    
    # 검출율 출력
    print(f"\n📈 키포인트 검출율:")
    for key, count in stats.items():
        rate = (count / total_frames) * 100
        print(f"  {key}: {count}/{total_frames} ({rate:.1f}%)")
    
    # 🚨 문제점 진단
    problems = []
    
    if stats['any_hand'] / total_frames < 0.5:
        problems.append(f"⚠️ 손 검출율이 낮음 ({stats['any_hand']/total_frames*100:.1f}%)")
    
    if stats['both_hands'] / total_frames < 0.3:
        problems.append(f"⚠️ 양손 동시 검출율이 낮음 ({stats['both_hands']/total_frames*100:.1f}%)")
    
    # 좌표 범위 분석
    print(f"\n📏 좌표 범위 분석:")
    for coord in ['x', 'y', 'z']:
        if coordinate_ranges[coord]:
            values = coordinate_ranges[coord]
            print(f"  {coord}: {min(values):.3f} ~ {max(values):.3f} (평균: {np.mean(values):.3f})")
            
            # Z값이 비정상적으로 큰지 체크
            if coord == 'z' and (max(values) > 1 or min(values) < -1):
                problems.append(f"⚠️ Z좌표 범위가 비정상적 ({min(values):.3f}~{max(values):.3f})")
    
    # 키포인트 수 일관성 체크
    if hand_sizes:
        unique_hand_sizes = set(hand_sizes)
        if len(unique_hand_sizes) > 1:
            problems.append(f"⚠️ 손 키포인트 수가 일관되지 않음: {unique_hand_sizes}")
    
    if pose_sizes:
        unique_pose_sizes = set(pose_sizes)
        if len(unique_pose_sizes) > 1 or (unique_pose_sizes and list(unique_pose_sizes)[0] != 23):
            problems.append(f"⚠️ 포즈 키포인트 수가 비정상적: {unique_pose_sizes}")
    
    # 문제점 출력
    if problems:
        print(f"\n🚨 발견된 문제점들:")
        for problem in problems:
            print(f"  {problem}")
    else:
        print(f"\n✅ 데이터 품질이 양호합니다!")
    
    # 수어 인식 관점에서의 평가
    hand_score = stats['any_hand'] / total_frames
    both_hand_score = stats['both_hands'] / total_frames
    pose_score = stats['pose'] / total_frames
    
    overall_score = (hand_score * 0.6 + both_hand_score * 0.3 + pose_score * 0.1)
    
    print(f"\n🎯 수어 인식 품질 점수: {overall_score:.3f}/1.000")
    
    if overall_score >= 0.8:
        print("✅ 우수한 품질 - 학습에 적합")
    elif overall_score >= 0.6:
        print("😐 보통 품질 - 개선 권장") 
    elif overall_score >= 0.4:
        print("⚠️ 낮은 품질 - 상당한 개선 필요")
    else:
        print("❌ 매우 낮은 품질 - 재추출 필요")
    
    return {
        'word': word,
        'total_frames': total_frames,
        'stats': stats,
        'problems': problems,
        'overall_score': overall_score,
        'coordinate_ranges': {k: {'min': min(v), 'max': max(v), 'mean': np.mean(v)} 
                             for k, v in coordinate_ranges.items() if v}
    }

def batch_analyze_folder(folder_path, sample_size=10):
    """폴더 내 여러 파일들을 샘플로 분석"""
    
    if not os.path.exists(folder_path):
        print(f"❌ 폴더가 없습니다: {folder_path}")
        return
    
    json_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    
    if not json_files:
        print(f"❌ JSON 파일이 없습니다: {folder_path}")
        return
    
    # 샘플링
    sample_files = json_files[:sample_size] if len(json_files) > sample_size else json_files
    
    print(f"📁 폴더 분석: {folder_path}")
    print(f"📊 전체 {len(json_files)}개 파일 중 {len(sample_files)}개 샘플 분석")
    print("="*60)
    
    all_scores = []
    problem_summary = defaultdict(int)
    
    for filename in sample_files:
        file_path = os.path.join(folder_path, filename)
        print(f"\n--- {filename} ---")
        
        result = analyze_existing_keypoints(file_path)
        
        if result:
            all_scores.append(result['overall_score'])
            for problem in result['problems']:
                problem_summary[problem] += 1
    
    # 전체 요약
    if all_scores:
        print(f"\n" + "="*60)
        print(f"📊 전체 요약:")
        print(f"평균 품질 점수: {np.mean(all_scores):.3f}")
        print(f"최고 품질: {max(all_scores):.3f}")
        print(f"최저 품질: {min(all_scores):.3f}")
        
        print(f"\n🔥 빈발 문제점들:")
        for problem, count in sorted(problem_summary.items(), key=lambda x: x[1], reverse=True):
            print(f"  {problem}: {count}회")
    
    return all_scores, problem_summary

# 사용 예시
if __name__ == "__main__":
    # 단일 파일 분석
    single_file = "/home/t25331/v0.5src/ai/aidata/keypoints/keypoints_data_part_2/안녕하세요.json"
    print("🔍 단일 파일 분석")
    analyze_existing_keypoints(single_file)
    
    print("\n" + "="*80)
    
    # 폴더 배치 분석 (샘플)
    folder_path = "/home/t25331/v0.5src/ai/aidata/keypoints/keypoints_data_part_2/"
    print("📁 폴더 배치 분석")
    batch_analyze_folder(folder_path, sample_size=20)