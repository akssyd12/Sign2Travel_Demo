import sys
# [중요] 충돌을 피하기 위해 TensorFlow와 Keras를 없는 모듈로 취급합니다.
# 서버의 Keras 3 버전과 Transformers 간의 호환성 문제를 우회하는 팁입니다.
sys.modules['tensorflow'] = None
sys.modules['keras'] = None
sys.modules['tf_keras'] = None
import os
import json
import glob
import pymysql
import numpy as np
from sentence_transformers import SentenceTransformer

# ==========================================
# 설정 (환경에 맞게 수정하세요)
# ==========================================
DB_CONFIG = {
    'host': 'localhost',      # 학과 서버 IP (로컬이면 localhost)
    'user': 'dbid253',           # DB 아이디
    'password': 'dbpass253',   # DB 비밀번호
    'db': 'db25338', # DB 이름
    'charset': 'utf8mb4'
}

ROOT_DIR = './aidata/keypoints'      # 키포인트 폴더들이 있는 최상위 경로

# ==========================================
# 1. 모델 로드 (최초 실행 시 자동 다운로드)
# ==========================================
print("SBERT 모델을 로드 중입니다... (처음엔 시간이 걸릴 수 있습니다)")
# 한국어 성능이 우수한 모델 사용 (768차원)
model = SentenceTransformer('jhgan/ko-sbert-multitask')
print("모델 로드 완료!")

# ==========================================
# 2. DB 연결 및 테이블 생성
# ==========================================
conn = pymysql.connect(**DB_CONFIG)
cursor = conn.cursor()

# 테이블이 없으면 생성
create_table_sql = """
CREATE TABLE IF NOT EXISTS gloss_embeddings (
    id INT AUTO_INCREMENT PRIMARY KEY,
    gloss VARCHAR(255) NOT NULL,
    file_path TEXT NOT NULL,
    embedding JSON NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_gloss (gloss)
);
"""
cursor.execute(create_table_sql)
print("DB 테이블 준비 완료.")

# ==========================================
# 3. 파일 순회 및 데이터 삽입
# ==========================================
# keypoints -> keypoints_data_part_* -> *.json 패턴 매칭
search_pattern = os.path.join(ROOT_DIR, 'keypoints_data_part_*', '*.json')
json_files = glob.glob(search_pattern)

print(f"총 {len(json_files)}개의 파일을 발견했습니다. DB 구축을 시작합니다...")

count = 0
for file_path in json_files:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            # JSON 파일에서 단어(gloss) 추출
            # 예: "word": "고교생"
            gloss = data.get('word')
            
            if not gloss:
                continue

            # SBERT로 임베딩 생성 (Numpy Array -> List 변환 필요)
            vector_np = model.encode(gloss)
            vector_list = vector_np.tolist()
            vector_json = json.dumps(vector_list)

            # DB에 저장
            sql = "INSERT INTO gloss_embeddings (gloss, file_path, embedding) VALUES (%s, %s, %s)"
            cursor.execute(sql, (gloss, file_path, vector_json))
            
            count += 1
            if count % 100 == 0:
                print(f"{count}개 처리 완료...")
                conn.commit() # 중간중간 커밋

    except Exception as e:
        print(f"[Error] 파일 처리 중 오류 발생 ({file_path}): {e}")

conn.commit()
conn.close()
print(f"최종 완료! 총 {count}개의 데이터가 DB에 저장되었습니다.")