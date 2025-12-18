# search_db.py

import os
# TF(Keras) 백엔드 강제 비활성화 (transformers가 TF 로드하지 않도록)
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

import pymysql
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 설정
# ==========================================
DB_CONFIG = {
    'host': 'localhost',      # 학과 서버 IP (로컬이면 localhost)
    'user': 'dbid253',           # DB 아이디
    'password': 'dbpass253',   # DB 비밀번호
    'db': 'db25338', # DB 이름
    'charset': 'utf8mb4'
}

# 모델 로드 (서버 메모리에 상주시켜야 속도가 빠름)
print("검색 모델 로드 중...")
model = SentenceTransformer('jhgan/ko-sbert-multitask')


def find_best_match(input_text):
    """
    입력 텍스트와 가장 유사한 수어 글로스(단어) 정보를 반환합니다.
    """
    
    # 1. 입력 텍스트 벡터화
    query_vector = model.encode(input_text)
    query_vector = query_vector.reshape(1, -1) # (1, 768) 형태로 변환

    # 2. DB에서 모든 후보군 가져오기
    # (매번 DB를 긁는게 비효율적일 것 같지만, 텍스트 데이터 수만 건 정도는 순식간입니다)
    conn = pymysql.connect(**DB_CONFIG)
    cursor = conn.cursor()
    
    sql = "SELECT gloss, file_path, embedding FROM gloss_embeddings"
    cursor.execute(sql)
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        return None

    # 3. 데이터 전처리 (DB 데이터 -> Numpy 행렬)
    db_glosses = []
    db_paths = []
    db_vectors = []

    for row in rows:
        db_glosses.append(row[0])
        db_paths.append(row[1])
        # DB의 JSON 문자열을 리스트로 변환
        db_vectors.append(json.loads(row[2]))

    embedding_matrix = np.array(db_vectors) # (N, 768)

    # 4. 코사인 유사도 계산 (한 번에 계산)
    # result shape: (1, N)
    similarities = cosine_similarity(query_vector, embedding_matrix)
    
    # 5. 가장 유사한 결과 추출
    best_idx = np.argmax(similarities)
    best_score = similarities[0][best_idx]

    return {
        "input": input_text,
        "matched_gloss": db_glosses[best_idx],
        "similarity_score": float(best_score),
        "keypoint_path": db_paths[best_idx]
    }

# ==========================================
# 테스트 실행
# ==========================================
if __name__ == "__main__":
    # 예시: "고등학생"이라고 입력해도 "고교생"이 검색되어야 함
    user_input = "고등학생"
    result = find_best_match(user_input)
    
    print("-" * 50)
    if result:
        print(f"입력어: {result['input']}")
        print(f"매칭된 수어 단어: {result['matched_gloss']}")
        print(f"유사도: {result['similarity_score']:.4f}")
        print(f"키포인트 파일 경로: {result['keypoint_path']}")
        
        # 여기서 result['keypoint_path']를 OpenCV 시각화 함수로 넘기면 됩니다.
    else:
        print("매칭되는 결과를 찾을 수 없습니다.")
    print("-" * 50)