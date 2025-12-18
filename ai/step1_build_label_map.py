import json
import sys
from pathlib import Path

# ==============================
# CONFIG
# ==============================
INPUT_JSON = "./aidata/travel_sign_units.json"
OUT_WORD_TO_UNIT = "./aidata/word_to_unit.json"
OUT_UNIT_TO_CLASS = "./aidata/unit_to_class_id.json"

# ==============================
# LOAD
# ==============================
if not Path(INPUT_JSON).exists():
    print(f"[ERROR] 입력 파일 없음: {INPUT_JSON}")
    sys.exit(1)

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    unit_to_words = json.load(f)

if not isinstance(unit_to_words, dict):
    print("[ERROR] travel_sign_units.json 형식이 dict가 아님")
    sys.exit(1)

# ==============================
# BUILD WORD -> SIGN_UNIT
# ==============================
word_to_unit = {}

for unit, words in unit_to_words.items():
    if not isinstance(words, list):
        print(f"[ERROR] {unit}의 value가 list가 아님")
        sys.exit(1)

    for w in words:
        word = w.strip()
        if not word:
            print(f"[ERROR] 빈 문자열 발견 in {unit}")
            sys.exit(1)

        if word in word_to_unit:
            prev = word_to_unit[word]
            print(f"[ERROR] 단어 중복 발견: '{word}'")
            print(f"        기존: {prev}")
            print(f"        신규: {unit}")
            sys.exit(1)

        word_to_unit[word] = unit

# ==============================
# BUILD SIGN_UNIT -> CLASS_ID
# ==============================
# 규칙:
# 0 = NONE
# 1..N = SIGN_UNIT (정렬된 순서, 고정)
sorted_units = sorted(unit_to_words.keys())

unit_to_class_id = {"NONE": 0}
for idx, unit in enumerate(sorted_units, start=1):
    unit_to_class_id[unit] = idx

# ==============================
# SAVE
# ==============================
with open(OUT_WORD_TO_UNIT, "w", encoding="utf-8") as f:
    json.dump(word_to_unit, f, ensure_ascii=False, indent=2)

with open(OUT_UNIT_TO_CLASS, "w", encoding="utf-8") as f:
    json.dump(unit_to_class_id, f, ensure_ascii=False, indent=2)

# ==============================
# SUMMARY
# ==============================
print("===== STEP 1 COMPLETED =====")
print(f"SIGN_UNIT 개수        : {len(sorted_units)}")
print(f"단어 개수             : {len(word_to_unit)}")
print(f"총 클래스 수(NONE 포함): {len(unit_to_class_id)}")
print(f"저장 파일:")
print(f" - {OUT_WORD_TO_UNIT}")
print(f" - {OUT_UNIT_TO_CLASS}")
