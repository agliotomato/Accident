"""배포용 분석 자료(streamlit_app/data/accidents.csv)를 만든다.

원본: REAL_ACCIDENT/outputs/driver_adjustment/운전자_동일표본_분석자료.csv (4,515건·327지점)
앱이 쓰는 열만 남기고, 사고번호·지점명·좌표는 뺀다. 지점ID는 군집 표준오차에만 쓰이므로
순번(1–327)으로 바꾼다. 원본이 바뀌었을 때만 다시 실행한다:

    python streamlit_app/build_data.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "REAL_ACCIDENT/outputs/driver_adjustment/운전자_동일표본_분석자료.csv"
OUT = Path(__file__).resolve().parent / "data/accidents.csv"

COLUMNS = [
    "지점ID", "사고유형_세부", "연도", "월", "일", "시각",
    "사망자수", "중상자수", "경상자수", "부상자수",
    "제1당사자_연령", "제1당사자_성별", "차종3", "도로형태3", "기상3",
    "CCTV_1km_개수", "신호등부착대_1km_개수", "안전표지_1km_개수", "과속방지턱_1km_개수",
]

d = pd.read_csv(SOURCE, dtype={"사고번호": str, "지점ID": str})
assert len(d) == 4515 and d.지점ID.nunique() == 327 and d.사고번호.is_unique
d = d[COLUMNS].copy()
d["지점ID"] = pd.factorize(d["지점ID"])[0] + 1
OUT.parent.mkdir(exist_ok=True)
d.to_csv(OUT, index=False, encoding="utf-8")
print(f"{OUT} · {len(d):,}행 × {d.shape[1]}열 · {OUT.stat().st_size / 1024:.0f} KB")
