"""프로젝트 설정: API 키, 좌표계, 경로 상수."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── 경로 ──────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
DATA_GEOJSON = ROOT_DIR / "data" / "geojson"
OUTPUT_FIGURES = ROOT_DIR / "output" / "figures"

# ── API ───────────────────────────────────────────────
SEOUL_API_KEY = os.getenv("SEOUL_API_KEY", "")
SEOUL_API_BASE = "http://openapi.seoul.go.kr:8088"
API_BATCH_SIZE = 1000

# ── 좌표계 (CRS) ─────────────────────────────────────
CRS_WGS84 = "EPSG:4326"       # 위경도 (기본 저장)
CRS_UTM52N = "EPSG:32652"     # 미터 단위 거리/면적 계산용
CRS_KOREA_TM = "EPSG:5186"    # 한국 정부 데이터 좌표계

# ── 서울 경계 (좌표 유효성 검증용) ────────────────────
SEOUL_BOUNDS = {
    "lat_min": 37.41,
    "lat_max": 37.72,
    "lon_min": 126.76,
    "lon_max": 127.18,
}

# ── 공간분석 설정 ─────────────────────────────────────
BUFFER_RADII = [250, 500, 1000]  # 민감도 분석용 반경 (미터)
DEFAULT_BUFFER_RADIUS = 500

# ── 서울 열린데이터 서비스명 ──────────────────────────
SERVICES = {
    # 나무 데이터 (XML, WGS84)
    "street_trees": "GeoInfoOfRoadsideTreeW",      # 가로수 (구별 조회)
    "park_trees": "GeoInfoParkAndPrivateLandWGS",  # 공원/사유지 수목
    "protected_trees": "GeoInfoNurseTreeOldTreeWGS",  # 보호수/노거수
    # 공원 현황 (JSON)
    "parks": "SearchParkInfoService",              # OA-394 공원 현황
    # 상권 데이터 (JSON)
    "commercial_area": "TbgisTrdarRelm",           # OA-15560 상권 영역
    "commercial_store": "VwsmTrdarStorQq",         # 점포 현황 (분기별)
    "commercial_sales": "VwsmTrdarSelngQq",        # 추정 매출 (분기별)
    "commercial_pop": "VwsmTrdarFlpopQq",          # OA-15568 유동인구
}
