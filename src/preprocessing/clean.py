"""데이터 정제 모듈.

좌표 검증, 자치구명 표준화, 결측치 처리.
"""

import logging
import re

import pandas as pd

from config.settings import SEOUL_BOUNDS

logger = logging.getLogger(__name__)

# 서울시 25개 자치구 표준명
STANDARD_GU_NAMES = [
    "종로구", "중구", "용산구", "성동구", "광진구",
    "동대문구", "중랑구", "성북구", "강북구", "도봉구",
    "노원구", "은평구", "서대문구", "마포구", "양천구",
    "강서구", "구로구", "금천구", "영등포구", "동작구",
    "관악구", "서초구", "강남구", "송파구", "강동구",
]


def validate_coordinates(
    df: pd.DataFrame,
    lat_col: str = "LAT",
    lon_col: str = "LNG",
) -> pd.DataFrame:
    """서울 범위 밖 좌표 및 null/0 좌표 제거."""
    before = len(df)

    # null 제거
    df = df.dropna(subset=[lat_col, lon_col])

    # 0 제거
    df = df[(df[lat_col] != 0) & (df[lon_col] != 0)]

    # 서울 범위 필터
    bounds = SEOUL_BOUNDS
    mask = (
        (df[lat_col] >= bounds["lat_min"])
        & (df[lat_col] <= bounds["lat_max"])
        & (df[lon_col] >= bounds["lon_min"])
        & (df[lon_col] <= bounds["lon_max"])
    )
    df = df[mask].copy()

    after = len(df)
    removed = before - after
    if removed > 0:
        logger.warning("좌표 검증: %d건 제거 (%d → %d)", removed, before, after)
    return df


def standardize_gu_name(name: str) -> str:
    """자치구명을 표준화.

    예: '서울특별시 중구' → '중구', '서울 강남구' → '강남구'
    """
    if not isinstance(name, str):
        return ""
    # '서울특별시', '서울시', '서울' 접두사 제거
    cleaned = re.sub(r"^서울(특별시|시)?\s*", "", name.strip())
    # 표준 이름 매칭
    for gu in STANDARD_GU_NAMES:
        if gu in cleaned:
            return gu
    return cleaned


def standardize_gu_column(
    df: pd.DataFrame,
    gu_col: str,
) -> pd.DataFrame:
    """DataFrame의 자치구 컬럼을 표준화."""
    df = df.copy()
    df[gu_col] = df[gu_col].apply(standardize_gu_name)

    unknown = df[~df[gu_col].isin(STANDARD_GU_NAMES)]
    if len(unknown) > 0:
        logger.warning(
            "표준화 후 미인식 자치구 %d건: %s",
            len(unknown),
            unknown[gu_col].unique().tolist(),
        )
    return df


def clean_street_trees(df: pd.DataFrame) -> pd.DataFrame:
    """가로수 데이터 정제.

    실제 컬럼명은 API 응답에 따라 달라질 수 있습니다.
    수집 후 컬럼명을 확인하고 매핑이 필요하면 분석가에게 보고합니다.
    """
    logger.info("가로수 정제 시작: %d건, 컬럼=%s", len(df), list(df.columns))

    # 컬럼명 후보 매핑 (API 응답에 따라 조정 필요)
    lat_candidates = ["LAT", "lat", "위도", "LATITUDE"]
    lon_candidates = ["LNG", "lng", "경도", "LONGITUDE", "LOT"]
    gu_candidates = ["GU_NM", "gu_nm", "자치구명", "자치구", "SGG_NM"]

    lat_col = _find_column(df, lat_candidates, "위도")
    lon_col = _find_column(df, lon_candidates, "경도")
    gu_col = _find_column(df, gu_candidates, "자치구")

    # 좌표를 숫자로 변환
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")

    df = validate_coordinates(df, lat_col=lat_col, lon_col=lon_col)

    if gu_col:
        df = standardize_gu_column(df, gu_col)

    logger.info("가로수 정제 완료: %d건", len(df))
    return df


def clean_parks(df: pd.DataFrame) -> pd.DataFrame:
    """공원 데이터 정제."""
    logger.info("공원 정제 시작: %d건, 컬럼=%s", len(df), list(df.columns))

    lat_candidates = ["LAT", "LATITUDE", "lat", "위도", "G_LATITUDE"]
    lon_candidates = ["LOT", "LONGITUDE", "LNG", "lng", "경도", "G_LONGITUDE"]

    lat_col = _find_column(df, lat_candidates, "위도")
    lon_col = _find_column(df, lon_candidates, "경도")

    if lat_col and lon_col:
        df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
        df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
        df = validate_coordinates(df, lat_col=lat_col, lon_col=lon_col)

    logger.info("공원 정제 완료: %d건", len(df))
    return df


def clean_commercial_area(df: pd.DataFrame) -> pd.DataFrame:
    """상권 영역 데이터 정제."""
    logger.info("상권 정제 시작: %d건, 컬럼=%s", len(df), list(df.columns))

    x_candidates = ["XCNTS_VALUE", "X_VALUE", "x", "LO"]
    y_candidates = ["YCNTS_VALUE", "YDNTS_VALUE", "Y_VALUE", "y", "LA"]

    x_col = _find_column(df, x_candidates, "X좌표")
    y_col = _find_column(df, y_candidates, "Y좌표")

    if x_col and y_col:
        df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
        df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
        df = df.dropna(subset=[x_col, y_col])
        df = df[(df[x_col] != 0) & (df[y_col] != 0)]

    logger.info("상권 정제 완료: %d건", len(df))
    return df


def _find_column(df: pd.DataFrame, candidates: list[str], desc: str) -> str | None:
    """DataFrame에서 후보 컬럼명 중 실제 존재하는 것을 찾음."""
    for col in candidates:
        if col in df.columns:
            return col
    logger.warning("%s 컬럼을 찾을 수 없음. 후보: %s, 실제 컬럼: %s", desc, candidates, list(df.columns))
    return None
