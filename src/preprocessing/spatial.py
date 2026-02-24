"""공간 연산 모듈.

GeoDataFrame 생성, CRS 변환, 버퍼 생성, 공간 조인.
"""

import logging

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from config.settings import (
    CRS_WGS84,
    CRS_UTM52N,
    DEFAULT_BUFFER_RADIUS,
)

logger = logging.getLogger(__name__)


def create_point_gdf(
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    crs: str = CRS_WGS84,
) -> gpd.GeoDataFrame:
    """위경도 컬럼으로부터 포인트 GeoDataFrame 생성."""
    geometry = gpd.points_from_xy(df[lon_col], df[lat_col])
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=crs)
    logger.info("GeoDataFrame 생성: %d건, CRS=%s", len(gdf), crs)
    return gdf


def count_points_in_buffer(
    target_gdf: gpd.GeoDataFrame,
    point_gdf: gpd.GeoDataFrame,
    radius_m: float = DEFAULT_BUFFER_RADIUS,
    target_id_col: str | None = None,
) -> pd.Series:
    """target의 각 포인트 주변 radius_m 반경 내 point_gdf의 포인트 수를 카운트.

    Args:
        target_gdf: 중심점이 될 GeoDataFrame (예: 상권).
        point_gdf: 카운트할 포인트 GeoDataFrame (예: 가로수).
        radius_m: 버퍼 반경 (미터).
        target_id_col: target의 식별자 컬럼. None이면 인덱스 사용.

    Returns:
        target별 포인트 수 Series.
    """
    # 미터 단위 CRS로 변환
    target_utm = target_gdf.to_crs(CRS_UTM52N)
    point_utm = point_gdf.to_crs(CRS_UTM52N)

    # 버퍼 생성
    buffered = target_utm.copy()
    buffered["geometry"] = target_utm.geometry.buffer(radius_m)

    logger.info("공간 조인 시작: 반경 %dm, 대상 %d건, 포인트 %d건",
                radius_m, len(target_utm), len(point_utm))

    # 공간 조인
    joined = gpd.sjoin(point_utm, buffered, how="inner", predicate="within")

    # 카운트 집계
    if target_id_col and target_id_col in joined.columns:
        counts = joined.groupby(f"{target_id_col}_right").size()
        counts.index.name = target_id_col
    else:
        counts = joined.groupby("index_right").size()

    counts.name = f"point_count_{radius_m}m"
    logger.info("공간 조인 완료: 평균 %.1f개/대상", counts.mean() if len(counts) > 0 else 0)
    return counts


def sum_area_in_buffer(
    target_gdf: gpd.GeoDataFrame,
    polygon_gdf: gpd.GeoDataFrame,
    area_col: str,
    radius_m: float = DEFAULT_BUFFER_RADIUS,
) -> pd.Series:
    """target의 각 포인트 주변 radius_m 반경 내 polygon의 면적 합계.

    Args:
        target_gdf: 중심점 GeoDataFrame (예: 상권).
        polygon_gdf: 면적을 합산할 GeoDataFrame (예: 공원).
        area_col: 면적 컬럼명.
        radius_m: 버퍼 반경 (미터).

    Returns:
        target별 면적 합계 Series.
    """
    target_utm = target_gdf.to_crs(CRS_UTM52N)
    polygon_utm = polygon_gdf.to_crs(CRS_UTM52N)

    buffered = target_utm.copy()
    buffered["geometry"] = target_utm.geometry.buffer(radius_m)

    joined = gpd.sjoin(polygon_utm, buffered, how="inner", predicate="within")

    area_sum = joined.groupby("index_right")[area_col].sum()
    area_sum.name = f"area_sum_{radius_m}m"
    return area_sum


def spatial_join_to_gu(
    point_gdf: gpd.GeoDataFrame,
    gu_gdf: gpd.GeoDataFrame,
    gu_name_col: str = "SIG_KOR_NM",
) -> gpd.GeoDataFrame:
    """포인트 데이터를 자치구 경계에 공간 조인.

    Args:
        point_gdf: 포인트 GeoDataFrame.
        gu_gdf: 자치구 경계 GeoDataFrame.
        gu_name_col: 자치구명 컬럼.

    Returns:
        자치구 정보가 추가된 GeoDataFrame.
    """
    # CRS 통일
    if point_gdf.crs != gu_gdf.crs:
        gu_gdf = gu_gdf.to_crs(point_gdf.crs)

    joined = gpd.sjoin(point_gdf, gu_gdf[[gu_name_col, "geometry"]], how="left", predicate="within")
    logger.info("자치구 공간 조인: %d건 중 %d건 매칭", len(point_gdf), joined[gu_name_col].notna().sum())
    return joined


def load_gu_boundaries(filepath: str, gu_name_col: str = "SIG_KOR_NM") -> gpd.GeoDataFrame:
    """자치구 경계 shapefile/GeoJSON 로드.

    GeoJSON의 경우 'name' 컬럼을 gu_name_col로 자동 매핑.
    """
    gdf = gpd.read_file(filepath)

    # 한국 정부 좌표계인 경우 WGS84로 변환
    if gdf.crs and gdf.crs.to_epsg() in (5174, 5178, 5179, 5186):
        logger.info("자치구 경계 CRS 변환: %s → %s", gdf.crs, CRS_WGS84)
        gdf = gdf.to_crs(CRS_WGS84)

    # GeoJSON 'name' 컬럼을 표준 컬럼명으로 매핑
    if gu_name_col not in gdf.columns and "name" in gdf.columns:
        gdf = gdf.rename(columns={"name": gu_name_col})

    logger.info("자치구 경계 로드: %d개 구, 컬럼=%s", len(gdf), list(gdf.columns))
    return gdf
