"""데이터 병합 및 집계 모듈.

상권 단위, 자치구 단위 최종 분석 데이터프레임 생성.
"""

import logging

import geopandas as gpd
import pandas as pd

from config.settings import BUFFER_RADII, DEFAULT_BUFFER_RADIUS, DATA_PROCESSED
from src.preprocessing.spatial import (
    create_point_gdf,
    count_points_in_buffer,
    sum_area_in_buffer,
    spatial_join_to_gu,
)

logger = logging.getLogger(__name__)


def build_commercial_level_dataset(
    commercial_area_gdf: gpd.GeoDataFrame,
    tree_gdf: gpd.GeoDataFrame,
    park_gdf: gpd.GeoDataFrame,
    store_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    pop_df: pd.DataFrame,
    commercial_id_col: str = "TRDAR_CD",
    radius: float = DEFAULT_BUFFER_RADIUS,
) -> pd.DataFrame:
    """상권 단위 분석 데이터셋 생성.

    각 상권 주변 반경 내 나무 수, 공원 면적을 집계하고
    점포/매출/유동인구 데이터를 병합합니다.
    """
    logger.info("상권 단위 데이터셋 구축 시작 (반경: %dm)", radius)

    # 1. 상권별 나무 수 카운트
    tree_counts = count_points_in_buffer(
        commercial_area_gdf, tree_gdf, radius_m=radius
    )

    # 2. 상권별 공원 수/면적
    park_area_col = _find_area_col(park_gdf)
    park_counts = count_points_in_buffer(
        commercial_area_gdf, park_gdf, radius_m=radius
    )
    park_area_sums = None
    if park_area_col:
        park_area_sums = sum_area_in_buffer(
            commercial_area_gdf, park_gdf,
            area_col=park_area_col, radius_m=radius,
        )

    # 3. 기본 상권 정보 DataFrame
    result = commercial_area_gdf.drop(columns=["geometry"]).copy()
    result[f"tree_count_{radius}m"] = result.index.map(tree_counts).fillna(0).astype(int)
    result[f"park_count_{radius}m"] = result.index.map(park_counts).fillna(0).astype(int)
    if park_area_sums is not None:
        result[f"park_area_{radius}m"] = result.index.map(park_area_sums).fillna(0)

    # 4. 점포/매출/유동인구 병합
    #    CSV(한글→영문 매핑 후) 또는 JSON(영문) 모두 지원
    if commercial_id_col in store_df.columns:
        # 점포수 컬럼: 영문(STOR_CO) 또는 한글 원본(점포_수)
        store_count_col = None
        for c in ["STOR_CO", "점포_수"]:
            if c in store_df.columns:
                store_count_col = c
                break

        if store_count_col:
            store_agg = store_df.groupby(commercial_id_col)[store_count_col].mean().reset_index()
            store_agg.columns = [commercial_id_col, "avg_store_count"]
        else:
            store_agg = store_df.groupby(commercial_id_col).size().reset_index(name="store_records")
        result = result.merge(store_agg, on=commercial_id_col, how="left")

    if commercial_id_col in sales_df.columns:
        # 매출 컬럼 탐색: 영문(THSMON_SELNG_AMT) 또는 한글(당월_매출_금액)
        sales_amt_col = None
        for c in ["THSMON_SELNG_AMT", "당월_매출_금액"]:
            if c in sales_df.columns:
                sales_amt_col = c
                break

        sales_cnt_col = None
        for c in ["THSMON_SELNG_CO", "당월_매출_건수"]:
            if c in sales_df.columns:
                sales_cnt_col = c
                break

        # 상권별 평균 매출 집계 (전 분기 평균)
        agg_dict = {}
        if sales_amt_col:
            agg_dict[sales_amt_col] = "mean"
        if sales_cnt_col:
            agg_dict[sales_cnt_col] = "mean"

        if agg_dict:
            sales_agg = sales_df.groupby(commercial_id_col).agg(agg_dict).reset_index()
            rename = {}
            if sales_amt_col:
                rename[sales_amt_col] = "avg_sales_amount"
            if sales_cnt_col:
                rename[sales_cnt_col] = "avg_sales_count"
            sales_agg.rename(columns=rename, inplace=True)
            result = result.merge(sales_agg, on=commercial_id_col, how="left")

    if commercial_id_col in pop_df.columns:
        # 유동인구: 영문(TOT_FLPOP_CO) 또는 한글
        pop_total_col = None
        for c in ["TOT_FLPOP_CO", "총_유동인구_수"]:
            if c in pop_df.columns:
                pop_total_col = c
                break

        if pop_total_col:
            pop_agg = pop_df.groupby(commercial_id_col)[pop_total_col].mean().reset_index()
            pop_agg.columns = [commercial_id_col, "avg_floating_pop"]
        else:
            pop_cols = [commercial_id_col] + [
                c for c in pop_df.columns if "FLPOP" in c.upper()
            ]
            pop_agg = pop_df.groupby(commercial_id_col).first().reset_index()
            pop_agg = pop_agg[pop_cols] if len(pop_cols) > 1 else pop_agg[[commercial_id_col]]
        result = result.merge(pop_agg, on=commercial_id_col, how="left")

    logger.info("상권 단위 데이터셋 완료: %d건, %d컬럼", len(result), len(result.columns))
    return result


def build_gu_level_dataset(
    tree_gdf: gpd.GeoDataFrame,
    park_gdf: gpd.GeoDataFrame,
    commercial_area_gdf: gpd.GeoDataFrame,
    gu_gdf: gpd.GeoDataFrame,
    green_ratio_df: pd.DataFrame | None = None,
    gu_name_col: str = "SIG_KOR_NM",
) -> pd.DataFrame:
    """자치구 단위 분석 데이터셋 생성."""
    logger.info("자치구 단위 데이터셋 구축 시작")

    # 자치구 기본 정보
    gu_info = gu_gdf[[gu_name_col, "geometry"]].copy()
    gu_utm = gu_info.to_crs("EPSG:32652")
    gu_info["area_km2"] = gu_utm.geometry.area / 1_000_000

    # 1. 자치구별 가로수 수
    trees_joined = spatial_join_to_gu(tree_gdf, gu_gdf, gu_name_col)
    tree_agg = trees_joined.groupby(gu_name_col).size().reset_index(name="total_street_trees")

    # 2. 자치구별 공원 수/면적
    parks_joined = spatial_join_to_gu(park_gdf, gu_gdf, gu_name_col)
    park_area_col = _find_area_col(park_gdf)
    park_agg = parks_joined.groupby(gu_name_col).agg(
        park_count=(gu_name_col, "count"),
    ).reset_index()
    if park_area_col and park_area_col in parks_joined.columns:
        park_area = parks_joined.groupby(gu_name_col)[park_area_col].sum().reset_index()
        park_area.columns = [gu_name_col, "total_park_area"]
        park_agg = park_agg.merge(park_area, on=gu_name_col, how="left")

    # 3. 자치구별 상권 수
    comm_joined = spatial_join_to_gu(commercial_area_gdf, gu_gdf, gu_name_col)
    comm_agg = comm_joined.groupby(gu_name_col).size().reset_index(name="num_commercial_districts")

    # 병합
    result = gu_info[[gu_name_col, "area_km2"]].merge(tree_agg, on=gu_name_col, how="left")
    result = result.merge(park_agg, on=gu_name_col, how="left")
    result = result.merge(comm_agg, on=gu_name_col, how="left")

    # 파생 변수
    result["tree_density_per_km2"] = result["total_street_trees"] / result["area_km2"]

    # 녹지율 병합
    if green_ratio_df is not None:
        result = _merge_green_ratio(result, green_ratio_df, gu_name_col)

    result = result.fillna(0)
    logger.info("자치구 단위 데이터셋 완료: %d건, %d컬럼", len(result), len(result.columns))
    return result


def save_datasets(
    commercial_df: pd.DataFrame,
    gu_df: pd.DataFrame,
) -> None:
    """분석 데이터셋을 CSV로 저장."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    comm_path = DATA_PROCESSED / "commercial_level.csv"
    gu_path = DATA_PROCESSED / "gu_level.csv"

    commercial_df.to_csv(comm_path, index=False, encoding="utf-8-sig")
    gu_df.to_csv(gu_path, index=False, encoding="utf-8-sig")

    logger.info("저장: %s, %s", comm_path, gu_path)


def _find_area_col(gdf: gpd.GeoDataFrame) -> str | None:
    """면적 관련 컬럼 자동 탐색."""
    candidates = ["AREA", "AR", "면적", "PARK_AR", "P_ZONE_AR"]
    for col in candidates:
        if col in gdf.columns:
            return col
    return None


def _merge_green_ratio(
    result: pd.DataFrame,
    green_df: pd.DataFrame,
    gu_name_col: str,
) -> pd.DataFrame:
    """녹지율 데이터 병합 (컬럼명은 실제 데이터에 따라 조정 필요)."""
    # 녹지율 데이터의 자치구 컬럼 자동 탐색
    gu_col_candidates = ["자치구", "자치구명", "구명", "GU_NM", gu_name_col]
    green_gu_col = None
    for col in gu_col_candidates:
        if col in green_df.columns:
            green_gu_col = col
            break

    if green_gu_col is None:
        logger.warning("녹지율 데이터에서 자치구 컬럼을 찾을 수 없음: %s", list(green_df.columns))
        return result

    green_df = green_df.rename(columns={green_gu_col: gu_name_col})
    result = result.merge(green_df, on=gu_name_col, how="left")
    return result
