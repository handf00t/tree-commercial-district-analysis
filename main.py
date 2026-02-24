"""서울시 나무-상권 상관관계 분석 전체 파이프라인.

실행: python main.py
단계별 실행: python main.py --step collect|preprocess|analyze|visualize
"""

import argparse
import logging
import sys

import pandas as pd

from config.settings import DATA_RAW, DATA_PROCESSED

logger = logging.getLogger(__name__)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ── Step 1: 데이터 수집 ──────────────────────────────────

def step_collect():
    """서울 열린데이터 API에서 데이터 수집."""
    from src.data_collection.api_client import SeoulOpenDataClient
    from src.data_collection.street_trees import collect_street_trees
    from src.data_collection.parks import collect_park_trees
    from src.data_collection.commercial import collect_all_commercial

    logger.info("=" * 60)
    logger.info("STEP 1: 데이터 수집 시작")
    logger.info("=" * 60)

    # 가로수 (XML API, 구별 조회)
    tree_df = collect_street_trees()
    logger.info("가로수: %d건 수집", len(tree_df))

    # 공원수목 (XML API)
    park_df = collect_park_trees()
    logger.info("공원수목: %d건 수집", len(park_df))

    # 상권 (JSON API: 영역, 점포, 매출, 유동인구)
    client = SeoulOpenDataClient()
    comm = collect_all_commercial(client)
    logger.info("상권 영역: %d건", len(comm.area))
    logger.info("점포 현황: %d건", len(comm.stores))
    logger.info("추정 매출: %d건", len(comm.sales))
    logger.info("유동인구: %d건", len(comm.population))

    # ── 분석가 검토 포인트 ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("[보고] 데이터 수집 완료 — 분석가 검토 필요")
    logger.info("- 가로수: %d건, 컬럼: %s", len(tree_df), list(tree_df.columns)[:5])
    logger.info("- 공원수목: %d건, 컬럼: %s", len(park_df), list(park_df.columns)[:5])
    logger.info("- 상권 영역: %d건, 컬럼: %s", len(comm.area), list(comm.area.columns)[:5])
    logger.info("- 녹지율: data/raw/green_ratio/ 디렉토리에 수동 배치 필요")
    logger.info("=" * 60)

    return tree_df, park_df, comm


# ── Step 2: 전처리 ────────────────────────────────────────

def step_preprocess():
    """데이터 정제, 공간 연산, 병합."""
    from src.data_collection.street_trees import load_street_trees
    from src.data_collection.parks import load_park_trees
    from src.data_collection.commercial import (
        load_commercial_area, load_commercial_stores,
        load_commercial_sales, load_commercial_population,
    )
    from src.data_collection.green_ratio import load_green_ratio
    from src.preprocessing.clean import (
        clean_street_trees, clean_parks, clean_commercial_area,
    )
    from src.preprocessing.spatial import create_point_gdf, load_gu_boundaries
    from src.preprocessing.merge import (
        build_commercial_level_dataset, build_gu_level_dataset, save_datasets,
    )

    logger.info("=" * 60)
    logger.info("STEP 2: 전처리 시작")
    logger.info("=" * 60)

    # 로드
    tree_df = clean_street_trees(load_street_trees())
    park_df = clean_parks(load_park_trees())
    comm_area_df = clean_commercial_area(load_commercial_area())
    store_df = load_commercial_stores()
    sales_df = load_commercial_sales()
    pop_df = load_commercial_population()

    # 녹지율 (선택)
    green_df = None
    try:
        green_df = load_green_ratio()
    except FileNotFoundError:
        logger.warning("녹지율 데이터 없음 — 자치구 단위 분석에서 제외됩니다")

    # GeoDataFrame 변환 (컬럼명은 실제 데이터에 따라 조정 필요)
    logger.info("GeoDataFrame 변환 중...")
    # 가로수: 위경도 컬럼 탐색
    tree_lat = _detect_col(tree_df, ["LAT", "lat", "위도", "LATITUDE"])
    tree_lon = _detect_col(tree_df, ["LNG", "lng", "경도", "LONGITUDE", "LOT"])
    tree_gdf = create_point_gdf(tree_df, lon_col=tree_lon, lat_col=tree_lat)

    # 공원: 위경도 컬럼 탐색
    park_lat = _detect_col(park_df, ["LAT", "LATITUDE", "lat", "위도", "G_LATITUDE"])
    park_lon = _detect_col(park_df, ["LOT", "LONGITUDE", "LNG", "lng", "경도", "G_LONGITUDE"])
    park_gdf = create_point_gdf(park_df, lon_col=park_lon, lat_col=park_lat)

    # 상권: X/Y 좌표 탐색 (한국중부원점TM EPSG:5181 → WGS84 변환 필요)
    comm_x = _detect_col(comm_area_df, ["XCNTS_VALUE", "X_VALUE", "x", "LO"])
    comm_y = _detect_col(comm_area_df, ["YCNTS_VALUE", "YDNTS_VALUE", "Y_VALUE", "y", "LA"])
    comm_gdf = create_point_gdf(comm_area_df, lon_col=comm_x, lat_col=comm_y, crs="EPSG:5181")
    comm_gdf = comm_gdf.to_crs("EPSG:4326")
    logger.info("상권 좌표 변환 완료: EPSG:5181 → EPSG:4326 (%d건)", len(comm_gdf))

    # 자치구 경계 (shapefile 또는 GeoJSON)
    gu_boundary_path = DATA_RAW / "boundaries"
    boundary_files = (
        list(gu_boundary_path.glob("*.shp"))
        + list(gu_boundary_path.glob("*.geojson"))
    )
    if not boundary_files:
        logger.error(
            "자치구 경계 파일이 없습니다: %s\n"
            "shapefile 또는 GeoJSON을 data/raw/boundaries/에 배치하세요.",
            gu_boundary_path,
        )
        sys.exit(1)
    gu_gdf = load_gu_boundaries(str(boundary_files[0]))

    # 상권 단위 데이터셋
    commercial_id = _detect_col(comm_area_df, ["TRDAR_CD", "상권코드"])
    comm_level_df = build_commercial_level_dataset(
        comm_gdf, tree_gdf, park_gdf,
        store_df, sales_df, pop_df,
        commercial_id_col=commercial_id,
    )

    # 자치구 단위 데이터셋
    gu_level_df = build_gu_level_dataset(
        tree_gdf, park_gdf, comm_gdf, gu_gdf,
        green_ratio_df=green_df,
    )

    save_datasets(comm_level_df, gu_level_df)

    # ── 분석가 검토 포인트 ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("[보고] 전처리 완료 — 분석가 검토 필요")
    logger.info("상권 단위: %d건, %d컬럼", len(comm_level_df), len(comm_level_df.columns))
    logger.info("자치구 단위: %d건, %d컬럼", len(gu_level_df), len(gu_level_df.columns))
    logger.info("컬럼 목록 (상권): %s", list(comm_level_df.columns))
    logger.info("컬럼 목록 (자치구): %s", list(gu_level_df.columns))
    logger.info("")
    logger.info("기초통계량 (자치구):")
    logger.info("\n%s", gu_level_df.describe().to_string())
    logger.info("=" * 60)

    return comm_level_df, gu_level_df


# ── Step 3: 분석 ──────────────────────────────────────────

def step_analyze():
    """상관분석, 회귀분석 실행."""
    from src.analysis.correlation import run_full_correlation_analysis
    from src.analysis.regression import run_full_regression_analysis

    logger.info("=" * 60)
    logger.info("STEP 3: 분석 시작")
    logger.info("=" * 60)

    # 전처리된 데이터 로드
    comm_df = pd.read_csv(DATA_PROCESSED / "commercial_level.csv")
    gu_df = pd.read_csv(DATA_PROCESSED / "gu_level.csv")

    # 나무/상권 변수 자동 탐지
    tree_cols = [c for c in gu_df.columns if any(
        k in c.lower() for k in ["tree", "park", "green"]
    )]
    comm_cols = [c for c in gu_df.columns if any(
        k in c.lower() for k in ["commercial", "store", "sales", "pop"]
    )]

    if not tree_cols or not comm_cols:
        logger.error("나무 또는 상권 변수를 자동 탐지하지 못했습니다.")
        logger.error("나무 후보: %s", tree_cols)
        logger.error("상권 후보: %s", comm_cols)
        logger.error("분석가가 직접 변수를 지정해주세요.")
        return

    logger.info("나무 변수: %s", tree_cols)
    logger.info("상권 변수: %s", comm_cols)

    # 자치구 단위 상관분석
    logger.info("\n--- 자치구 단위 상관분석 ---")
    corr_results = run_full_correlation_analysis(
        gu_df, tree_cols, comm_cols,
        covariates=["area_km2"] if "area_km2" in gu_df.columns else None,
    )

    # 자치구 단위 회귀분석 (첫 번째 상권 변수 기준)
    if comm_cols:
        logger.info("\n--- 자치구 단위 회귀분석 (종속변수: %s) ---", comm_cols[0])
        reg_results = run_full_regression_analysis(
            gu_df,
            y_col=comm_cols[0],
            tree_cols=tree_cols,
            control_cols=["area_km2"] if "area_km2" in gu_df.columns else None,
        )

        logger.info("\n기본모형:\n%s", reg_results["base_model"].full_summary)
        logger.info("\nVIF:\n%s", reg_results["vif"].to_string())

    # ── 분석가 검토 포인트 ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("[보고] 분석 완료 — 분석가 해석 및 방향 논의 필요")
    pearson_corr, pearson_pval = corr_results["pearson_matrix"]
    logger.info("Pearson 상관행렬:\n%s", pearson_corr.to_string())
    logger.info("p-value 행렬:\n%s", pearson_pval.to_string())
    logger.info("=" * 60)


# ── Step 4: 시각화 ────────────────────────────────────────

def step_visualize():
    """차트 및 지도 생성."""
    from src.visualization.charts import (
        scatter_with_regression, correlation_heatmap,
        boxplot_by_quartile, bar_chart_by_gu,
    )
    from src.analysis.correlation import correlation_matrix

    logger.info("=" * 60)
    logger.info("STEP 4: 시각화 시작")
    logger.info("=" * 60)

    gu_df = pd.read_csv(DATA_PROCESSED / "gu_level.csv")

    tree_cols = [c for c in gu_df.columns if any(
        k in c.lower() for k in ["tree", "park", "green"]
    )]
    comm_cols = [c for c in gu_df.columns if any(
        k in c.lower() for k in ["commercial", "store", "sales", "pop"]
    )]

    if not tree_cols or not comm_cols:
        logger.error("시각화할 변수를 찾지 못했습니다.")
        return

    # 산점도
    for tc in tree_cols[:2]:
        for cc in comm_cols[:2]:
            scatter_with_regression(
                gu_df, tc, cc,
                title=f"{tc} vs {cc}",
                save_name=f"scatter_{tc}_vs_{cc}",
            )

    # 상관 히트맵
    corr, pval = correlation_matrix(gu_df, tree_cols, comm_cols, "pearson")
    correlation_heatmap(corr, pval, title="나무-상권 Pearson 상관행렬", save_name="corr_heatmap")

    # 박스플롯
    if tree_cols and comm_cols:
        boxplot_by_quartile(
            gu_df, tree_cols[0], comm_cols[0],
            title=f"{comm_cols[0]} by {tree_cols[0]} 사분위",
            save_name=f"boxplot_{tree_cols[0]}_{comm_cols[0]}",
        )

    # 자치구별 막대그래프
    if "SIG_KOR_NM" in gu_df.columns:
        bar_chart_by_gu(
            gu_df, "SIG_KOR_NM",
            value_cols=tree_cols[:1] + comm_cols[:1],
            title="자치구별 나무밀도 vs 상권 지표",
            sort_by=tree_cols[0],
            save_name="bar_gu_comparison",
        )

    logger.info("시각화 완료: output/figures/ 디렉토리 확인")


# ── 유틸리티 ──────────────────────────────────────────────

def _detect_col(df: pd.DataFrame, candidates: list[str]) -> str:
    """DataFrame에서 후보 컬럼명 중 실제 존재하는 것을 반환."""
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"컬럼을 찾을 수 없음. 후보: {candidates}, 실제: {list(df.columns)[:10]}")


# ── 메인 ──────────────────────────────────────────────────

def main():
    setup_logging()

    parser = argparse.ArgumentParser(description="서울시 나무-상권 상관관계 분석")
    parser.add_argument(
        "--step",
        choices=["collect", "preprocess", "analyze", "visualize", "all"],
        default="all",
        help="실행할 단계 (기본: all)",
    )
    args = parser.parse_args()

    steps = {
        "collect": step_collect,
        "preprocess": step_preprocess,
        "analyze": step_analyze,
        "visualize": step_visualize,
    }

    if args.step == "all":
        for name, func in steps.items():
            logger.info("\n\n>>> %s 단계 실행 <<<\n", name.upper())
            func()
    else:
        steps[args.step]()


if __name__ == "__main__":
    main()
