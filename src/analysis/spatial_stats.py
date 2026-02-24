"""공간통계 분석 모듈.

Moran's I (공간 자기상관), 공간 회귀 모형.
"""

import logging

import numpy as np
import geopandas as gpd
from libpysal.weights import Queen
from esda.moran import Moran

logger = logging.getLogger(__name__)


def morans_i(
    gdf: gpd.GeoDataFrame,
    variable_col: str,
) -> dict:
    """Moran's I 공간 자기상관 검정.

    양수: 유사한 값끼리 군집 (클러스터링)
    0: 무작위 분포
    음수: 다른 값끼리 인접 (분산)

    Args:
        gdf: 자치구 경계 GeoDataFrame.
        variable_col: 분석 변수 컬럼명.

    Returns:
        {"I": float, "p_value": float, "z_score": float, "interpretation": str}
    """
    clean = gdf.dropna(subset=[variable_col])

    if len(clean) < 5:
        logger.warning("Moran's I: 데이터 부족 (n=%d)", len(clean))
        return {}

    w = Queen.from_dataframe(clean)
    w.transform = "R"  # row-standardize

    mi = Moran(clean[variable_col].values, w)

    if mi.p_sim < 0.05:
        if mi.I > 0:
            interp = "유의한 양의 공간 자기상관 (클러스터링 패턴)"
        else:
            interp = "유의한 음의 공간 자기상관 (분산 패턴)"
    else:
        interp = "공간 자기상관 통계적으로 유의하지 않음"

    result = {
        "variable": variable_col,
        "I": mi.I,
        "expected_I": mi.EI,
        "p_value": mi.p_sim,
        "z_score": mi.z_sim,
        "interpretation": interp,
    }

    logger.info(
        "[Moran's I] %s: I=%.4f, p=%.4f → %s",
        variable_col, mi.I, mi.p_sim, interp,
    )
    return result


def run_spatial_autocorrelation(
    gdf: gpd.GeoDataFrame,
    columns: list[str],
) -> list[dict]:
    """여러 변수에 대해 Moran's I 검정 실행."""
    results = []
    for col in columns:
        if col in gdf.columns:
            result = morans_i(gdf, col)
            if result:
                results.append(result)
    return results
