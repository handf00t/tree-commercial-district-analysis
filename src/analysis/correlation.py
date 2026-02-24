"""상관분석 모듈.

Pearson, Spearman 상관계수 및 편상관 분석.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
import pingouin as pg

logger = logging.getLogger(__name__)


@dataclass
class CorrelationResult:
    """상관분석 결과."""
    method: str
    var_x: str
    var_y: str
    coefficient: float
    p_value: float
    n: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def __str__(self) -> str:
        sig = "*" if self.significant else ""
        return (
            f"[{self.method}] {self.var_x} vs {self.var_y}: "
            f"r={self.coefficient:.4f}, p={self.p_value:.4f}{sig} (n={self.n})"
        )


def pearson_correlation(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> CorrelationResult:
    """Pearson 상관계수 계산."""
    clean = df[[x_col, y_col]].dropna()
    r, p = stats.pearsonr(clean[x_col], clean[y_col])
    result = CorrelationResult("Pearson", x_col, y_col, r, p, len(clean))
    logger.info(str(result))
    return result


def spearman_correlation(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> CorrelationResult:
    """Spearman 순위 상관계수 계산."""
    clean = df[[x_col, y_col]].dropna()
    rho, p = stats.spearmanr(clean[x_col], clean[y_col])
    result = CorrelationResult("Spearman", x_col, y_col, rho, p, len(clean))
    logger.info(str(result))
    return result


def correlation_matrix(
    df: pd.DataFrame,
    tree_cols: list[str],
    commercial_cols: list[str],
    method: str = "pearson",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """나무 변수 × 상권 변수 상관 행렬 및 p-value 행렬 생성.

    Returns:
        (상관계수 행렬, p-value 행렬)
    """
    all_cols = tree_cols + commercial_cols
    clean = df[all_cols].dropna()

    n = len(tree_cols)
    m = len(commercial_cols)
    corr_matrix = pd.DataFrame(index=tree_cols, columns=commercial_cols, dtype=float)
    pval_matrix = pd.DataFrame(index=tree_cols, columns=commercial_cols, dtype=float)

    func = stats.pearsonr if method == "pearson" else stats.spearmanr

    for tree_col in tree_cols:
        for comm_col in commercial_cols:
            r, p = func(clean[tree_col], clean[comm_col])
            corr_matrix.loc[tree_col, comm_col] = r
            pval_matrix.loc[tree_col, comm_col] = p

    logger.info("상관 행렬 생성: %dx%d (%s), n=%d", n, m, method, len(clean))
    return corr_matrix, pval_matrix


def partial_correlation(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    covariates: list[str],
) -> dict:
    """편상관분석: 통제변수의 영향을 제거한 순수 상관.

    Args:
        df: 데이터프레임.
        x_col: 독립변수 (예: 나무 밀도).
        y_col: 종속변수 (예: 매출).
        covariates: 통제변수 리스트 (예: 인구밀도, 면적).

    Returns:
        pingouin partial_corr 결과 dict.
    """
    clean = df[[x_col, y_col] + covariates].dropna()

    if len(clean) < len(covariates) + 3:
        logger.warning("편상관 분석에 충분한 데이터 없음: n=%d", len(clean))
        return {}

    result = pg.partial_corr(
        data=clean,
        x=x_col,
        y=y_col,
        covar=covariates,
    )

    logger.info(
        "[편상관] %s vs %s (통제: %s): r=%.4f, p=%.4f, n=%d",
        x_col, y_col, covariates,
        result["r"].values[0],
        result["p-val"].values[0],
        result["n"].values[0],
    )
    return result.to_dict("records")[0]


def run_full_correlation_analysis(
    df: pd.DataFrame,
    tree_cols: list[str],
    commercial_cols: list[str],
    covariates: list[str] | None = None,
) -> dict:
    """전체 상관분석 실행.

    Returns:
        {
            "pearson_matrix": (corr, pval),
            "spearman_matrix": (corr, pval),
            "pairwise": [CorrelationResult, ...],
            "partial": [{...}, ...],
        }
    """
    results = {
        "pearson_matrix": correlation_matrix(df, tree_cols, commercial_cols, "pearson"),
        "spearman_matrix": correlation_matrix(df, tree_cols, commercial_cols, "spearman"),
        "pairwise": [],
        "partial": [],
    }

    # 주요 쌍별 상관
    for tc in tree_cols:
        for cc in commercial_cols:
            results["pairwise"].append(pearson_correlation(df, tc, cc))
            results["pairwise"].append(spearman_correlation(df, tc, cc))

    # 편상관 (통제변수가 있을 때)
    if covariates:
        for tc in tree_cols:
            for cc in commercial_cols:
                pc = partial_correlation(df, tc, cc, covariates)
                if pc:
                    results["partial"].append(pc)

    # 요약
    sig_count = sum(1 for r in results["pairwise"] if r.significant)
    total = len(results["pairwise"])
    logger.info("상관분석 완료: %d/%d 유의 (p<0.05)", sig_count, total)

    return results
