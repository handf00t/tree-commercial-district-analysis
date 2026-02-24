"""회귀분석 모듈.

OLS 다중회귀, 로그변환 모형.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

logger = logging.getLogger(__name__)


@dataclass
class RegressionSummary:
    """회귀분석 요약 결과."""
    model_name: str
    r_squared: float
    adj_r_squared: float
    f_stat: float
    f_pvalue: float
    n_obs: int
    coefficients: pd.DataFrame  # coef, std_err, t, p, ci_low, ci_high
    full_summary: str


def ols_regression(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    model_name: str = "OLS",
) -> RegressionSummary:
    """OLS 다중회귀분석.

    Args:
        df: 데이터프레임.
        y_col: 종속변수 (예: 매출, 점포수).
        x_cols: 독립변수 리스트 (예: 나무밀도, 녹지율, 공원면적).
        model_name: 모형 이름.

    Returns:
        RegressionSummary.
    """
    clean = df[[y_col] + x_cols].dropna()
    X = sm.add_constant(clean[x_cols])
    y = clean[y_col]

    model = sm.OLS(y, X).fit()

    coef_df = pd.DataFrame({
        "coef": model.params,
        "std_err": model.bse,
        "t_stat": model.tvalues,
        "p_value": model.pvalues,
        "ci_low": model.conf_int()[0],
        "ci_high": model.conf_int()[1],
    })

    result = RegressionSummary(
        model_name=model_name,
        r_squared=model.rsquared,
        adj_r_squared=model.rsquared_adj,
        f_stat=model.fvalue,
        f_pvalue=model.f_pvalue,
        n_obs=int(model.nobs),
        coefficients=coef_df,
        full_summary=str(model.summary()),
    )

    logger.info(
        "[%s] R²=%.4f, Adj.R²=%.4f, F=%.2f (p=%.4f), n=%d",
        model_name, result.r_squared, result.adj_r_squared,
        result.f_stat, result.f_pvalue, result.n_obs,
    )
    return result


def log_regression(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    log_y: bool = True,
    log_x: bool = False,
) -> RegressionSummary:
    """로그변환 회귀분석.

    Args:
        log_y: 종속변수 로그변환 여부.
        log_x: 독립변수 로그변환 여부.
    """
    clean = df[[y_col] + x_cols].dropna()

    # 0 이하 값은 로그변환 불가 → 제거
    if log_y:
        clean = clean[clean[y_col] > 0]
    if log_x:
        for col in x_cols:
            clean = clean[clean[col] > 0]

    y = np.log(clean[y_col]) if log_y else clean[y_col]
    X = clean[x_cols]
    if log_x:
        X = np.log(X)
    X = sm.add_constant(X)

    model_type = []
    if log_y:
        model_type.append("log(Y)")
    if log_x:
        model_type.append("log(X)")
    name = f"OLS ({' ~ '.join(model_type)})" if model_type else "OLS"

    model = sm.OLS(y, X).fit()

    coef_df = pd.DataFrame({
        "coef": model.params,
        "std_err": model.bse,
        "t_stat": model.tvalues,
        "p_value": model.pvalues,
        "ci_low": model.conf_int()[0],
        "ci_high": model.conf_int()[1],
    })

    return RegressionSummary(
        model_name=name,
        r_squared=model.rsquared,
        adj_r_squared=model.rsquared_adj,
        f_stat=model.fvalue,
        f_pvalue=model.f_pvalue,
        n_obs=int(model.nobs),
        coefficients=coef_df,
        full_summary=str(model.summary()),
    )


def compute_vif(df: pd.DataFrame, x_cols: list[str]) -> pd.DataFrame:
    """분산팽창인수(VIF) 계산으로 다중공선성 진단.

    VIF > 10이면 심각한 다중공선성 존재.
    """
    clean = df[x_cols].dropna()
    X = sm.add_constant(clean)

    vif_data = pd.DataFrame({
        "variable": x_cols,
        "VIF": [
            variance_inflation_factor(X.values, i + 1)
            for i in range(len(x_cols))
        ],
    })

    high_vif = vif_data[vif_data["VIF"] > 10]
    if len(high_vif) > 0:
        logger.warning("다중공선성 주의 (VIF > 10):\n%s", high_vif)

    return vif_data


def run_full_regression_analysis(
    df: pd.DataFrame,
    y_col: str,
    tree_cols: list[str],
    control_cols: list[str] | None = None,
) -> dict:
    """전체 회귀분석 실행.

    Returns:
        {
            "base_model": RegressionSummary,       # 나무 변수만
            "full_model": RegressionSummary,       # 나무 + 통제변수
            "log_model": RegressionSummary,        # 로그변환
            "vif": pd.DataFrame,
        }
    """
    results = {}

    # 기본 모형: 나무 변수만
    results["base_model"] = ols_regression(
        df, y_col, tree_cols, model_name="기본모형 (나무 변수만)"
    )

    # 전체 모형: 나무 + 통제변수
    if control_cols:
        all_x = tree_cols + control_cols
        results["full_model"] = ols_regression(
            df, y_col, all_x, model_name="전체모형 (나무 + 통제변수)"
        )
        results["vif"] = compute_vif(df, all_x)
    else:
        results["vif"] = compute_vif(df, tree_cols)

    # 로그변환 모형
    results["log_model"] = log_regression(
        df, y_col, tree_cols, log_y=True, log_x=False,
    )

    return results
