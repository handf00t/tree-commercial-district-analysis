"""통계 차트 시각화 모듈.

산점도, 상관 히트맵, 박스플롯, 막대그래프.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import pandas as pd
import numpy as np

from config.settings import OUTPUT_FIGURES

logger = logging.getLogger(__name__)

# 한글 폰트 설정
plt.rcParams["axes.unicode_minus"] = False
# macOS 기본 한글 폰트
for font_name in ["AppleGothic", "NanumGothic", "Malgun Gothic"]:
    if any(font_name in f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = font_name
        break


def scatter_with_regression(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hue_col: str | None = None,
    title: str | None = None,
    save_name: str | None = None,
) -> plt.Figure:
    """산점도 + 회귀선."""
    fig, ax = plt.subplots(figsize=(10, 7))

    if hue_col and hue_col in df.columns:
        sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, alpha=0.6, ax=ax)
    else:
        sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.6, ax=ax)

    # 전체 회귀선
    sns.regplot(data=df, x=x_col, y=y_col, scatter=False,
                line_kws={"color": "red", "linewidth": 2}, ci=95, ax=ax)

    ax.set_title(title or f"{x_col} vs {y_col}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    plt.tight_layout()

    if save_name:
        _save_figure(fig, save_name)
    return fig


def correlation_heatmap(
    corr_matrix: pd.DataFrame,
    pval_matrix: pd.DataFrame | None = None,
    title: str = "상관계수 행렬",
    save_name: str | None = None,
) -> plt.Figure:
    """상관 히트맵 (유의성 표시 포함)."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # 유의성 마커 생성
    annot = corr_matrix.round(3).astype(str)
    if pval_matrix is not None:
        for i in corr_matrix.index:
            for j in corr_matrix.columns:
                p = float(pval_matrix.loc[i, j])
                r = float(corr_matrix.loc[i, j])
                stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                annot.loc[i, j] = f"{r:.3f}{stars}"

    sns.heatmap(
        corr_matrix.astype(float),
        annot=annot,
        fmt="",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(title)
    plt.tight_layout()

    if save_name:
        _save_figure(fig, save_name)
    return fig


def boxplot_by_quartile(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    n_groups: int = 4,
    title: str | None = None,
    save_name: str | None = None,
) -> plt.Figure:
    """변수를 사분위로 나눠 박스플롯 비교."""
    fig, ax = plt.subplots(figsize=(10, 7))

    df = df.copy()
    labels = [f"Q{i+1}" for i in range(n_groups)]
    df["quartile"] = pd.qcut(df[group_col], q=n_groups, labels=labels, duplicates="drop")

    sns.boxplot(data=df, x="quartile", y=value_col, ax=ax)
    ax.set_title(title or f"{value_col} by {group_col} 사분위")
    ax.set_xlabel(f"{group_col} 사분위")
    ax.set_ylabel(value_col)
    plt.tight_layout()

    if save_name:
        _save_figure(fig, save_name)
    return fig


def bar_chart_by_gu(
    df: pd.DataFrame,
    gu_col: str,
    value_cols: list[str],
    title: str = "자치구별 비교",
    sort_by: str | None = None,
    save_name: str | None = None,
) -> plt.Figure:
    """자치구별 막대그래프."""
    if sort_by:
        df = df.sort_values(sort_by, ascending=False)

    n_vars = len(value_cols)
    fig, axes = plt.subplots(n_vars, 1, figsize=(14, 5 * n_vars), sharex=True)
    if n_vars == 1:
        axes = [axes]

    for ax, col in zip(axes, value_cols):
        colors = sns.color_palette("viridis", len(df))
        ax.barh(df[gu_col], df[col], color=colors)
        ax.set_xlabel(col)
        ax.invert_yaxis()

    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()

    if save_name:
        _save_figure(fig, save_name)
    return fig


def _save_figure(fig: plt.Figure, name: str) -> Path:
    """차트를 output/figures/에 저장."""
    OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
    filepath = OUTPUT_FIGURES / f"{name}.png"
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    logger.info("차트 저장: %s", filepath)
    plt.close(fig)
    return filepath
