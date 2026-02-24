"""지도 시각화 모듈.

단계구분도(Choropleth), 포인트 오버레이 지도.
"""

import logging
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from config.settings import OUTPUT_FIGURES

logger = logging.getLogger(__name__)

# 서울 중심 좌표
SEOUL_CENTER = [37.5665, 126.9780]

plt.rcParams["axes.unicode_minus"] = False
for font_name in ["AppleGothic", "NanumGothic", "Malgun Gothic"]:
    if any(font_name in f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = font_name
        break


def choropleth_map(
    gdf: gpd.GeoDataFrame,
    value_col: str,
    name_col: str = "SIG_KOR_NM",
    title: str = "",
    cmap: str = "YlGn",
    save_name: str | None = None,
) -> plt.Figure:
    """자치구 단계구분도 (정적)."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    gdf.plot(
        column=value_col,
        cmap=cmap,
        linewidth=0.8,
        edgecolor="0.5",
        legend=True,
        legend_kwds={"label": value_col, "orientation": "horizontal", "shrink": 0.6},
        ax=ax,
    )

    # 자치구명 라벨
    for _, row in gdf.iterrows():
        centroid = row.geometry.centroid
        ax.annotate(
            row[name_col],
            xy=(centroid.x, centroid.y),
            ha="center", fontsize=7,
        )

    ax.set_title(title or value_col, fontsize=14)
    ax.set_axis_off()
    plt.tight_layout()

    if save_name:
        OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
        filepath = OUTPUT_FIGURES / f"{save_name}.png"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.info("지도 저장: %s", filepath)
        plt.close(fig)

    return fig


def dual_choropleth(
    gdf: gpd.GeoDataFrame,
    col_left: str,
    col_right: str,
    name_col: str = "SIG_KOR_NM",
    title_left: str = "",
    title_right: str = "",
    save_name: str | None = None,
) -> plt.Figure:
    """이중 단계구분도: 나무 vs 상권 비교."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    gdf.plot(column=col_left, cmap="YlGn", linewidth=0.8,
             edgecolor="0.5", legend=True, ax=ax1)
    ax1.set_title(title_left or col_left, fontsize=13)
    ax1.set_axis_off()

    gdf.plot(column=col_right, cmap="OrRd", linewidth=0.8,
             edgecolor="0.5", legend=True, ax=ax2)
    ax2.set_title(title_right or col_right, fontsize=13)
    ax2.set_axis_off()

    # 자치구명 라벨
    for _, row in gdf.iterrows():
        c = row.geometry.centroid
        ax1.annotate(row[name_col], xy=(c.x, c.y), ha="center", fontsize=6)
        ax2.annotate(row[name_col], xy=(c.x, c.y), ha="center", fontsize=6)

    plt.tight_layout()

    if save_name:
        OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
        filepath = OUTPUT_FIGURES / f"{save_name}.png"
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        logger.info("이중 지도 저장: %s", filepath)
        plt.close(fig)

    return fig


def interactive_overlay_map(
    tree_gdf: gpd.GeoDataFrame | None = None,
    commercial_gdf: gpd.GeoDataFrame | None = None,
    gu_gdf: gpd.GeoDataFrame | None = None,
    tree_lat_col: str = "LAT",
    tree_lon_col: str = "LNG",
    save_name: str | None = None,
) -> folium.Map:
    """포인트 오버레이 인터랙티브 지도.

    - 자치구 경계 (배경)
    - 가로수 위치 (초록 점)
    - 상권 위치 (주황 마커)
    """
    m = folium.Map(location=SEOUL_CENTER, zoom_start=11, tiles="CartoDB positron")

    # 자치구 경계
    if gu_gdf is not None:
        folium.GeoJson(
            gu_gdf.to_crs("EPSG:4326").__geo_interface__,
            name="자치구 경계",
            style_function=lambda x: {
                "fillColor": "transparent",
                "color": "#333333",
                "weight": 1.5,
            },
        ).add_to(m)

    # 가로수 (클러스터링)
    if tree_gdf is not None and len(tree_gdf) > 0:
        from folium.plugins import MarkerCluster
        tree_cluster = MarkerCluster(name="가로수").add_to(m)
        # 성능을 위해 샘플링 (전체 데이터가 수십만 건일 수 있음)
        sample = tree_gdf.sample(min(5000, len(tree_gdf)), random_state=42)
        for _, row in sample.iterrows():
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=2,
                color="green",
                fill=True,
                fill_opacity=0.5,
            ).add_to(tree_cluster)

    # 상권
    if commercial_gdf is not None and len(commercial_gdf) > 0:
        comm_group = folium.FeatureGroup(name="상권").add_to(m)
        for _, row in commercial_gdf.iterrows():
            name = row.get("TRDAR_CD_NM", "상권")
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=5,
                color="orange",
                fill=True,
                fill_opacity=0.7,
                popup=str(name),
            ).add_to(comm_group)

    folium.LayerControl().add_to(m)

    if save_name:
        OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
        filepath = OUTPUT_FIGURES / f"{save_name}.html"
        m.save(str(filepath))
        logger.info("인터랙티브 지도 저장: %s", filepath)

    return m
