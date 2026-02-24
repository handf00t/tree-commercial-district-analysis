"""
공원 근접성 vs 점포당 매출 분석
Parks proximity vs Per-store sales analysis
"""
import json
import re
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import stats
from shapely.geometry import Point
from shapely import STRtree

warnings.filterwarnings("ignore")
np.set_printoptions(suppress=True)
pd.set_option("display.float_format", "{:,.0f}".format)

BASE = Path("/Users/ashleyson/Products/tree-commercial-district-analysis")

# ──────────────────────────────────────────────────────────────
# 1. LOAD & TRANSFORM DATA
# ──────────────────────────────────────────────────────────────
print("=" * 70)
print("  데이터 로딩 및 좌표 변환")
print("=" * 70)

# --- Parks ---
with open(BASE / "data/raw/parks/park_info.json", encoding="utf-8") as f:
    parks_raw = json.load(f)

parks = []
for p in parks_raw:
    try:
        x = float(p["XCRD"])
        y = float(p["YCRD"])
        if 126.0 < x < 128.0 and 37.0 < y < 38.0:
            # Parse AREA
            area_str = p.get("AREA", "")
            area_val = np.nan
            m = re.match(r"([\d.]+)\s*[㎡m²]", area_str.replace(",", ""))
            if m:
                area_val = float(m.group(1))
            parks.append({"PARK_NM": p["PARK_NM"], "lon": x, "lat": y, "AREA": area_val})
    except (ValueError, TypeError, KeyError):
        continue

parks_df = pd.DataFrame(parks)
# WGS84 -> EPSG:32652
t_4326_to_32652 = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True)
px, py = t_4326_to_32652.transform(parks_df["lon"].values, parks_df["lat"].values)
parks_gdf = gpd.GeoDataFrame(
    parks_df, geometry=[Point(x, y) for x, y in zip(px, py)], crs="EPSG:32652"
)
print(f"  공원: {len(parks_gdf)}개 로드 (좌표 유효)")
print(f"  공원 면적 유효: {parks_gdf['AREA'].notna().sum()}개")

# --- Commercial Areas ---
with open(BASE / "data/raw/commercial_districts/commercial_area.json", encoding="utf-8") as f:
    ca_raw = json.load(f)

ca_df = pd.DataFrame(ca_raw)
ca_df["XCNTS_VALUE"] = pd.to_numeric(ca_df["XCNTS_VALUE"], errors="coerce")
ca_df["YDNTS_VALUE"] = pd.to_numeric(ca_df["YDNTS_VALUE"], errors="coerce")
ca_df = ca_df.dropna(subset=["XCNTS_VALUE", "YDNTS_VALUE"])

# EPSG:5181 -> EPSG:4326 -> EPSG:32652
t_5181_to_32652 = Transformer.from_crs("EPSG:5181", "EPSG:32652", always_xy=True)
cx, cy = t_5181_to_32652.transform(ca_df["XCNTS_VALUE"].values, ca_df["YDNTS_VALUE"].values)
ca_gdf = gpd.GeoDataFrame(
    ca_df, geometry=[Point(x, y) for x, y in zip(cx, cy)], crs="EPSG:32652"
)
print(f"  상권: {len(ca_gdf)}개 로드")

# --- Street Trees ---
with open(BASE / "data/raw/street_trees/street_trees.json", encoding="utf-8") as f:
    trees_raw = json.load(f)

trees = []
for t in trees_raw:
    try:
        lat = float(t["LAT"])
        lon = float(t["LOT"])
        cw = float(t.get("ASCTL_BRETH", 0) or 0)
        if 37.4 <= lat <= 37.7 and 126.7 <= lon <= 127.2 and 0 < cw <= 20:
            trees.append({"lat": lat, "lon": lon, "crown_width": cw})
    except (ValueError, TypeError):
        continue

trees_df = pd.DataFrame(trees)
tx, ty = t_4326_to_32652.transform(trees_df["lon"].values, trees_df["lat"].values)
trees_gdf = gpd.GeoDataFrame(
    trees_df, geometry=[Point(x, y) for x, y in zip(tx, ty)], crs="EPSG:32652"
)
print(f"  가로수: {len(trees_gdf)}개 로드 (유효 필터 후)")

# --- Sales & Stores ---
sales = pd.read_csv(BASE / "data/raw/commercial_districts/sales_2024.csv", encoding="euc-kr")
stores = pd.read_csv(BASE / "data/raw/commercial_districts/stores_2024.csv", encoding="euc-kr")
print(f"  매출: {len(sales)} rows, 점포: {len(stores)} rows")

# ──────────────────────────────────────────────────────────────
# 2. SPATIAL JOIN: 500m buffer features
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  공간 연산: 500m 버퍼 기반 피처 계산")
print("=" * 70)

BUFFER = 500  # meters

# Build STRtree for parks
park_tree = STRtree(parks_gdf.geometry.values)
park_geoms = parks_gdf.geometry.values

# Build STRtree for trees
tree_strtree = STRtree(trees_gdf.geometry.values)
tree_geoms = trees_gdf.geometry.values

results = []
for idx, row in ca_gdf.iterrows():
    pt = row.geometry
    buf = pt.buffer(BUFFER)

    # Parks within 500m
    park_idxs = park_tree.query(buf)
    nearby_parks = [i for i in park_idxs if pt.distance(park_geoms[i]) <= BUFFER]
    park_count = len(nearby_parks)

    # Nearest park distance
    if len(parks_gdf) > 0:
        dists = np.array([pt.distance(pg) for pg in park_geoms])
        nearest_park_dist = dists.min()
    else:
        nearest_park_dist = np.nan

    # Trees within 500m
    tree_idxs = tree_strtree.query(buf)
    nearby_trees = [i for i in tree_idxs if pt.distance(tree_geoms[i]) <= BUFFER]
    tree_count = len(nearby_trees)
    mean_crown = (
        trees_gdf.iloc[nearby_trees]["crown_width"].mean() if nearby_trees else 0
    )

    results.append({
        "TRDAR_CD": row["TRDAR_CD"],
        "TRDAR_SE_CD_NM": row["TRDAR_SE_CD_NM"],
        "TRDAR_CD_NM": row.get("TRDAR_CD_NM", ""),
        "park_count_500m": park_count,
        "has_park": park_count > 0,
        "nearest_park_dist": nearest_park_dist,
        "tree_count_500m": tree_count,
        "mean_crown_500m": mean_crown,
    })

spatial_df = pd.DataFrame(results)
spatial_df["TRDAR_CD"] = spatial_df["TRDAR_CD"].astype(str)

print(f"  공간 피처 계산 완료: {len(spatial_df)}개 상권")
print(f"  공원 500m 이내 상권: {spatial_df['has_park'].sum()}개 ({spatial_df['has_park'].mean()*100:.1f}%)")
print(f"  공원 수 분포: min={spatial_df['park_count_500m'].min()}, "
      f"max={spatial_df['park_count_500m'].max()}, "
      f"mean={spatial_df['park_count_500m'].mean():.2f}")
print(f"  가로수 수 분포: min={spatial_df['tree_count_500m'].min()}, "
      f"max={spatial_df['tree_count_500m'].max()}, "
      f"mean={spatial_df['tree_count_500m'].mean():.1f}")

# ──────────────────────────────────────────────────────────────
# 3. PER-STORE SALES CALCULATION
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  점포당 매출 계산")
print("=" * 70)

# Industry groups
FOOD = ["한식음식점", "중식음식점", "일식음식점", "양식음식점", "분식전문점", "패스트푸드점", "치킨전문점"]
CAFE = ["커피-음료", "제과점"]
BAR = ["호프-간이주점"]
ALL_INDUSTRIES = FOOD + CAFE + BAR

# Filter to target industries
sales_f = sales[sales["서비스_업종_코드_명"].isin(ALL_INDUSTRIES)].copy()
stores_f = stores[stores["서비스_업종_코드_명"].isin(ALL_INDUSTRIES)].copy()

# Merge on 상권_코드 + 서비스_업종_코드_명 + 기준_년분기_코드
merged = pd.merge(
    sales_f[["기준_년분기_코드", "상권_코드", "서비스_업종_코드_명", "당월_매출_금액", "당월_매출_건수"]],
    stores_f[["기준_년분기_코드", "상권_코드", "서비스_업종_코드_명", "점포_수"]],
    on=["기준_년분기_코드", "상권_코드", "서비스_업종_코드_명"],
    how="inner",
)
merged = merged[merged["점포_수"] > 0].copy()
merged["per_store_sales"] = merged["당월_매출_금액"] / merged["점포_수"]

print(f"  매출-점포 병합: {len(merged)} rows (점포>0)")

# Assign industry group
def assign_group(name):
    if name in FOOD:
        return "food"
    elif name in CAFE:
        return "cafe"
    elif name in BAR:
        return "bar"
    return None

merged["industry_group"] = merged["서비스_업종_코드_명"].map(assign_group)

# Average across 4 quarters per district per industry
avg_sales = (
    merged.groupby(["상권_코드", "서비스_업종_코드_명", "industry_group"])
    .agg(per_store_sales=("per_store_sales", "mean"))
    .reset_index()
)

# Also aggregate to district x industry_group level
avg_by_group = (
    merged.groupby(["상권_코드", "industry_group"])
    .agg(per_store_sales=("per_store_sales", "mean"))
    .reset_index()
)

# Overall average per district
avg_overall = (
    merged.groupby(["상권_코드"])
    .agg(per_store_sales=("per_store_sales", "mean"))
    .reset_index()
)

avg_by_group["상권_코드"] = avg_by_group["상권_코드"].astype(str)
avg_overall["상권_코드"] = avg_overall["상권_코드"].astype(str)

print(f"  업종그룹별 상권 평균: {len(avg_by_group)} rows")
print(f"  전체 상권 평균: {len(avg_overall)} rows")

# Merge with spatial features
df_group = pd.merge(avg_by_group, spatial_df, left_on="상권_코드", right_on="TRDAR_CD", how="inner")
df_overall = pd.merge(avg_overall, spatial_df, left_on="상권_코드", right_on="TRDAR_CD", how="inner")

print(f"  공간 병합 후 업종그룹별: {len(df_group)} rows")
print(f"  공간 병합 후 전체: {len(df_overall)} rows")

# ──────────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ──────────────────────────────────────────────────────────────
def sig_marker(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "n.s."

def fmt_money(x):
    """Format as 만원"""
    return f"{x/10000:,.0f}만원"

def print_distribution(series, label):
    print(f"    {label}: N={len(series)}, median={fmt_money(series.median())}, "
          f"mean={fmt_money(series.mean())}, Q25={fmt_money(series.quantile(0.25))}, "
          f"Q75={fmt_money(series.quantile(0.75))}")

def mann_whitney_test(g1, g2, label=""):
    if len(g1) < 5 or len(g2) < 5:
        print(f"    {label} 표본 부족 (N1={len(g1)}, N2={len(g2)})")
        return
    stat, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    ratio = g1.median() / g2.median() if g2.median() > 0 else np.nan
    print(f"    Mann-Whitney U: U={stat:,.0f}, p={p:.4e} {sig_marker(p)}")
    print(f"    공원O 중앙값 / 공원X 중앙값 = {ratio:.3f}")

def spearman_test(x, y, label=""):
    mask = x.notna() & y.notna()
    x2, y2 = x[mask], y[mask]
    if len(x2) < 10:
        print(f"    {label} 표본 부족 (N={len(x2)})")
        return
    r, p = stats.spearmanr(x2, y2)
    print(f"    {label}: rho={r:.4f}, p={p:.4e} {sig_marker(p)}, N={len(x2)}")


# ══════════════════════════════════════════════════════════════
# A. 공원 유무(binary) vs 점포당 매출 분포
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  A. 공원 유무(has_park) vs 점포당 매출 분포")
print("=" * 70)

for grp in ["food", "cafe", "bar", "overall"]:
    print(f"\n  ── {grp.upper()} ──")
    if grp == "overall":
        data = df_overall
    else:
        data = df_group[df_group["industry_group"] == grp]

    park_yes = data[data["has_park"] == True]["per_store_sales"]
    park_no = data[data["has_park"] == False]["per_store_sales"]

    print_distribution(park_yes, "공원O")
    print_distribution(park_no, "공원X")
    mann_whitney_test(park_yes, park_no)


# ══════════════════════════════════════════════════════════════
# B. 공원 수(500m) vs 점포당 매출 (Spearman)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  B. 공원 수(park_count_500m) vs 점포당 매출 (Spearman)")
print("=" * 70)

for grp in ["food", "cafe", "bar", "overall"]:
    if grp == "overall":
        data = df_overall
    else:
        data = df_group[df_group["industry_group"] == grp]
    spearman_test(data["park_count_500m"], data["per_store_sales"], label=grp.upper())


# ══════════════════════════════════════════════════════════════
# C. 최근접 공원 거리 vs 점포당 매출 (Spearman)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  C. 최근접 공원 거리(nearest_park_dist) vs 점포당 매출 (Spearman)")
print("      (음수 = 가까울수록 매출 높음)")
print("=" * 70)

for grp in ["food", "cafe", "bar", "overall"]:
    if grp == "overall":
        data = df_overall
    else:
        data = df_group[df_group["industry_group"] == grp]
    spearman_test(data["nearest_park_dist"], data["per_store_sales"], label=grp.upper())


# ══════════════════════════════════════════════════════════════
# D. 골목상권만 반복
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  D. 골목상권만 (TRDAR_SE_CD_NM == '골목상권')")
print("=" * 70)

df_group_alley = df_group[df_group["TRDAR_SE_CD_NM"] == "골목상권"]
df_overall_alley = df_overall[df_overall["TRDAR_SE_CD_NM"] == "골목상권"]

print(f"\n  골목상권 업종별 N: {len(df_group_alley)}, 전체 N: {len(df_overall_alley)}")

print("\n  ── D-A. 공원 유무 vs 점포당 매출 (골목상권) ──")
for grp in ["food", "cafe", "bar", "overall"]:
    print(f"\n  ── {grp.upper()} (골목상권) ──")
    if grp == "overall":
        data = df_overall_alley
    else:
        data = df_group_alley[df_group_alley["industry_group"] == grp]

    park_yes = data[data["has_park"] == True]["per_store_sales"]
    park_no = data[data["has_park"] == False]["per_store_sales"]

    print_distribution(park_yes, "공원O")
    print_distribution(park_no, "공원X")
    mann_whitney_test(park_yes, park_no)

print("\n  ── D-B. 공원 수 vs 점포당 매출 (골목상권, Spearman) ──")
for grp in ["food", "cafe", "bar", "overall"]:
    if grp == "overall":
        data = df_overall_alley
    else:
        data = df_group_alley[df_group_alley["industry_group"] == grp]
    spearman_test(data["park_count_500m"], data["per_store_sales"], label=grp.upper())

print("\n  ── D-C. 최근접 공원 거리 vs 점포당 매출 (골목상권, Spearman) ──")
for grp in ["food", "cafe", "bar", "overall"]:
    if grp == "overall":
        data = df_overall_alley
    else:
        data = df_group_alley[df_group_alley["industry_group"] == grp]
    spearman_test(data["nearest_park_dist"], data["per_store_sales"], label=grp.upper())


# ══════════════════════════════════════════════════════════════
# E. 공원 + 나무 결합 2x2
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  E. 공원 유무 x 가로수(중앙값 기준) 2x2 분석")
print("=" * 70)

tree_median = df_overall["tree_count_500m"].median()
print(f"  가로수 수 중앙값: {tree_median:.0f}")

df_overall["tree_above_median"] = df_overall["tree_count_500m"] >= tree_median
df_group["tree_above_median"] = df_group["tree_count_500m"] >= tree_median

for grp in ["food", "cafe", "bar", "overall"]:
    print(f"\n  ── {grp.upper()} ──")
    if grp == "overall":
        data = df_overall.copy()
    else:
        data = df_group[df_group["industry_group"] == grp].copy()

    data["group_2x2"] = (
        data["has_park"].map({True: "공원O", False: "공원X"})
        + " / "
        + data["tree_above_median"].map({True: "나무多", False: "나무少"})
    )

    labels = ["공원O / 나무多", "공원O / 나무少", "공원X / 나무多", "공원X / 나무少"]
    groups_data = []
    for lab in labels:
        sub = data[data["group_2x2"] == lab]["per_store_sales"]
        n = len(sub)
        med = fmt_money(sub.median()) if n > 0 else "N/A"
        mean = fmt_money(sub.mean()) if n > 0 else "N/A"
        print(f"    {lab}: N={n}, median={med}, mean={mean}")
        if n > 0:
            groups_data.append(sub.values)

    if len(groups_data) >= 2:
        kw_stat, kw_p = stats.kruskal(*groups_data)
        print(f"    Kruskal-Wallis: H={kw_stat:.3f}, p={kw_p:.4e} {sig_marker(kw_p)}")


# ══════════════════════════════════════════════════════════════
# F. 공원 크기별 분석
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  F. 공원 크기별 (대형/소형) 효과")
print("=" * 70)

valid_area = parks_gdf[parks_gdf["AREA"].notna()].copy()
area_median = valid_area["AREA"].median()
print(f"  공원 면적 중앙값: {area_median:,.0f}㎡")
print(f"  면적 유효 공원: {len(valid_area)}개")

valid_area["size_cat"] = np.where(valid_area["AREA"] > area_median, "large", "small")
print(f"  대형(>{area_median:,.0f}㎡): {(valid_area['size_cat']=='large').sum()}개")
print(f"  소형(<={area_median:,.0f}㎡): {(valid_area['size_cat']=='small').sum()}개")

# For each commercial district, check if nearest park is large or small
# and if any large/small parks are within 500m
park_geom_arr = parks_gdf.geometry.values
park_area_arr = parks_gdf["AREA"].values

size_results = []
for _, row in ca_gdf.iterrows():
    pt = row.geometry
    trdar_cd = row["TRDAR_CD"]

    # Find nearest park with valid area
    min_dist = np.inf
    nearest_area = np.nan
    has_large_park = False
    has_small_park = False

    for i, pg in enumerate(park_geom_arr):
        d = pt.distance(pg)
        a = park_area_arr[i]
        if d < min_dist:
            min_dist = d
            nearest_area = a
        if d <= BUFFER and not np.isnan(a):
            if a > area_median:
                has_large_park = True
            else:
                has_small_park = True

    size_results.append({
        "TRDAR_CD": str(trdar_cd),
        "nearest_park_area": nearest_area,
        "has_large_park_500m": has_large_park,
        "has_small_park_500m": has_small_park,
    })

size_df = pd.DataFrame(size_results)

# Create park size category for each district
def park_size_cat(row):
    if row["has_large_park_500m"] and row["has_small_park_500m"]:
        return "both"
    elif row["has_large_park_500m"]:
        return "large_only"
    elif row["has_small_park_500m"]:
        return "small_only"
    else:
        return "no_park"

size_df["park_size_cat"] = size_df.apply(park_size_cat, axis=1)

# Merge with sales
df_size_overall = pd.merge(df_overall, size_df, on="TRDAR_CD", how="left")
df_size_group = pd.merge(df_group, size_df, on="TRDAR_CD", how="left")

print(f"\n  공원 크기 범주 분포:")
print(f"    {df_size_overall['park_size_cat'].value_counts().to_dict()}")

for grp in ["food", "cafe", "bar", "overall"]:
    print(f"\n  ── {grp.upper()} ──")
    if grp == "overall":
        data = df_size_overall
    else:
        data = df_size_group[df_size_group["industry_group"] == grp]

    cats = ["large_only", "small_only", "both", "no_park"]
    groups_data = []
    for cat in cats:
        sub = data[data["park_size_cat"] == cat]["per_store_sales"]
        n = len(sub)
        if n > 0:
            med = fmt_money(sub.median())
            mean = fmt_money(sub.mean())
            groups_data.append(sub.values)
        else:
            med = "N/A"
            mean = "N/A"
        print(f"    {cat:12s}: N={n:4d}, median={med}, mean={mean}")

    if len(groups_data) >= 2:
        kw_stat, kw_p = stats.kruskal(*groups_data)
        print(f"    Kruskal-Wallis: H={kw_stat:.3f}, p={kw_p:.4e} {sig_marker(kw_p)}")

    # Also compare large_only vs no_park directly
    large_s = data[data["park_size_cat"] == "large_only"]["per_store_sales"]
    small_s = data[data["park_size_cat"] == "small_only"]["per_store_sales"]
    nop_s = data[data["park_size_cat"] == "no_park"]["per_store_sales"]

    if len(large_s) >= 5 and len(nop_s) >= 5:
        u, p = stats.mannwhitneyu(large_s, nop_s, alternative="two-sided")
        print(f"    대형공원 vs 공원없음: U={u:,.0f}, p={p:.4e} {sig_marker(p)}, "
              f"ratio={large_s.median()/nop_s.median():.3f}")
    if len(small_s) >= 5 and len(nop_s) >= 5:
        u, p = stats.mannwhitneyu(small_s, nop_s, alternative="two-sided")
        print(f"    소형공원 vs 공원없음: U={u:,.0f}, p={p:.4e} {sig_marker(p)}, "
              f"ratio={small_s.median()/nop_s.median():.3f}")
    if len(large_s) >= 5 and len(small_s) >= 5:
        u, p = stats.mannwhitneyu(large_s, small_s, alternative="two-sided")
        print(f"    대형공원 vs 소형공원: U={u:,.0f}, p={p:.4e} {sig_marker(p)}, "
              f"ratio={large_s.median()/small_s.median():.3f}")

print("\n" + "=" * 70)
print("  분석 완료")
print("=" * 70)
