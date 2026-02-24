import json
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from pyproj import Transformer
from shapely.geometry import Point
from shapely.strtree import STRtree

from pathlib import Path
BASE = str(Path(__file__).resolve().parent.parent / "data" / "raw")

# ============================================================
# SETUP
# ============================================================
print("=" * 80)
print("LOADING DATA")
print("=" * 80)

# --- Trees ---
with open(f"{BASE}/street_trees/street_trees.json") as f:
    trees_raw = json.load(f)
trees = pd.DataFrame(trees_raw)
trees["LAT"] = pd.to_numeric(trees["LAT"], errors="coerce")
trees["LOT"] = pd.to_numeric(trees["LOT"], errors="coerce")
trees["ASCTL_BRETH"] = pd.to_numeric(trees["ASCTL_BRETH"], errors="coerce")
print(f"Trees raw: {len(trees)}")

# Filter Seoul bounds and crown width
trees = trees[
    (trees["LAT"] >= 37.4) & (trees["LAT"] <= 37.7) &
    (trees["LOT"] >= 126.7) & (trees["LOT"] <= 127.2) &
    (trees["ASCTL_BRETH"] > 0) & (trees["ASCTL_BRETH"] <= 20)
].copy()
trees = trees.dropna(subset=["LAT", "LOT", "ASCTL_BRETH"])
print(f"Trees filtered (Seoul bounds, crown 0-20m): {len(trees)}")

# --- Commercial Areas ---
with open(f"{BASE}/commercial_districts/commercial_area.json") as f:
    ca_raw = json.load(f)
ca = pd.DataFrame(ca_raw)
ca["XCNTS_VALUE"] = pd.to_numeric(ca["XCNTS_VALUE"], errors="coerce")
ca["YDNTS_VALUE"] = pd.to_numeric(ca["YDNTS_VALUE"], errors="coerce")
ca["TRDAR_CD"] = ca["TRDAR_CD"].astype(str)
ca = ca.dropna(subset=["XCNTS_VALUE", "YDNTS_VALUE"])
print(f"Commercial areas: {len(ca)}")

# --- Coordinate transforms ---
# EPSG:5181 → 4326
t_5181_4326 = Transformer.from_crs("EPSG:5181", "EPSG:4326", always_xy=True)
ca_lon, ca_lat = t_5181_4326.transform(ca["XCNTS_VALUE"].values, ca["YDNTS_VALUE"].values)
ca["lon"] = ca_lon
ca["lat"] = ca_lat

# 4326 → 32652
t_4326_32652 = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True)
ca_x, ca_y = t_4326_32652.transform(ca["lon"].values, ca["lat"].values)
ca["x_32652"] = ca_x
ca["y_32652"] = ca_y

tree_x, tree_y = t_4326_32652.transform(trees["LOT"].values, trees["LAT"].values)
trees["x_32652"] = tree_x
trees["y_32652"] = tree_y

# --- 500m buffer STRtree ---
print("Building STRtree for 500m buffer tree counts...")
tree_points = [Point(x, y) for x, y in zip(trees["x_32652"].values, trees["y_32652"].values)]
tree_crowns = trees["ASCTL_BRETH"].values
strtree = STRtree(tree_points)

tree_count_list = []
mean_crown_list = []

for _, row in ca.iterrows():
    center = Point(row["x_32652"], row["y_32652"])
    buf = center.buffer(500)
    idxs = strtree.query(buf)
    # Filter to only those actually within buffer
    within = [i for i in idxs if tree_points[i].within(buf)]
    if len(within) > 0:
        tree_count_list.append(len(within))
        mean_crown_list.append(np.mean(tree_crowns[within]))
    else:
        tree_count_list.append(0)
        mean_crown_list.append(np.nan)

ca["tree_count_500m"] = tree_count_list
ca["mean_crown_500m"] = mean_crown_list
print(f"Districts with trees (>0): {(ca['tree_count_500m'] > 0).sum()} / {len(ca)}")
print(f"Mean tree count per district: {ca['tree_count_500m'].mean():.1f}")
print(f"Mean crown width: {ca['mean_crown_500m'].mean():.2f}m")

# --- Sales ---
sales = pd.read_csv(f"{BASE}/commercial_districts/sales_2024.csv", encoding="euc-kr")
sales = sales.rename(columns={
    "기준_년분기_코드": "quarter",
    "상권_코드": "TRDAR_CD",
    "서비스_업종_코드_명": "industry",
    "당월_매출_금액": "sales_amt",
    "당월_매출_건수": "sales_cnt",
})
sales["TRDAR_CD"] = sales["TRDAR_CD"].astype(str)
sales["quarter"] = sales["quarter"].astype(int)
print(f"Sales records: {len(sales)}")
print(f"Quarters in sales: {sorted(sales['quarter'].unique())}")
print(f"Industries: {sales['industry'].nunique()}")

# --- Population ---
with open(f"{BASE}/commercial_districts/commercial_population.json") as f:
    pop_raw = json.load(f)
pop = pd.DataFrame(pop_raw)
pop = pop.rename(columns={"STDR_YYQU_CD": "quarter"})
pop["TRDAR_CD"] = pop["TRDAR_CD"].astype(str)
pop["quarter"] = pd.to_numeric(pop["quarter"], errors="coerce").astype(int)
pop["TOT_FLPOP_CO"] = pd.to_numeric(pop["TOT_FLPOP_CO"], errors="coerce")
print(f"Population records: {len(pop)}")

# Tree data for merging
tree_df = ca[["TRDAR_CD", "tree_count_500m", "mean_crown_500m"]].copy()

# ============================================================
# Helper
# ============================================================
def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return ""

def spearman_safe(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x2, y2 = np.array(x)[mask], np.array(y)[mask]
    if len(x2) < 10:
        return np.nan, np.nan, len(x2)
    rho, p = spearmanr(x2, y2)
    return rho, p, len(x2)

# ============================================================
# ANALYSIS 1: 업종별 전환율 vs 나무
# ============================================================
print("\n" + "=" * 80)
print("ANALYSIS 1: 업종별 전환율 vs 나무 (Industry Conversion Rate vs Trees)")
print("=" * 80)

# Sum sales by TRDAR_CD + industry across all quarters
sales_by_ind = sales.groupby(["TRDAR_CD", "industry"]).agg(
    total_sales_amt=("sales_amt", "sum"),
    total_sales_cnt=("sales_cnt", "sum"),
).reset_index()

# Mean population by TRDAR_CD across all quarters
pop_mean = pop.groupby("TRDAR_CD")["TOT_FLPOP_CO"].mean().reset_index()
pop_mean.columns = ["TRDAR_CD", "mean_annual_pop"]

# Merge
ind_df = sales_by_ind.merge(pop_mean, on="TRDAR_CD", how="inner")
ind_df = ind_df.merge(tree_df, on="TRDAR_CD", how="inner")

# Calculate conversion rates
ind_df["conversion_amt"] = ind_df["total_sales_amt"] / ind_df["mean_annual_pop"]
ind_df["conversion_cnt"] = ind_df["total_sales_cnt"] / ind_df["mean_annual_pop"]

# Replace inf with NaN
ind_df.replace([np.inf, -np.inf], np.nan, inplace=True)

print(f"\nTotal industry-district pairs: {len(ind_df)}")
print(f"Unique industries: {ind_df['industry'].nunique()}")

# Correlations per industry
results_ind = []
for ind_name, g in ind_df.groupby("industry"):
    g2 = g.dropna(subset=["conversion_amt", "tree_count_500m", "mean_crown_500m"])
    if len(g2) < 10:
        continue
    rho_tc, p_tc, n_tc = spearman_safe(g2["conversion_amt"], g2["tree_count_500m"])
    rho_mc, p_mc, n_mc = spearman_safe(g2["conversion_amt"], g2["mean_crown_500m"])
    rho_cnt_tc, p_cnt_tc, _ = spearman_safe(g2["conversion_cnt"], g2["tree_count_500m"])
    rho_cnt_mc, p_cnt_mc, _ = spearman_safe(g2["conversion_cnt"], g2["mean_crown_500m"])
    results_ind.append({
        "industry": ind_name,
        "n": n_tc,
        "rho_amt_tree": rho_tc, "p_amt_tree": p_tc,
        "rho_amt_crown": rho_mc, "p_amt_crown": p_mc,
        "rho_cnt_tree": rho_cnt_tc, "p_cnt_tree": p_cnt_tc,
        "rho_cnt_crown": rho_cnt_mc, "p_cnt_crown": p_cnt_mc,
    })

res_ind_df = pd.DataFrame(results_ind).sort_values("rho_amt_tree", ascending=False)

print(f"\n{'Industry':<25} {'n':>5} {'rho_amt(tree)':>14} {'rho_amt(crown)':>15} {'rho_cnt(tree)':>14} {'rho_cnt(crown)':>15}")
print("-" * 95)
for _, r in res_ind_df.iterrows():
    print(f"{r['industry']:<25} {r['n']:>5.0f} "
          f"{r['rho_amt_tree']:>+7.3f}{sig_stars(r['p_amt_tree']):4s} "
          f"{r['rho_amt_crown']:>+7.3f}{sig_stars(r['p_amt_crown']):4s} "
          f"{r['rho_cnt_tree']:>+7.3f}{sig_stars(r['p_cnt_tree']):4s} "
          f"{r['rho_cnt_crown']:>+7.3f}{sig_stars(r['p_cnt_crown']):4s}")

# Category-level correlations
categories = {
    "food": ["한식음식점", "중식음식점", "일식음식점", "양식음식점", "분식전문점", "패스트푸드점", "치킨전문점"],
    "cafe": ["커피-음료", "제과점"],
    "bar": ["호프-간이주점"],
}

print(f"\n{'='*80}")
print("CATEGORY-LEVEL CORRELATIONS")
print(f"{'='*80}")
print(f"{'Category':<12} {'n':>6} {'rho_amt(tree)':>14} {'rho_amt(crown)':>15} {'rho_cnt(tree)':>14} {'rho_cnt(crown)':>15}")
print("-" * 80)

for cat_name, cat_industries in categories.items():
    cat_df = ind_df[ind_df["industry"].isin(cat_industries)].copy()
    # Aggregate to district level for category
    cat_agg = cat_df.groupby("TRDAR_CD").agg(
        total_sales_amt=("total_sales_amt", "sum"),
        total_sales_cnt=("total_sales_cnt", "sum"),
        mean_annual_pop=("mean_annual_pop", "first"),
        tree_count_500m=("tree_count_500m", "first"),
        mean_crown_500m=("mean_crown_500m", "first"),
    ).reset_index()
    cat_agg["conversion_amt"] = cat_agg["total_sales_amt"] / cat_agg["mean_annual_pop"]
    cat_agg["conversion_cnt"] = cat_agg["total_sales_cnt"] / cat_agg["mean_annual_pop"]
    cat_agg.replace([np.inf, -np.inf], np.nan, inplace=True)
    cat_agg = cat_agg.dropna(subset=["conversion_amt", "conversion_cnt", "tree_count_500m", "mean_crown_500m"])

    rho_tc, p_tc, n_tc = spearman_safe(cat_agg["conversion_amt"], cat_agg["tree_count_500m"])
    rho_mc, p_mc, _ = spearman_safe(cat_agg["conversion_amt"], cat_agg["mean_crown_500m"])
    rho_cnt_tc, p_cnt_tc, _ = spearman_safe(cat_agg["conversion_cnt"], cat_agg["tree_count_500m"])
    rho_cnt_mc, p_cnt_mc, _ = spearman_safe(cat_agg["conversion_cnt"], cat_agg["mean_crown_500m"])
    print(f"{cat_name:<12} {n_tc:>6} "
          f"{rho_tc:>+7.3f}{sig_stars(p_tc):4s} "
          f"{rho_mc:>+7.3f}{sig_stars(p_mc):4s} "
          f"{rho_cnt_tc:>+7.3f}{sig_stars(p_cnt_tc):4s} "
          f"{rho_cnt_mc:>+7.3f}{sig_stars(p_cnt_mc):4s}")

# ============================================================
# ANALYSIS 2: 분기별 전환율 vs 나무
# ============================================================
print("\n" + "=" * 80)
print("ANALYSIS 2: 분기별 전환율 vs 나무 (Quarterly Conversion Rate vs Trees)")
print("=" * 80)

# Per quarter, per district: total sales / pop = conversion
sales_q = sales.groupby(["TRDAR_CD", "quarter"]).agg(
    q_sales_amt=("sales_amt", "sum"),
    q_sales_cnt=("sales_cnt", "sum"),
).reset_index()

pop_q = pop[["TRDAR_CD", "quarter", "TOT_FLPOP_CO"]].copy()

q_df = sales_q.merge(pop_q, on=["TRDAR_CD", "quarter"], how="inner")
q_df = q_df.merge(tree_df, on="TRDAR_CD", how="inner")
q_df["conversion_rate"] = q_df["q_sales_amt"] / q_df["TOT_FLPOP_CO"]
q_df["conversion_cnt"] = q_df["q_sales_cnt"] / q_df["TOT_FLPOP_CO"]
q_df.replace([np.inf, -np.inf], np.nan, inplace=True)

quarter_labels = {20241: "Q1(겨울/Winter)", 20242: "Q2(봄/Spring)", 20243: "Q3(여름/Summer)", 20244: "Q4(가을/Autumn)"}

print(f"\n{'Quarter':<22} {'rho(tree)':>10} {'p(tree)':>10} {'rho(crown)':>12} {'p(crown)':>10} {'n':>6}")
print("-" * 75)
for q in [20241, 20242, 20243, 20244]:
    qdata = q_df[q_df["quarter"] == q].dropna(subset=["conversion_rate", "tree_count_500m", "mean_crown_500m"])
    rho_t, p_t, n_t = spearman_safe(qdata["conversion_rate"], qdata["tree_count_500m"])
    rho_c, p_c, n_c = spearman_safe(qdata["conversion_rate"], qdata["mean_crown_500m"])
    print(f"{quarter_labels[q]:<22} {rho_t:>+7.3f}{sig_stars(p_t):3s} {p_t:>10.2e} {rho_c:>+7.3f}{sig_stars(p_c):3s} {p_c:>10.2e} {n_t:>6}")

# ============================================================
# ANALYSIS 3: 업종 × 분기 교차 (Industry x Quarter Cross)
# ============================================================
print("\n" + "=" * 80)
print("ANALYSIS 3: 업종 × 분기 교차 (Industry x Quarter Cross - KEY)")
print("=" * 80)

key_industries = ["커피-음료", "한식음식점", "호프-간이주점", "제과점"]

# Per industry per quarter per district
sales_iq = sales[sales["industry"].isin(key_industries)].groupby(["TRDAR_CD", "industry", "quarter"]).agg(
    q_sales_amt=("sales_amt", "sum"),
    q_sales_cnt=("sales_cnt", "sum"),
).reset_index()

iq_df = sales_iq.merge(pop_q, on=["TRDAR_CD", "quarter"], how="inner")
iq_df = iq_df.merge(tree_df, on="TRDAR_CD", how="inner")
iq_df["conversion_rate"] = iq_df["q_sales_amt"] / iq_df["TOT_FLPOP_CO"]
iq_df.replace([np.inf, -np.inf], np.nan, inplace=True)

q_short = {20241: "Q1(겨울)", 20242: "Q2(봄)", 20243: "Q3(여름)", 20244: "Q4(가을)"}

print(f"\n{'Industry':<18}", end="")
for q in [20241, 20242, 20243, 20244]:
    print(f" | {q_short[q]:>16}", end="")
print(f" | {'Summer stronger?':>16}")
print("-" * 105)

for ind in key_industries:
    print(f"{ind:<18}", end="")
    rhos = {}
    for q in [20241, 20242, 20243, 20244]:
        subset = iq_df[(iq_df["industry"] == ind) & (iq_df["quarter"] == q)]
        subset = subset.dropna(subset=["conversion_rate", "tree_count_500m"])
        rho, p, n = spearman_safe(subset["conversion_rate"], subset["tree_count_500m"])
        rhos[q] = rho
        if np.isnan(rho):
            print(f" | {'N/A':>16}", end="")
        else:
            print(f" | {rho:>+.3f}{sig_stars(p):3s}(n={n:d})", end="")
    # Check if Q3 is strongest
    valid_rhos = {k: v for k, v in rhos.items() if not np.isnan(v)}
    if valid_rhos:
        max_q = max(valid_rhos, key=valid_rhos.get)
        if max_q == 20243:
            print(f" | {'YES':>16}", end="")
        else:
            label = q_short.get(max_q, str(max_q))
            print(f" | {'No('+label+')':>16}", end="")
    else:
        print(f" | {'N/A':>16}", end="")
    print()

# ============================================================
# ANALYSIS 4: 객단가 vs 건수 분해 (Unit Price vs Transaction Count)
# ============================================================
print("\n" + "=" * 80)
print("ANALYSIS 4: 객단가 vs 건수 분해 (Transaction Frequency vs Spending Per Visit)")
print("=" * 80)

# Overall: per district all quarters summed
sales_all = sales.groupby("TRDAR_CD").agg(
    total_sales_amt=("sales_amt", "sum"),
    total_sales_cnt=("sales_cnt", "sum"),
).reset_index()

a4 = sales_all.merge(pop_mean, on="TRDAR_CD", how="inner")
a4 = a4.merge(tree_df, on="TRDAR_CD", how="inner")
a4["txn_per_person"] = a4["total_sales_cnt"] / (a4["mean_annual_pop"] * 4)
a4["amt_per_txn"] = a4["total_sales_amt"] / a4["total_sales_cnt"]
a4.replace([np.inf, -np.inf], np.nan, inplace=True)

print("\n--- OVERALL (all industries combined) ---")
a4c = a4.dropna(subset=["txn_per_person", "amt_per_txn", "tree_count_500m", "mean_crown_500m"])
metrics = [
    ("txn_per_person", "Transactions/Person"),
    ("amt_per_txn", "Amount/Transaction (KRW)"),
]
print(f"{'Metric':<30} {'rho(tree_count)':>16} {'rho(mean_crown)':>16} {'n':>6}")
print("-" * 72)
for col, label in metrics:
    rho_t, p_t, n_t = spearman_safe(a4c[col], a4c["tree_count_500m"])
    rho_c, p_c, n_c = spearman_safe(a4c[col], a4c["mean_crown_500m"])
    print(f"{label:<30} {rho_t:>+7.3f}{sig_stars(p_t):4s}     {rho_c:>+7.3f}{sig_stars(p_c):4s}  {n_t:>6}")

# Per category
print("\n--- PER CATEGORY ---")
print(f"{'Category':<12} {'Metric':<25} {'rho(tree_count)':>16} {'rho(mean_crown)':>16} {'n':>6}")
print("-" * 80)

for cat_name, cat_industries in categories.items():
    cat_sales = sales[sales["industry"].isin(cat_industries)].groupby("TRDAR_CD").agg(
        total_sales_amt=("sales_amt", "sum"),
        total_sales_cnt=("sales_cnt", "sum"),
    ).reset_index()
    cat_a4 = cat_sales.merge(pop_mean, on="TRDAR_CD", how="inner")
    cat_a4 = cat_a4.merge(tree_df, on="TRDAR_CD", how="inner")
    cat_a4["txn_per_person"] = cat_a4["total_sales_cnt"] / (cat_a4["mean_annual_pop"] * 4)
    cat_a4["amt_per_txn"] = cat_a4["total_sales_amt"] / cat_a4["total_sales_cnt"]
    cat_a4.replace([np.inf, -np.inf], np.nan, inplace=True)
    cat_a4c = cat_a4.dropna(subset=["txn_per_person", "amt_per_txn", "tree_count_500m", "mean_crown_500m"])

    for col, label in metrics:
        rho_t, p_t, n_t = spearman_safe(cat_a4c[col], cat_a4c["tree_count_500m"])
        rho_c, p_c, n_c = spearman_safe(cat_a4c[col], cat_a4c["mean_crown_500m"])
        print(f"{cat_name:<12} {label:<25} {rho_t:>+7.3f}{sig_stars(p_t):4s}     {rho_c:>+7.3f}{sig_stars(p_c):4s}  {n_t:>6}")

# Interpretation
print("\n--- INTERPRETATION ---")
rho_txn_t, p_txn_t, _ = spearman_safe(a4c["txn_per_person"], a4c["tree_count_500m"])
rho_amt_t, p_amt_t, _ = spearman_safe(a4c["amt_per_txn"], a4c["tree_count_500m"])
if abs(rho_txn_t) > abs(rho_amt_t):
    print(f"Trees drive MORE FREQUENT VISITS (rho={rho_txn_t:+.3f}) more than higher spending per visit (rho={rho_amt_t:+.3f})")
else:
    print(f"Trees drive HIGHER SPENDING PER VISIT (rho={rho_amt_t:+.3f}) more than frequent visits (rho={rho_txn_t:+.3f})")

# ============================================================
# ANALYSIS 5: Sextile Table
# ============================================================
print("\n" + "=" * 80)
print("ANALYSIS 5: SEXTILE TABLE (6 groups by tree_count)")
print("=" * 80)

# Overall sextile (all quarters summed, all industries)
a5 = a4.dropna(subset=["tree_count_500m", "txn_per_person", "amt_per_txn"]).copy()
a5["conversion_rate"] = a5["total_sales_amt"] / (a5["mean_annual_pop"])
a5.replace([np.inf, -np.inf], np.nan, inplace=True)
a5 = a5.dropna(subset=["conversion_rate"])

# Create sextiles
a5["sextile"] = pd.qcut(a5["tree_count_500m"], q=6, labels=False, duplicates="drop")

print(f"\n--- Overall Sextile Summary ---")
print(f"{'Group':>6} {'Tree Range':>18} {'Mean Trees':>11} {'Mean Conv Rate':>15} {'Mean Txn/Person':>16} {'Mean Amt/Txn':>13} {'n':>5}")
print("-" * 90)

for g in sorted(a5["sextile"].unique()):
    grp = a5[a5["sextile"] == g]
    tree_min, tree_max = grp["tree_count_500m"].min(), grp["tree_count_500m"].max()
    print(f"{g+1:>6} {f'{tree_min:.0f}-{tree_max:.0f}':>18} {grp['tree_count_500m'].mean():>11.1f} "
          f"{grp['conversion_rate'].mean():>15.1f} {grp['txn_per_person'].mean():>16.2f} "
          f"{grp['amt_per_txn'].mean():>13,.0f} {len(grp):>5}")

# Sextile per quarter
print(f"\n--- Sextile x Quarter: Mean Conversion Rate (sales_amt / pop) ---")
# Need quarterly data at district level
q_overall = q_df.groupby(["TRDAR_CD", "quarter"]).agg(
    q_sales_amt=("q_sales_amt", "sum"),
    TOT_FLPOP_CO=("TOT_FLPOP_CO", "first"),
    tree_count_500m=("tree_count_500m", "first"),
).reset_index()
q_overall["q_conv"] = q_overall["q_sales_amt"] / q_overall["TOT_FLPOP_CO"]
q_overall.replace([np.inf, -np.inf], np.nan, inplace=True)

# Assign sextile based on tree_count from the overall a5 mapping
sext_map = a5[["TRDAR_CD", "sextile"]].drop_duplicates()
q_overall = q_overall.merge(sext_map, on="TRDAR_CD", how="inner")

print(f"\n{'Group':>6} {'Mean Trees':>11}", end="")
for q in [20241, 20242, 20243, 20244]:
    print(f" | {q_short[q]:>12}", end="")
print(f" | {'Q3-Q1 diff':>11}")
print("-" * 95)

for g in sorted(q_overall["sextile"].unique()):
    grp_all = a5[a5["sextile"] == g]
    mean_trees = grp_all["tree_count_500m"].mean()
    print(f"{g+1:>6} {mean_trees:>11.1f}", end="")
    q_vals = {}
    for q in [20241, 20242, 20243, 20244]:
        grp_q = q_overall[(q_overall["sextile"] == g) & (q_overall["quarter"] == q)]
        mv = grp_q["q_conv"].mean()
        q_vals[q] = mv
        print(f" | {mv:>12.1f}", end="")
    diff = q_vals.get(20243, 0) - q_vals.get(20241, 0)
    print(f" | {diff:>+11.1f}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
