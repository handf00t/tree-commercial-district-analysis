#!/usr/bin/env python3
"""
Transaction Count Conversion Analysis: Trees vs Purchase Visits
Key metric: txn_per_person = 당월_매출_건수 / TOT_FLPOP_CO (건수 기준 전환율)
"""

import json
import warnings
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point
from shapely import STRtree
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 30)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', lambda x: f'{x:.4f}')

from pathlib import Path
BASE = str(Path(__file__).resolve().parent.parent / "data" / "raw")

def sig_marker(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '** '
    if p < 0.05:  return '*  '
    return '   '

# ============================================================
# SETUP
# ============================================================
print("=" * 90)
print("  SETUP: Loading and preparing data")
print("=" * 90)

# --- Load trees ---
with open(f'{BASE}/street_trees/street_trees.json') as f:
    trees_raw = json.load(f)
trees_df = pd.DataFrame(trees_raw)
trees_df['LAT'] = pd.to_numeric(trees_df['LAT'], errors='coerce')
trees_df['LOT'] = pd.to_numeric(trees_df['LOT'], errors='coerce')
trees_df['ASCTL_BRETH'] = pd.to_numeric(trees_df['ASCTL_BRETH'], errors='coerce')

trees_df = trees_df[
    (trees_df['LAT'] >= 37.4) & (trees_df['LAT'] <= 37.7) &
    (trees_df['LOT'] >= 126.7) & (trees_df['LOT'] <= 127.2) &
    (trees_df['ASCTL_BRETH'] > 0) & (trees_df['ASCTL_BRETH'] <= 20)
].copy()
print(f"Trees after filtering: {len(trees_df):,}")

# --- Load commercial areas ---
with open(f'{BASE}/commercial_districts/commercial_area.json') as f:
    comm_raw = json.load(f)
comm_df = pd.DataFrame(comm_raw)
comm_df['XCNTS_VALUE'] = pd.to_numeric(comm_df['XCNTS_VALUE'], errors='coerce')
comm_df['YDNTS_VALUE'] = pd.to_numeric(comm_df['YDNTS_VALUE'], errors='coerce')
comm_df = comm_df.dropna(subset=['XCNTS_VALUE', 'YDNTS_VALUE'])
# Convert TRDAR_CD to numeric early
comm_df['TRDAR_CD'] = pd.to_numeric(comm_df['TRDAR_CD'], errors='coerce')
print(f"Commercial districts: {len(comm_df):,}")

# --- CRS transformations ---
t_5181_4326 = Transformer.from_crs(5181, 4326, always_xy=True)
lons, lats = t_5181_4326.transform(
    comm_df['XCNTS_VALUE'].values, comm_df['YDNTS_VALUE'].values
)
comm_df['lon'] = lons
comm_df['lat'] = lats

t_4326_32652 = Transformer.from_crs(4326, 32652, always_xy=True)
tx, ty = t_4326_32652.transform(trees_df['LOT'].values, trees_df['LAT'].values)
trees_df['utm_x'] = tx
trees_df['utm_y'] = ty
cx, cy = t_4326_32652.transform(comm_df['lon'].values, comm_df['lat'].values)
comm_df['utm_x'] = cx
comm_df['utm_y'] = cy

# --- 500m buffer STRtree ---
print("Building STRtree for 500m buffer...")
tree_points = [Point(x, y) for x, y in zip(trees_df['utm_x'].values, trees_df['utm_y'].values)]
tree_crowns = trees_df['ASCTL_BRETH'].values
strtree = STRtree(tree_points)

tree_counts = []
mean_crowns = []
for _, row in comm_df.iterrows():
    center = Point(row['utm_x'], row['utm_y'])
    buf = center.buffer(500)
    idxs = strtree.query(buf)
    nearby = [i for i in idxs if tree_points[i].within(buf)]
    if len(nearby) > 0:
        tree_counts.append(len(nearby))
        mean_crowns.append(np.mean(tree_crowns[nearby]))
    else:
        tree_counts.append(0)
        mean_crowns.append(0.0)

comm_df['tree_count_500m'] = tree_counts
comm_df['mean_crown_500m'] = mean_crowns
print(f"Tree count stats: mean={np.mean(tree_counts):.1f}, median={np.median(tree_counts):.1f}, "
      f"max={np.max(tree_counts)}, zeros={sum(1 for x in tree_counts if x==0)}")

# --- Load sales ---
sales = pd.read_csv(f'{BASE}/commercial_districts/sales_2024.csv', encoding='euc-kr')
sales = sales.rename(columns={
    '상권_코드': 'TRDAR_CD',
    '당월_매출_건수': 'sales_cnt',
    '기준_년분기_코드': 'quarter',
    '서비스_업종_코드_명': 'industry',
    '당월_매출_금액': 'sales_amt',
    '상권_구분_코드_명': 'district_type'
})
print(f"Sales rows: {len(sales):,}, quarters: {sales['quarter'].unique()}")

# --- Load population ---
with open(f'{BASE}/commercial_districts/commercial_population.json') as f:
    pop_raw = json.load(f)
pop_df = pd.DataFrame(pop_raw)
pop_df = pop_df.rename(columns={'STDR_YYQU_CD': 'quarter'})
pop_df['quarter'] = pd.to_numeric(pop_df['quarter'], errors='coerce')
pop_df['TRDAR_CD'] = pd.to_numeric(pop_df['TRDAR_CD'], errors='coerce')
pop_df['TOT_FLPOP_CO'] = pd.to_numeric(pop_df['TOT_FLPOP_CO'], errors='coerce')
pop_df = pop_df[['quarter', 'TRDAR_CD', 'TOT_FLPOP_CO']].copy()
print(f"Population rows: {len(pop_df):,}, quarters: {pop_df['quarter'].unique()}")

# --- Merge sales & population ---
sales['TRDAR_CD'] = pd.to_numeric(sales['TRDAR_CD'], errors='coerce')
sales['quarter'] = pd.to_numeric(sales['quarter'], errors='coerce')
merged = sales.merge(pop_df[['quarter', 'TRDAR_CD', 'TOT_FLPOP_CO']], on=['TRDAR_CD', 'quarter'], how='inner')
merged = merged[merged['TOT_FLPOP_CO'] > 0].copy()
print(f"Merged rows (sales+pop): {len(merged):,}")

# Add tree info (also bring TRDAR_SE_CD_NM for district type filtering)
comm_tree = comm_df[['TRDAR_CD', 'TRDAR_SE_CD_NM', 'tree_count_500m', 'mean_crown_500m']].copy()
merged = merged.merge(comm_tree, on='TRDAR_CD', how='inner')
print(f"After tree join: {len(merged):,}")
print(f"District types in merged: {merged['TRDAR_SE_CD_NM'].value_counts().to_dict()}")

# KEY METRIC
merged['txn_conversion'] = merged['sales_cnt'] / merged['TOT_FLPOP_CO']
print(f"\nSetup complete. Unique districts: {merged['TRDAR_CD'].nunique()}, "
      f"industries: {merged['industry'].nunique()}")

# ============================================================
# Helper functions
# ============================================================
quarter_labels = {20241: 'Q1(겨울)', 20242: 'Q2(봄)', 20243: 'Q3(여름)', 20244: 'Q4(가을)'}
categories = {
    'Food (음식)': ['한식음식점','중식음식점','일식음식점','양식음식점','분식전문점','패스트푸드점','치킨전문점'],
    'Cafe (카페)': ['커피-음료','제과점'],
    'Bar (주점)': ['호프-간이주점']
}
key_industries = ['커피-음료', '한식음식점', '호프-간이주점', '제과점', '일식음식점', '패스트푸드점']

def run_analysis_1(data, label=""):
    """Industry-level transaction conversion vs trees"""
    ind_dist = data.groupby(['TRDAR_CD', 'industry']).agg(
        txn_conv=('txn_conversion', 'mean'),
        tree_count=('tree_count_500m', 'first'),
        mean_crown=('mean_crown_500m', 'first'),
    ).reset_index()

    results = []
    for ind_name, grp in ind_dist.groupby('industry'):
        if len(grp) < 20:
            continue
        rho_tc, p_tc = spearmanr(grp['tree_count'], grp['txn_conv'])
        rho_cr, p_cr = spearmanr(grp['mean_crown'], grp['txn_conv'])
        results.append({
            'industry': ind_name, 'n': len(grp),
            'rho_tree': rho_tc, 'p_tree': p_tc,
            'rho_crown': rho_cr, 'p_crown': p_cr,
            'mean_conv': grp['txn_conv'].mean()
        })
    results = sorted(results, key=lambda x: x['rho_tree'], reverse=True)

    print(f"\n{'Industry':<20} {'N':>5} {'Mean Conv':>10} | {'rho(tree)':>10} {'p':>10} {'sig':>4} | {'rho(crown)':>10} {'p':>10} {'sig':>4}")
    print("-" * 105)
    for r in results:
        print(f"{r['industry']:<20} {r['n']:>5} {r['mean_conv']:>10.6f} | "
              f"{r['rho_tree']:>10.4f} {r['p_tree']:>10.4g} {sig_marker(r['p_tree']):>4} | "
              f"{r['rho_crown']:>10.4f} {r['p_crown']:>10.4g} {sig_marker(r['p_crown']):>4}")

    # Category groupings
    print(f"\n--- Category Groupings {label} ---")
    for cat_name, cat_industries in categories.items():
        cat_data = ind_dist[ind_dist['industry'].isin(cat_industries)]
        cat_agg = cat_data.groupby('TRDAR_CD').agg(
            txn_conv=('txn_conv', 'mean'),
            tree_count=('tree_count', 'first'),
            mean_crown=('mean_crown', 'first')
        ).reset_index()
        if len(cat_agg) < 20:
            print(f"\n{cat_name}: insufficient data (n={len(cat_agg)})")
            continue
        rho_tc, p_tc = spearmanr(cat_agg['tree_count'], cat_agg['txn_conv'])
        rho_cr, p_cr = spearmanr(cat_agg['mean_crown'], cat_agg['txn_conv'])
        print(f"\n{cat_name} (n={len(cat_agg)})")
        print(f"  rho(tree_count) = {rho_tc:.4f}, p = {p_tc:.4g} {sig_marker(p_tc)}")
        print(f"  rho(crown_width) = {rho_cr:.4f}, p = {p_cr:.4g} {sig_marker(p_cr)}")

    return ind_dist

def run_analysis_2(data, label=""):
    """Quarterly transaction conversion vs trees"""
    q_dist = data.groupby(['TRDAR_CD', 'quarter']).agg(
        total_cnt=('sales_cnt', 'sum'),
        pop=('TOT_FLPOP_CO', 'first'),
        tree_count=('tree_count_500m', 'first'),
        mean_crown=('mean_crown_500m', 'first')
    ).reset_index()
    q_dist['txn_conv'] = q_dist['total_cnt'] / q_dist['pop']

    print(f"\n{'Quarter':<15} {'N':>5} | {'rho(tree)':>10} {'p':>10} {'sig':>4} | {'rho(crown)':>10} {'p':>10} {'sig':>4}")
    print("-" * 75)
    for q in sorted(q_dist['quarter'].unique()):
        qd = q_dist[q_dist['quarter'] == q]
        rho_tc, p_tc = spearmanr(qd['tree_count'], qd['txn_conv'])
        rho_cr, p_cr = spearmanr(qd['mean_crown'], qd['txn_conv'])
        ql = quarter_labels.get(q, str(q))
        print(f"{ql:<15} {len(qd):>5} | {rho_tc:>10.4f} {p_tc:>10.4g} {sig_marker(p_tc):>4} | "
              f"{rho_cr:>10.4f} {p_cr:>10.4g} {sig_marker(p_cr):>4}")
    return q_dist


# ============================================================
# ANALYSIS 1: 업종별 건수 전환율 vs 나무
# ============================================================
print("\n" + "=" * 90)
print("  ANALYSIS 1: Industry-level Transaction Conversion vs Trees")
print("  Metric: txn_conversion = sales_cnt / floating_pop (per quarter, then avg)")
print("=" * 90)
ind_dist_all = run_analysis_1(merged)

# ============================================================
# ANALYSIS 2: 분기별 건수 전환율 vs 나무
# ============================================================
print("\n" + "=" * 90)
print("  ANALYSIS 2: Quarterly Transaction Conversion vs Trees")
print("  20241=Q1(Winter), 20242=Q2(Spring), 20243=Q3(Summer), 20244=Q4(Fall)")
print("=" * 90)
q_dist_all = run_analysis_2(merged)

# ============================================================
# ANALYSIS 3: 업종 × 분기 교차
# ============================================================
print("\n" + "=" * 90)
print("  ANALYSIS 3: Industry x Quarter Cross-tabulation (rho vs tree_count)")
print("=" * 90)

quarters_sorted = sorted(merged['quarter'].unique())

iq_data = merged.groupby(['TRDAR_CD', 'industry', 'quarter']).agg(
    sales_cnt=('sales_cnt', 'sum'),
    pop=('TOT_FLPOP_CO', 'first'),
    tree_count=('tree_count_500m', 'first')
).reset_index()
iq_data['txn_conv'] = iq_data['sales_cnt'] / iq_data['pop']

header = f"{'Industry':<20}"
for q in quarters_sorted:
    ql = quarter_labels.get(q, str(q))
    header += f" | {ql:>18}"
print(f"\n{header}")
print("-" * (20 + len(quarters_sorted) * 21))

for ind in key_industries:
    row = f"{ind:<20}"
    for q in quarters_sorted:
        sub = iq_data[(iq_data['industry'] == ind) & (iq_data['quarter'] == q)]
        if len(sub) >= 20:
            rho, p = spearmanr(sub['tree_count'], sub['txn_conv'])
            row += f" | {rho:>7.4f}{sig_marker(p):>4} n={len(sub):>4}"
        else:
            row += f" |       n/a  n={len(sub):>4}"
    print(row)

# ============================================================
# ANALYSIS 4: Sextile by tree_count_500m
# ============================================================
print("\n" + "=" * 90)
print("  ANALYSIS 4: Sextile Analysis by Tree Count (6 groups)")
print("=" * 90)

dist_all = merged.groupby('TRDAR_CD').agg(
    tree_count=('tree_count_500m', 'first'),
    mean_crown=('mean_crown_500m', 'first'),
    total_cnt=('sales_cnt', 'sum'),
    mean_pop=('TOT_FLPOP_CO', 'mean'),
    trdar_type=('TRDAR_SE_CD_NM', 'first')
).reset_index()

# Per-quarter conversion: sum sales_cnt per district per quarter / pop
q_conv = merged.groupby(['TRDAR_CD', 'quarter']).agg(
    total_cnt=('sales_cnt', 'sum'),
    pop=('TOT_FLPOP_CO', 'first')
).reset_index()
q_conv['txn_conv'] = q_conv['total_cnt'] / q_conv['pop']

for q in quarters_sorted:
    q_sub = q_conv[q_conv['quarter'] == q][['TRDAR_CD', 'txn_conv']].rename(
        columns={'txn_conv': f'txn_Q{q%10}'})
    dist_all = dist_all.merge(q_sub, on='TRDAR_CD', how='left')

# Overall conversion: avg across quarters
q_cols = [f'txn_Q{q%10}' for q in quarters_sorted]
dist_all['txn_conv_overall'] = dist_all[q_cols].mean(axis=1)

# Create sextiles
dist_all['tree_sextile'] = pd.qcut(dist_all['tree_count'], 6, labels=False, duplicates='drop') + 1

print(f"\n{'Sextile':>8} {'N':>5} {'TreeRange':>20} {'Mean Trees':>11} {'Overall Conv':>13} ", end='')
for q in quarters_sorted:
    ql = quarter_labels.get(q, str(q))
    print(f"| {ql:>13} ", end='')
print()
print("-" * (55 + len(quarters_sorted) * 16))

for sx in sorted(dist_all['tree_sextile'].unique()):
    grp = dist_all[dist_all['tree_sextile'] == sx]
    tree_range = f"[{grp['tree_count'].min():.0f}-{grp['tree_count'].max():.0f}]"
    row = f"{sx:>8} {len(grp):>5} {tree_range:>20} {grp['tree_count'].mean():>11.1f} {grp['txn_conv_overall'].mean():>13.4f} "
    for q in quarters_sorted:
        col = f'txn_Q{q%10}'
        row += f"| {grp[col].mean():>13.4f} "
    print(row)

# Median-based to reduce outlier effect
print(f"\n{'Sextile':>8} {'N':>5} {'Mean Trees':>11} {'MEDIAN Conv':>13} ", end='')
for q in quarters_sorted:
    ql = quarter_labels.get(q, str(q))
    print(f"| {ql:>13} ", end='')
print("  [MEDIAN values]")
print("-" * (55 + len(quarters_sorted) * 16))

for sx in sorted(dist_all['tree_sextile'].unique()):
    grp = dist_all[dist_all['tree_sextile'] == sx]
    row = f"{sx:>8} {len(grp):>5} {grp['tree_count'].mean():>11.1f} {grp['txn_conv_overall'].median():>13.4f} "
    for q in quarters_sorted:
        col = f'txn_Q{q%10}'
        row += f"| {grp[col].median():>13.4f} "
    print(row)

# Sextile for key industries
print("\n--- Sextile by Tree Count for Key Industries ---")
for ind in ['커피-음료', '한식음식점', '호프-간이주점']:
    ind_sub = ind_dist_all[ind_dist_all['industry'] == ind].copy()
    if len(ind_sub) < 30:
        print(f"\n{ind}: insufficient data")
        continue
    ind_sub['tree_sextile'] = pd.qcut(ind_sub['tree_count'], 6, labels=False, duplicates='drop') + 1
    
    ind_q = iq_data[iq_data['industry'] == ind].copy()
    
    print(f"\n  {ind}:")
    print(f"  {'Sextile':>8} {'N':>5} {'Mean Trees':>11} {'Mean Conv':>13} {'Median Conv':>13} ", end='')
    for q in quarters_sorted:
        ql = quarter_labels.get(q, str(q))
        print(f"| {ql:>13} ", end='')
    print()
    print(f"  " + "-" * (50 + len(quarters_sorted) * 16))
    
    for sx in sorted(ind_sub['tree_sextile'].unique()):
        sx_districts = ind_sub[ind_sub['tree_sextile'] == sx]['TRDAR_CD'].values
        grp = ind_sub[ind_sub['tree_sextile'] == sx]
        row = (f"  {sx:>8} {len(grp):>5} {grp['tree_count'].mean():>11.1f} "
               f"{grp['txn_conv'].mean():>13.6f} {grp['txn_conv'].median():>13.6f} ")
        for q in quarters_sorted:
            q_grp = ind_q[(ind_q['TRDAR_CD'].isin(sx_districts)) & (ind_q['quarter'] == q)]
            if len(q_grp) > 0:
                row += f"| {q_grp['txn_conv'].median():>13.6f} "
            else:
                row += f"|           n/a "
        print(row)

# ============================================================
# ANALYSIS 5: 골목상권 only
# ============================================================
print("\n" + "=" * 90)
print("  ANALYSIS 5: Alley Commercial Districts Only (골목상권)")
print("  Removing major road location confound")
print("=" * 90)

merged_alley = merged[merged['TRDAR_SE_CD_NM'] == '골목상권'].copy()
print(f"골목상권 districts: {merged_alley['TRDAR_CD'].nunique()}, rows: {len(merged_alley):,}")

if merged_alley['TRDAR_CD'].nunique() >= 20:
    # 5-A: Industry correlations
    print("\n--- 5-A: Industry-level Correlations (골목상권 only) ---")
    ind_dist_alley = run_analysis_1(merged_alley, "(골목상권)")

    # 5-B: Quarterly
    print("\n--- 5-B: Quarterly Correlations (골목상권 only) ---")
    q_dist_alley = run_analysis_2(merged_alley, "(골목상권)")

    # 5-C: Industry x Quarter for 골목상권
    print("\n--- 5-C: Industry x Quarter (골목상권 only) ---")
    iq_alley = merged_alley.groupby(['TRDAR_CD', 'industry', 'quarter']).agg(
        sales_cnt=('sales_cnt', 'sum'),
        pop=('TOT_FLPOP_CO', 'first'),
        tree_count=('tree_count_500m', 'first')
    ).reset_index()
    iq_alley['txn_conv'] = iq_alley['sales_cnt'] / iq_alley['pop']

    header = f"{'Industry':<20}"
    for q in quarters_sorted:
        ql = quarter_labels.get(q, str(q))
        header += f" | {ql:>18}"
    print(f"\n{header}")
    print("-" * (20 + len(quarters_sorted) * 21))

    for ind in key_industries:
        row = f"{ind:<20}"
        for q in quarters_sorted:
            sub = iq_alley[(iq_alley['industry'] == ind) & (iq_alley['quarter'] == q)]
            if len(sub) >= 20:
                rho, p = spearmanr(sub['tree_count'], sub['txn_conv'])
                row += f" | {rho:>7.4f}{sig_marker(p):>4} n={len(sub):>4}"
            else:
                row += f" |       n/a  n={len(sub):>4}"
        print(row)

    # 5-D: Sextile for 골목상권
    print("\n--- 5-D: Tree Count Sextile (골목상권 only, MEDIAN) ---")
    dist_alley = merged_alley.groupby('TRDAR_CD').agg(
        tree_count=('tree_count_500m', 'first'),
        mean_crown=('mean_crown_500m', 'first'),
    ).reset_index()
    
    q_conv_a = merged_alley.groupby(['TRDAR_CD', 'quarter']).agg(
        total_cnt=('sales_cnt', 'sum'),
        pop=('TOT_FLPOP_CO', 'first')
    ).reset_index()
    q_conv_a['txn_conv'] = q_conv_a['total_cnt'] / q_conv_a['pop']
    
    for q in quarters_sorted:
        q_sub = q_conv_a[q_conv_a['quarter'] == q][['TRDAR_CD', 'txn_conv']].rename(
            columns={'txn_conv': f'txn_Q{q%10}'})
        dist_alley = dist_alley.merge(q_sub, on='TRDAR_CD', how='left')
    
    q_cols_a = [f'txn_Q{q%10}' for q in quarters_sorted]
    dist_alley['txn_conv_overall'] = dist_alley[q_cols_a].mean(axis=1)
    dist_alley['tree_sextile'] = pd.qcut(dist_alley['tree_count'], 6, labels=False, duplicates='drop') + 1

    print(f"\n{'Sextile':>8} {'N':>5} {'Mean Trees':>11} {'Med Conv':>13} ", end='')
    for q in quarters_sorted:
        ql = quarter_labels.get(q, str(q))
        print(f"| {ql:>13} ", end='')
    print()
    print("-" * (35 + len(quarters_sorted) * 16))
    
    for sx in sorted(dist_alley['tree_sextile'].unique()):
        grp = dist_alley[dist_alley['tree_sextile'] == sx]
        row = f"{sx:>8} {len(grp):>5} {grp['tree_count'].mean():>11.1f} {grp['txn_conv_overall'].median():>13.4f} "
        for q in quarters_sorted:
            col = f'txn_Q{q%10}'
            row += f"| {grp[col].median():>13.4f} "
        print(row)
else:
    print("ERROR: Not enough 골목상권 districts found. Check data.")

# ============================================================
# ANALYSIS 6: Sextile by mean_crown_500m
# ============================================================
print("\n" + "=" * 90)
print("  ANALYSIS 6: Sextile Analysis by Mean Crown Width (6 groups)")
print("=" * 90)

dist_crown = dist_all[dist_all['mean_crown'] > 0].copy()
dist_crown['crown_sextile'] = pd.qcut(dist_crown['mean_crown'], 6, labels=False, duplicates='drop') + 1

print(f"\nDistricts with trees: {len(dist_crown)}")

# MEAN table
print(f"\n{'Sextile':>8} {'N':>5} {'CrownRange':>18} {'MeanCrown':>10} {'Mean Trees':>11} {'Overall Conv':>13} ", end='')
for q in quarters_sorted:
    ql = quarter_labels.get(q, str(q))
    print(f"| {ql:>13} ", end='')
print()
print("-" * (60 + len(quarters_sorted) * 16))

for sx in sorted(dist_crown['crown_sextile'].unique()):
    grp = dist_crown[dist_crown['crown_sextile'] == sx]
    cr = f"[{grp['mean_crown'].min():.1f}-{grp['mean_crown'].max():.1f}]"
    row = (f"{sx:>8} {len(grp):>5} {cr:>18} {grp['mean_crown'].mean():>10.2f} "
           f"{grp['tree_count'].mean():>11.1f} {grp['txn_conv_overall'].mean():>13.4f} ")
    for q in quarters_sorted:
        col = f'txn_Q{q%10}'
        row += f"| {grp[col].mean():>13.4f} "
    print(row)

# MEDIAN table
print(f"\n{'Sextile':>8} {'N':>5} {'MeanCrown':>10} {'Mean Trees':>11} {'MEDIAN Conv':>13} ", end='')
for q in quarters_sorted:
    ql = quarter_labels.get(q, str(q))
    print(f"| {ql:>13} ", end='')
print("  [MEDIAN]")
print("-" * (45 + len(quarters_sorted) * 16))

for sx in sorted(dist_crown['crown_sextile'].unique()):
    grp = dist_crown[dist_crown['crown_sextile'] == sx]
    row = (f"{sx:>8} {len(grp):>5} {grp['mean_crown'].mean():>10.2f} "
           f"{grp['tree_count'].mean():>11.1f} {grp['txn_conv_overall'].median():>13.4f} ")
    for q in quarters_sorted:
        col = f'txn_Q{q%10}'
        row += f"| {grp[col].median():>13.4f} "
    print(row)

# Crown sextile for key industries
print("\n--- Crown Width Sextile for Key Industries (MEDIAN) ---")
for ind in ['커피-음료', '한식음식점', '호프-간이주점']:
    ind_sub = ind_dist_all[ind_dist_all['industry'] == ind].copy()
    ind_sub = ind_sub[ind_sub['mean_crown'] > 0].copy()
    if len(ind_sub) < 30:
        print(f"\n{ind}: insufficient data")
        continue
    ind_sub['crown_sextile'] = pd.qcut(ind_sub['mean_crown'], 6, labels=False, duplicates='drop') + 1
    
    ind_q = iq_data[iq_data['industry'] == ind].copy()
    
    print(f"\n  {ind}:")
    print(f"  {'Sextile':>8} {'N':>5} {'MeanCrown':>10} {'MeanConv':>13} {'MedianConv':>13} ", end='')
    for q in quarters_sorted:
        ql = quarter_labels.get(q, str(q))
        print(f"| {ql:>13} ", end='')
    print()
    print(f"  " + "-" * (48 + len(quarters_sorted) * 16))
    
    for sx in sorted(ind_sub['crown_sextile'].unique()):
        sx_districts = ind_sub[ind_sub['crown_sextile'] == sx]['TRDAR_CD'].values
        grp = ind_sub[ind_sub['crown_sextile'] == sx]
        row = (f"  {sx:>8} {len(grp):>5} {grp['mean_crown'].mean():>10.2f} "
               f"{grp['txn_conv'].mean():>13.6f} {grp['txn_conv'].median():>13.6f} ")
        for q in quarters_sorted:
            q_grp = ind_q[(ind_q['TRDAR_CD'].isin(sx_districts)) & (ind_q['quarter'] == q)]
            if len(q_grp) > 0:
                row += f"| {q_grp['txn_conv'].median():>13.6f} "
            else:
                row += f"|           n/a "
        print(row)

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 90)
print("  SUMMARY OF KEY FINDINGS")
print("=" * 90)

# Top positive correlations
_tmp = []
for ind_name, grp in ind_dist_all.groupby('industry'):
    if len(grp) >= 20:
        rho_v, p_v = spearmanr(grp['tree_count'], grp['txn_conv'])
        _tmp.append({'industry': ind_name, 'rho': rho_v, 'p': p_v, 'n': len(grp)})
top_pos = sorted(_tmp, key=lambda x: x['rho'], reverse=True)[:10]

print("\nTop 10 industries by Spearman rho (tree_count vs txn_conversion):")
for i, r in enumerate(top_pos, 1):
    print(f"  {i:>2}. {r['industry']:<20} rho={r['rho']:>7.4f}  p={r['p']:.4g} {sig_marker(r['p'])}  (n={r['n']})")

# Seasonal pattern
print("\nSeasonal pattern (overall Spearman rho vs tree_count):")
for q in quarters_sorted:
    qd = q_conv[q_conv['quarter'] == q].merge(
        comm_tree[['TRDAR_CD', 'tree_count_500m']], on='TRDAR_CD')
    rho, p = spearmanr(qd['tree_count_500m'], qd['txn_conv'])
    ql = quarter_labels.get(q, str(q))
    print(f"  {ql}: rho={rho:.4f}, p={p:.4g} {sig_marker(p)}")

# 골목상권 vs 전체
print("\n골목상권 vs All districts (overall Spearman, key industries):")
for ind in ['커피-음료', '한식음식점', '호프-간이주점']:
    # All
    all_grp = ind_dist_all[ind_dist_all['industry'] == ind]
    rho_all, p_all = spearmanr(all_grp['tree_count'], all_grp['txn_conv'])
    # Alley
    alley_grp = ind_dist_alley[ind_dist_alley['industry'] == ind] if 'ind_dist_alley' in dir() else None
    if alley_grp is not None and len(alley_grp) >= 20:
        rho_a, p_a = spearmanr(alley_grp['tree_count'], alley_grp['txn_conv'])
        print(f"  {ind}: ALL rho={rho_all:.4f}{sig_marker(p_all)} | 골목 rho={rho_a:.4f}{sig_marker(p_a)}")
    else:
        print(f"  {ind}: ALL rho={rho_all:.4f}{sig_marker(p_all)} | 골목 n/a")

print("\n" + "=" * 90)
print("  ANALYSIS COMPLETE")
print("=" * 90)
