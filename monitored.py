# -*- coding: utf-8 -*-
"""
对 result.xlsx (Sheet2) 做:
  1) 二次加权 Cohen's kappa (3 个维度) + bootstrap 95%CI
  2) Bland-Altman 分析 (bias, SD, 95% LoA, MAE, RMSE, ±1 分内比例)
  3) 混淆矩阵热图 + Bland-Altman 图
  4) 汇总结果导出 kappa_ba_summary.xlsx
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

FILE = r'C:\Users\garci\Downloads\PY\monitoredresult.xlsx'

# ---------- 1. 读取与清洗 ----------
df = pd.read_excel(FILE, sheet_name='Sheet2', header=0)

def to_num(s):
    return pd.to_numeric(s, errors='coerce').values.astype(float)

ids       = df.iloc[:, 0].astype(str).values
human_te  = to_num(df.iloc[:, 1])   # B 列：Target Evaluation 人工
mach_te   = to_num(df.iloc[:, 2])   # C 列：Target Evaluation 机器
human_se  = to_num(df.iloc[:, 5])   # F 列：Speaker Effect 人工
mach_se   = to_num(df.iloc[:, 6])   # G 列：Speaker Effect 机器
human_uep = to_num(df.iloc[:, 9])   # J 列：Utterance Evaluative Polarity 人工
mach_uep  = to_num(df.iloc[:, 10])  # K 列：Utterance Evaluative Polarity 机器

dims = [
    ('Target Evaluation',            human_te,  mach_te),
    ('Speaker Effect',               human_se,  mach_se),
    ('Utterance Evaluative Polarity', human_uep, mach_uep),
]

# ---------- 2. bootstrap kappa ----------
def bootstrap_kappa(h, m, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(h)
    ks = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            k = cohen_kappa_score(h[idx], m[idx], weights='quadratic')
            if not np.isnan(k):
                ks.append(k)
        except Exception:
            pass
    if len(ks) < 10:
        return np.nan, np.nan
    return tuple(np.percentile(ks, [2.5, 97.5]))

# ---------- 3. 指标计算 ----------
results = []
pairs_data = {}
for name, h, m in dims:
    mask = ~np.isnan(h) & ~np.isnan(m)
    hh, mm = h[mask], m[mask]
    n = len(hh)

    kq = cohen_kappa_score(hh, mm, weights='quadratic')
    kl = cohen_kappa_score(hh, mm, weights='linear')
    ku = cohen_kappa_score(hh, mm)
    ci_lo, ci_hi = bootstrap_kappa(hh, mm)

    diff = hh - mm
    bias = diff.mean()
    sd   = diff.std(ddof=1)

    results.append({
        'Dimension': name,
        'N_pairs': n,
        'Weighted_Kappa_Quadratic': round(kq, 3),
        'Kappa_95CI_low':           round(ci_lo, 3),
        'Kappa_95CI_high':          round(ci_hi, 3),
        'Weighted_Kappa_Linear':    round(kl, 3),
        'Unweighted_Kappa':         round(ku, 3),
        'Exact_Agreement':          round(np.mean(hh == mm), 3),
        'Within_1pt':               round(np.mean(np.abs(diff) <= 1), 3),
        'Bias':                     round(bias, 3),
        'SD_diff':                  round(sd, 3),
        'LoA_lower':                round(bias - 1.96*sd, 3),
        'LoA_upper':                round(bias + 1.96*sd, 3),
        'MAE':                      round(np.mean(np.abs(diff)), 3),
        'RMSE':                     round(np.sqrt(np.mean(diff**2)), 3),
    })
    pairs_data[name] = (hh, mm, ids[mask])

res_df = pd.DataFrame(results)
print("\n=== 汇总结果 ===")
print(res_df.to_string(index=False))

# ---------- 4. NA 一致性 ----------
na_h = np.isnan(human_te)
na_m = np.isnan(mach_te)
print(f"\nNA 一致率: {np.mean(na_h == na_m)*100:.1f}% ({(na_h == na_m).sum()}/{len(na_h)})")
print("NA 不对称条目:")
for i in range(len(ids)):
    if na_h[i] != na_m[i]:
        print(f"  {ids[i]}: 人工={human_te[i]}, 机器={mach_te[i]}")

# ---------- 5. 画图 ----------
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 5.1 Bland-Altman
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (name, h, m) in zip(axes, dims):
    hh, mm, _ = pairs_data[name]
    diff = hh - mm
    mean = (hh + mm) / 2
    bias = diff.mean()
    sd   = diff.std(ddof=1)

    ax.scatter(mean, diff, alpha=0.6, edgecolor='k', s=50)
    ax.axhline(bias,              color='red',  lw=1.5, label=f'Bias = {bias:.2f}')
    ax.axhline(bias + 1.96*sd,    color='red',  ls='--', lw=1.2, label='95% LoA')
    ax.axhline(bias - 1.96*sd,    color='red',  ls='--', lw=1.2)
    ax.axhline(0,                 color='gray', ls=':',  alpha=0.6)
    ax.set_xlabel('Mean of Human & Machine')
    ax.set_ylabel('Human - Machine')
    ax.set_title(name, fontsize=11)
    ax.legend(fontsize=8)
plt.suptitle('Bland-Altman Plots (Human - Machine)', fontsize=13)
plt.tight_layout()
plt.savefig('bland_altman.png', dpi=200, bbox_inches='tight')
plt.close()

# 5.2 混淆矩阵
labels = [-3, -2, -1, 0, 1, 2, 3]
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (name, h, m) in zip(axes, dims):
    hh, mm, _ = pairs_data[name]
    cm = confusion_matrix(hh.astype(int), mm.astype(int), labels=labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=labels, yticklabels=labels, cbar=False)
    ax.set_xlabel('Machine Score')
    ax.set_ylabel('Human Score')
    ax.set_title(name, fontsize=11)
plt.suptitle('Confusion Matrices (Human vs Machine)', fontsize=13)
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------- 6. 导出 ----------
res_df.to_excel('kappa_ba_summary.xlsx', index=False)
print("\n已生成文件: bland_altman.png, confusion_matrices.png, kappa_ba_summary.xlsx")