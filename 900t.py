# ============================================================
# CA1 vs CA2: Brunner-Munzel / Mann-Whitney U / Chi-square
# 依赖: pandas, numpy, scipy, openpyxl
# pip install pandas numpy scipy openpyxl
# ============================================================

from scipy.stats import brunnermunzel
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
import warnings
warnings.filterwarnings("ignore")

# ===================== 配置区：按你的文件改这里 =====================
FILE = r"C:\Users\garci\Downloads\PY\data.xlsx"                 # 你的数据文件
SHEET = 0                                                       # 第一个 sheet；也可写 sheet 名
GROUP_COL = "group"                                             # 组别列名
ID_COL = "id"                                                   # 语料编号列名，可不存在
GROUP_CA1 = "CA1"
GROUP_CA2 = "CA2"

DIMENSIONS = [
    "Target Evaluation",
    "Speaker Effect",
    "Utterance Evaluative Polarity",
]

OUTPUT = r"C:\Users\garci\Downloads\PY\results.xlsx"
BOOTSTRAP_N = 1000              # Cliff's delta 的 bootstrap CI 次数；0 表示关闭
RANDOM_SEED = 42

# 如果 CA1 和 CA2 分别在两个 sheet，把下面设为 True
TWO_SHEETS = True
SHEET_CA1 = "CA1"
SHEET_CA2 = "CA2"
# ================================================================


def load_data():
    if TWO_SHEETS:
        df1 = pd.read_excel(FILE, sheet_name=SHEET_CA1, engine="openpyxl")
        df1[GROUP_COL] = GROUP_CA1
        df2 = pd.read_excel(FILE, sheet_name=SHEET_CA2, engine="openpyxl")
        df2[GROUP_COL] = GROUP_CA2
        return pd.concat([df1, df2], ignore_index=True)
    return pd.read_excel(FILE, sheet_name=SHEET, engine="openpyxl")


def to_scores(series):
    """把 NA/na/N/A/#N/A/空 等转成 NaN，其余转数值"""
    s = series.replace(
        ["NA", "na", "N/A", "n/a", "#N/A", "NaN", "nan", ""], np.nan
    )
    return pd.to_numeric(s, errors="coerce")


def cliffs_delta(x, y):
    """
    Cliff's delta，方向：正 = x(CA1) 评分更高
    同时返回 U1 (对 x 的 Mann-Whitney U)
    """
    y_sorted = np.sort(y)
    left = np.searchsorted(y_sorted, x, side="left")
    right = np.searchsorted(y_sorted, x, side="right")
    u1 = left.sum() + 0.5 * (right - left).sum()
    delta = 2 * u1 / (len(x) * len(y)) - 1
    return delta, u1


def bootstrap_cliffs_ci(x, y, n_boot=1000, seed=42, alpha=0.05):
    if n_boot <= 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    n1, n2 = len(x), len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        xb = rng.choice(x, size=n1, replace=True)
        yb = rng.choice(y, size=n2, replace=True)
        d, _ = cliffs_delta(xb, yb)
        deltas[i] = d
    lo, hi = np.percentile(deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return lo, hi


def fdr_bh(pvals):
    """Benjamini-Hochberg FDR 校正，保留 NaN"""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    mask = ~np.isnan(p)
    if mask.sum() == 0:
        return out
    pm = p[mask]
    n = len(pm)
    order = np.argsort(pm)
    ranked = pm[order]
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    tmp = np.empty(n)
    tmp[order] = adj
    out[mask] = tmp
    return out


def chi2_analysis(x, y, collapse=False):
    """
    2 x k 卡方。
    collapse=False: 类别 -3..3
    collapse=True: 合并为 <=-2, -1, 0, 1, >=2
    """
    if collapse:
        def f(v):
            if v <= -2:
                return -2
            if v >= 2:
                return 2
            return int(v)
        xc = np.array([f(v) for v in x])
        yc = np.array([f(v) for v in y])
        cats = np.array([-2, -1, 0, 1, 2])
        x_use, y_use = xc, yc
    else:
        cats = np.arange(-3, 4)
        x_use, y_use = x, y

    obs = np.array([
        [np.sum(x_use == c) for c in cats],
        [np.sum(y_use == c) for c in cats],
    ])
    keep = obs.sum(axis=0) > 0
    obs = obs[:, keep]
    cats_used = cats[keep]

    if obs.shape[1] < 2:
        return None

    chi2, p, dof, expected = chi2_contingency(obs, correction=False)
    n_total = obs.sum()
    cramers_v = np.sqrt(chi2 / n_total)  # 2 x k 表

    return {
        "chi2": chi2,
        "p": p,
        "df": dof,
        "cramers_v": cramers_v,
        "min_expected": expected.min(),
        "pct_expected_lt5": (expected < 5).mean(),
        "obs": obs,
        "expected": expected,
        "cats": cats_used,
    }


# ===================== 主流程 =====================
df = load_data()

assert GROUP_COL in df.columns, f"缺少组别列 {GROUP_COL}"
for d in DIMENSIONS:
    assert d in df.columns, f"缺少评分列 {d}"

results = []
cat_rows = []
na_rows = []
expected_rows = []

for dim in DIMENSIONS:
    print(f"\n处理维度: {dim}")

    df["_score"] = to_scores(df[dim])
    df["_is_na"] = df["_score"].isna()

    ca1_all = df[df[GROUP_COL] == GROUP_CA1]
    ca2_all = df[df[GROUP_COL] == GROUP_CA2]

    x = ca1_all.loc[~ca1_all["_is_na"], "_score"].astype(float).values
    y = ca2_all.loc[~ca2_all["_is_na"], "_score"].astype(float).values

    n1, n2 = len(x), len(y)
    n1_all, n2_all = len(ca1_all), len(ca2_all)

    # ---- NA 率检验 ----
    na_table = np.array([
        [int(ca1_all["_is_na"].sum()), int((~ca1_all["_is_na"]).sum())],
        [int(ca2_all["_is_na"].sum()), int((~ca2_all["_is_na"]).sum())],
    ])
    try:
        expected_na = chi2_contingency(na_table)[3]
        if na_table.min() < 5 or (expected_na < 5).any():
            _, na_p = fisher_exact(na_table)
            na_test = "Fisher"
        else:
            _, na_p, _, _ = chi2_contingency(na_table, correction=False)
            na_test = "Chi2"
    except Exception:
        na_p, na_test = np.nan, "NA"

    na_rows.append({
        "dimension": dim,
        "n_CA1_all": n1_all,
        "n_CA2_all": n2_all,
        "n_CA1_NA": int(ca1_all["_is_na"].sum()),
        "n_CA2_NA": int(ca2_all["_is_na"].sum()),
        "NA_rate_CA1": ca1_all["_is_na"].mean(),
        "NA_rate_CA2": ca2_all["_is_na"].mean(),
        "NA_test": na_test,
        "NA_p": na_p,
    })

    row = {
        "dimension": dim,
        "n_CA1_valid": n1,
        "n_CA2_valid": n2,
        "median_CA1": np.median(x) if n1 else np.nan,
        "IQR_CA1": (np.percentile(x, 75) - np.percentile(x, 25)) if n1 else np.nan,
        "median_CA2": np.median(y) if n2 else np.nan,
        "IQR_CA2": (np.percentile(y, 75) - np.percentile(y, 25)) if n2 else np.nan,
    }

    # ---- 类别百分比 ----
    for c in range(-3, 4):
        cat_rows.append({
            "dimension": dim,
            "score": c,
            "CA1_count": int(np.sum(x == c)),
            "CA1_pct": float(np.mean(x == c)) if n1 else np.nan,
            "CA2_count": int(np.sum(y == c)),
            "CA2_pct": float(np.mean(y == c)) if n2 else np.nan,
        })

    if n1 >= 2 and n2 >= 2:
        # ---- Brunner-Munzel ----
        if brunnermunzel is not None:
            try:
                bm_stat, bm_p = brunnermunzel(
                    x, y, alternative="two-sided", distribution="t"
                )
            except Exception:
                bm_stat, bm_p = np.nan, np.nan
        else:
            bm_stat, bm_p = np.nan, np.nan
        row["BM_stat"] = bm_stat
        row["BM_p"] = bm_p

        # ---- Mann-Whitney U ----
        try:
            mwu = mannwhitneyu(
                x, y, alternative="two-sided",
                method="asymptotic", use_continuity=True
            )
            mwu_u, mwu_p = mwu.statistic, mwu.pvalue
        except TypeError:
            mwu = mannwhitneyu(x, y, alternative="two-sided")
            mwu_u, mwu_p = mwu.statistic, mwu.pvalue
        row["MWU_U_CA1"] = mwu_u
        row["MWU_p"] = mwu_p

        # ---- Cliff's delta ----
        delta, _ = cliffs_delta(x, y)
        row["Cliffs_delta"] = delta
        row["effect_direction"] = "正=CA1更高"

        ci_lo, ci_hi = bootstrap_cliffs_ci(
            x, y, n_boot=BOOTSTRAP_N, seed=RANDOM_SEED
        )
        row["Cliffs_delta_CI_low"] = ci_lo
        row["Cliffs_delta_CI_high"] = ci_hi

        # ---- 卡方（原始7类）----
        c7 = chi2_analysis(x, y, collapse=False)
        if c7 is not None:
            row["Chi2_stat"] = c7["chi2"]
            row["Chi2_p"] = c7["p"]
            row["Chi2_df"] = c7["df"]
            row["Cramers_V"] = c7["cramers_v"]
            row["Chi2_min_expected"] = c7["min_expected"]
            row["Chi2_pct_expected_lt5"] = c7["pct_expected_lt5"]
            expected_rows.append({
                "dimension": dim,
                "version": "7cat",
                "min_expected": c7["min_expected"],
                "pct_expected_lt5": c7["pct_expected_lt5"],
                "expected_matrix": str(np.round(c7["expected"], 2).tolist()),
            })
        else:
            row["Chi2_stat"] = np.nan
            row["Chi2_p"] = np.nan
            row["Chi2_df"] = np.nan
            row["Cramers_V"] = np.nan
            row["Chi2_min_expected"] = np.nan
            row["Chi2_pct_expected_lt5"] = np.nan

        # ---- 卡方（合并类别：<=-2, -1, 0, 1, >=2）----
        cc = chi2_analysis(x, y, collapse=True)
        if cc is not None:
            row["Chi2_collapsed_stat"] = cc["chi2"]
            row["Chi2_collapsed_p"] = cc["p"]
            row["Chi2_collapsed_df"] = cc["df"]
            row["Chi2_collapsed_min_expected"] = cc["min_expected"]
            row["Chi2_collapsed_pct_expected_lt5"] = cc["pct_expected_lt5"]
            expected_rows.append({
                "dimension": dim,
                "version": "collapsed",
                "min_expected": cc["min_expected"],
                "pct_expected_lt5": cc["pct_expected_lt5"],
                "expected_matrix": str(np.round(cc["expected"], 2).tolist()),
            })
        else:
            row["Chi2_collapsed_stat"] = np.nan
            row["Chi2_collapsed_p"] = np.nan
            row["Chi2_collapsed_df"] = np.nan
            row["Chi2_collapsed_min_expected"] = np.nan
            row["Chi2_collapsed_pct_expected_lt5"] = np.nan

    results.append(row)

# ===================== FDR 校正 =====================
res_df = pd.DataFrame(results)
for pcol in [
    "BM_p", "MWU_p", "Chi2_p", "Chi2_collapsed_p"
]:
    if pcol in res_df.columns:
        res_df[pcol + "_FDR"] = fdr_bh(res_df[pcol].values)

na_df = pd.DataFrame(na_rows)
if "NA_p" in na_df.columns:
    na_df["NA_p_FDR"] = fdr_bh(na_df["NA_p"].values)

# ===================== 输出 =====================
with pd.ExcelWriter(OUTPUT) as writer:
    res_df.to_excel(writer, sheet_name="summary", index=False)
    pd.DataFrame(cat_rows).to_excel(writer, sheet_name="category_pct", index=False)
    na_df.to_excel(writer, sheet_name="na_summary", index=False)
    if expected_rows:
        pd.DataFrame(expected_rows).to_excel(
            writer, sheet_name="chi2_expected", index=False
        )

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n================ 汇总结果 ================")
cols_show = [
    "dimension",
    "n_CA1_valid", "n_CA2_valid",
    "BM_stat", "BM_p", "BM_p_FDR",
    "MWU_U_CA1", "MWU_p", "MWU_p_FDR",
    "Cliffs_delta", "Cliffs_delta_CI_low", "Cliffs_delta_CI_high",
    "Chi2_stat", "Chi2_p", "Chi2_p_FDR",
    "Cramers_V", "Chi2_min_expected", "Chi2_pct_expected_lt5",
]
cols_show = [c for c in cols_show if c in res_df.columns]
print(res_df[cols_show].to_string(index=False))

print("\n================ NA 率 ================")
print(na_df.to_string(index=False))

print(f"\n结果已写入: {OUTPUT}")