#hypothesis tests for numeric and categorical variables
import numpy as np
import pandas as pd
from scipy import stats

from data_prep import RATING_COLS, TARGET_BIN


def chi_square_class(df: pd.DataFrame) -> dict:
    # H0: satisfaction is independent of class
    table = pd.crosstab(df["Class"], df[TARGET_BIN])
    table.columns = ["neutral or dissatisfied", "satisfied"]
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * k)))
    rates = (table["satisfied"] / table.sum(axis=1)).rename("satisfaction rate")
    return {
        "table": table,
        "rates": rates,
        "chi2": float(chi2),
        "p": float(p),
        "dof": int(dof),
        "min_expected": float(expected.min()),
        "cramers_v": cramers_v,
        "n": int(n),
    }


def delay_by_satisfaction(df: pd.DataFrame, col: str = "Departure Delay in Minutes") -> dict:
    # H0: mean delay is the same for satisfied vs. neutral/dissatisfied passengers
    sat = df.loc[df[TARGET_BIN] == 1, col]
    dis = df.loc[df[TARGET_BIN] == 0, col]
    t, p_t = stats.ttest_ind(sat, dis, equal_var=False)
    u, p_u = stats.mannwhitneyu(sat, dis, alternative="two-sided")
    rank_biserial = float(1 - 2 * u / (len(sat) * len(dis)))
    pooled_sd = np.sqrt((sat.var() + dis.var()) / 2)
    cohens_d = float((sat.mean() - dis.mean()) / pooled_sd)
    summary = pd.DataFrame({
        "n": [len(sat), len(dis)],
        "mean": [sat.mean(), dis.mean()],
        "median": [sat.median(), dis.median()],
        "std": [sat.std(), dis.std()],
        "% with no delay": [100 * (sat == 0).mean(), 100 * (dis == 0).mean()],
    }, index=["satisfied", "neutral or dissatisfied"])
    return {
        "column": col,
        "summary": summary,
        "welch_t": float(t), "welch_p": float(p_t),
        "mw_u": float(u), "mw_p": float(p_u),
        "rank_biserial": rank_biserial,
        "cohens_d": cohens_d,
        "skew": float(df[col].skew()),
    }


def spearman_pairs(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    # pairwise spearman correlation and p-values for a list of numeric columns
    k = len(cols)
    rho = pd.DataFrame(np.eye(k), index=cols, columns=cols)
    pval = pd.DataFrame(np.zeros((k, k)), index=cols, columns=cols)
    for i in range(k):
        for j in range(i + 1, k):
            pair = df[[cols[i], cols[j]]].dropna()
            r, p = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            rho.iloc[i, j] = rho.iloc[j, i] = r
            pval.iloc[i, j] = pval.iloc[j, i] = p
    return rho, pval


def top_pairs(rho: pd.DataFrame, pval: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    rows = []
    cols = list(rho.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rows.append({"variable 1": cols[i], "variable 2": cols[j],
                         "Spearman rho": rho.iloc[i, j], "p-value": pval.iloc[i, j]})
    out = pd.DataFrame(rows)
    return out.reindex(out["Spearman rho"].abs().sort_values(ascending=False).index).head(n)


def ratings_vs_target(df: pd.DataFrame) -> pd.DataFrame:
    # spearman correlation of each rating column with the binary target variable
    rows = []
    for col in RATING_COLS:
        pair = df[[col, TARGET_BIN]].dropna()
        r, p = stats.spearmanr(pair[col], pair[TARGET_BIN])
        rows.append({"rating": col, "Spearman rho": r, "p-value": p, "n": len(pair)})
    return pd.DataFrame(rows).sort_values("Spearman rho", ascending=False).reset_index(drop=True)


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
