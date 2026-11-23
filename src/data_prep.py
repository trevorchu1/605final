from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

TARGET = "satisfaction"
TARGET_BIN = "satisfied"  # 1 = satisfied, 0 = neutral/dissatisfied

CAT_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUM_COLS = ["Age", "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
DELAY_COLS = ["Departure Delay in Minutes", "Arrival Delay in Minutes"]
RATING_COLS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]
ID_COLS = ["Unnamed: 0", "id"]
CLASS_ORDER = ["Eco", "Eco Plus", "Business"]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    return train, test

# missing value summary
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        zeros = int((df[col] == 0).sum()) if col in RATING_COLS else 0
        if nulls or zeros:
            rows.append({
                "column": col,
                "null values": nulls,
                "0 = not applicable": zeros,
                "% of rows": round(100 * (nulls + zeros) / len(df), 2),
            })
    return pd.DataFrame(rows).sort_values("% of rows", ascending=False).reset_index(drop=True)

# outlier summary for numeric columns
def outlier_summary(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    cols = cols or NUM_COLS
    rows = []
    for col in cols:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({
            "column": col,
            "Q1": q1, "Q3": q3, "upper fence": hi,
            "max": s.max(),
            "outliers": n_out,
            "% outliers": round(100 * n_out / len(s), 2),
        })
    return pd.DataFrame(rows)

# cleaning steps
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    report = {"rows_in": len(df)}

    # drop id columns not needed for modeling
    dropped = [c for c in ID_COLS if c in out.columns]
    out = out.drop(columns=dropped)
    report["dropped_columns"] = dropped

    # 0 means N/A in this survey, convert to NaN
    zeros = {c: int((out[c] == 0).sum()) for c in RATING_COLS}
    out[RATING_COLS] = out[RATING_COLS].replace(0, np.nan)
    report["rating_zeros_to_nan"] = {c: n for c, n in zeros.items() if n}

    # arrival delay is missing for some flights, but departure delay is always present. Fill arrival delay with departure delay, since they are highly correlated.
    dep, arr = out["Departure Delay in Minutes"], out["Arrival Delay in Minutes"]
    report["arrival_delay_nulls"] = int(arr.isna().sum())
    report["delay_pearson_r"] = float(dep.corr(arr))
    out["Arrival Delay in Minutes"] = arr.fillna(dep)

    # keep outliers, likely real data
    report["outliers_kept"] = True

    # binary target column for modeling
    out[TARGET_BIN] = (out[TARGET] == "satisfied").astype(int)

    # ordered category for class
    out["Class"] = pd.Categorical(out["Class"], categories=CLASS_ORDER, ordered=True)

    report["rows_out"] = len(out)
    return out, report
