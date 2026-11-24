# random forest and logistic regression models, plus evaluation metrics and feature importance
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_prep import CAT_COLS, RATING_COLS, TARGET_BIN

SKEWED = ["Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
FEATURES = CAT_COLS + ["Age"] + SKEWED + RATING_COLS
RANDOM_STATE = 42


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CAT_COLS),
        ("age", StandardScaler(), ["Age"]),
        ("skewed", Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), SKEWED),
        ("ratings", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), RATING_COLS),
    ])


def make_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("prep", make_preprocessor()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "Random Forest": Pipeline([
            ("prep", make_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                random_state=RANDOM_STATE)),
        ]),
    }


def _metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
    }


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    X_tr, y_tr = train[FEATURES], train[TARGET_BIN]
    X_te, y_te = test[FEATURES], test[TARGET_BIN]

    results = {}
    for name, pipe in make_models().items():
        pipe.fit(X_tr, y_tr)
        proba_te = pipe.predict_proba(X_te)[:, 1]
        pred_te = (proba_te >= 0.5).astype(int)
        proba_tr = pipe.predict_proba(X_tr)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, proba_te)
        results[name] = {
            "pipeline": pipe,
            "test": _metrics(y_te, pred_te, proba_te),
            "train": _metrics(y_tr, (proba_tr >= 0.5).astype(int), proba_tr),
            "confusion": confusion_matrix(y_te, pred_te),
            "roc": (fpr, tpr),
        }
    return results


def metrics_table(results: dict, split: str = "test") -> pd.DataFrame:
    return pd.DataFrame({name: r[split] for name, r in results.items()}).T


def _readable(name: str) -> str:
    #replacing sklearn's feature names with more readable versions
    name = name.split("__", 1)[1]
    if name.startswith("missingindicator_"):
        return name.removeprefix("missingindicator_") + ": not applicable"
    for col in CAT_COLS:
        if name.startswith(col + "_"):
            return f"{col} = {name[len(col) + 1:]}"
    return name


def lr_coefficients(results: dict) -> pd.DataFrame:
    pipe = results["Logistic Regression"]["pipeline"]
    names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    df = pd.DataFrame({"feature": [_readable(n) for n in names], "coefficient": coefs})
    return df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)

#shuffle and check for importance of features in the random forest model 
def rf_permutation_importance(results: dict, test: pd.DataFrame,
                              n_samples: int = 5000, n_repeats: int = 5) -> pd.DataFrame:
    pipe = results["Random Forest"]["pipeline"]
    sample = test.sample(n=min(n_samples, len(test)), random_state=RANDOM_STATE)
    r = permutation_importance(pipe, sample[FEATURES], sample[TARGET_BIN],
                               scoring="roc_auc", n_repeats=n_repeats,
                               random_state=RANDOM_STATE, n_jobs=-1)
    return (pd.DataFrame({"feature": FEATURES, "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))
