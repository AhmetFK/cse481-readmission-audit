"""Step 2: baseline logistic regression, threshold choice on validation, test evaluation.

Leakage rule: every fitted step (one-hot categories, rare-category grouping,
scaling, the model, the decision threshold) sees the training split only, and
the threshold is chosen on the validation split. The test split is scored once
and its predictions are saved, so step 3 (fairness) reuses them without
touching the test set again. Validation predictions are saved too: the
post-processing mitigation (ThresholdOptimizer) is fitted on them, never on test.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import data
from src.split import SEED, patient_split

PRED_FILE = data.DATA_DIR / "test_predictions.csv"
VAL_PRED_FILE = data.DATA_DIR / "val_predictions.csv"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# A category seen fewer than this many times in TRAIN is merged into
# "infrequent" (e.g. rare medical_specialty values). 100 rows is ~0.17% of train.
MIN_FREQUENCY = 100
# Flag the riskiest X% of patients: follow-up capacity is limited.
# 0.20 is the main setting; 0.10 and 0.30 are the sensitivity check.
FLAG_RATES = (0.10, 0.20, 0.30)
MAIN_RATE = 0.20


def column_types(X: pd.DataFrame) -> tuple[list, list]:
    """Numeric columns are scaled, everything else is one-hot encoded."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


def build_pipeline(X: pd.DataFrame, min_frequency: int = MIN_FREQUENCY) -> Pipeline:
    """Unfitted preprocessing + logistic regression pipeline."""
    num, cat = column_types(X)
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(min_frequency=min_frequency,
                              handle_unknown="infrequent_if_exist"), cat),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])


def top_k_threshold(scores: np.ndarray, flag_rate: float) -> float:
    """Score cut-off that flags the top `flag_rate` share of `scores`."""
    return float(np.quantile(scores, 1 - flag_rate))


def threshold_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    """Decision metrics for a fixed threshold (flag = score >= thr)."""
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": thr, "selection_rate": pred.mean(),
            "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "fpr": fp / (fp + tn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def score_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """Threshold-free metrics. PR-AUC is compared with the base rate."""
    return {"n": len(y), "base_rate": y.mean(),
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p)}


def coefficients(model: Pipeline) -> pd.DataFrame:
    """Coefficients on the scaled / one-hot inputs, sorted by size."""
    names = model.named_steps["pre"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    out = pd.DataFrame({"feature": names, "coef": coef,
                        "odds_ratio": np.exp(coef)})
    return out.reindex(out["coef"].abs().sort_values(ascending=False).index)


def prediction_frame(df: pd.DataFrame, groups: pd.DataFrame, rows: pd.Index, y: np.ndarray,
                     p: np.ndarray, thresholds: dict) -> pd.DataFrame:
    """Ids, audit groups, label, score and one flag column per validation threshold."""
    pred = groups.loc[rows].copy()
    pred.insert(0, "patient_nbr", df.loc[rows, "patient_nbr"])
    pred.insert(0, "encounter_id", df.loc[rows, "encounter_id"])
    pred["y"] = y
    pred["score"] = p
    for r, t in thresholds.items():
        pred[f"flag_{int(r * 100)}"] = (p >= t).astype(int)
    return pred


def run(seed: int = SEED) -> dict:
    """Full step 2. Returns everything the notebook shows."""
    df = data.clean(data.load_raw())
    y, groups, X = data.make_target(df), data.make_groups(df), data.make_features(df)
    idx = patient_split(df, y, seed)

    model = build_pipeline(X.loc[idx["train"]])
    model.fit(X.loc[idx["train"]], y.loc[idx["train"]])

    p = {k: model.predict_proba(X.loc[v])[:, 1] for k, v in idx.items()}
    yy = {k: y.loc[v].to_numpy() for k, v in idx.items()}

    # Thresholds come from VALIDATION scores only, then stay fixed.
    thresholds = {r: top_k_threshold(p["val"], r) for r in FLAG_RATES}

    scores = pd.DataFrame({k: score_metrics(yy[k], p[k]) for k in ["train", "val", "test"]}).T
    decisions = pd.DataFrame([
        {"split": k, "flag_rate": r, **threshold_metrics(yy[k], p[k], t)}
        for k in ["val", "test"] for r, t in thresholds.items()])

    # Test predictions + audit groups for step 3 (test set is not scored again).
    pred = prediction_frame(df, groups, idx["test"], yy["test"], p["test"], thresholds)
    pred.to_csv(PRED_FILE, index=False)
    # Validation predictions: the ThresholdOptimizer mitigation is fitted on these.
    val_pred = prediction_frame(df, groups, idx["val"], yy["val"], p["val"], thresholds)
    val_pred.to_csv(VAL_PRED_FILE, index=False)

    return {"model": model, "features": X.columns.tolist(), "idx": idx, "y": yy, "p": p, "thresholds": thresholds,
            "scores": scores, "decisions": decisions, "predictions": pred, "val_predictions": val_pred}


if __name__ == "__main__":
    # python -m src.model  -> trains, picks thresholds on val, scores test once.
    pd.set_option("display.width", 140)
    out = run()
    cols = dict((name, c) for name, _, c in out["model"].named_steps["pre"].transformers_)
    print(f"\nfeatures: {len(cols['num'])} numeric, {len(cols['cat'])} categorical "
          f"-> {len(out['model'].named_steps['pre'].get_feature_names_out())} model inputs")
    print("\nThresholds (chosen on validation):",
          {f"{int(r * 100)}%": round(t, 4) for r, t in out["thresholds"].items()})
    print("\nScore metrics:\n", out["scores"].round(4))
    print("\nDecision metrics:\n", out["decisions"].round(4).to_string(index=False))
    print(f"\nTest predictions saved to {PRED_FILE}")
    print(f"Validation predictions saved to {VAL_PRED_FILE}")
