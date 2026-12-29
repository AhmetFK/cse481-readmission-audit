"""Step 5, mitigation 1 (A5): reweighing (pre-processing), Kamiran & Calders (2012).

Every training row gets the weight

    w(g, y) = P(g) * P(y) / P(g, y)

computed on the TRAINING split only, so that in the weighted training data the
readmission label is independent of the group. The model is then refitted with
these weights. Everything else is the same as step 2:
* same patient split and seed, same pipeline (the scaler and the one-hot
  encoder are fitted without weights, only the logistic regression uses them);
* thresholds (top 10/20/30%) chosen again on the VALIDATION scores of the new
  model, so the 20% capacity is kept (decision K2); the test set is scored once.

Groups: race_pooled = 4 groups (AfricanAmerican, Caucasian, Pooled
(Asian+Hispanic+Other), Unknown), history.md step 3 "grup kullanım kuralı".
Race is used only to compute the weights; it is not a model input.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data
from src.bootstrap import bootstrap_ci, ci_text, intersection_ci
from src.fairness import (MAIN_FLAG, ORDER, POOLED_LABEL, POOLED_RACE, SMALL_CELL,
                          add_intersections, load_predictions)
from src.model import (FLAG_RATES, build_pipeline, prediction_frame, score_metrics,
                       threshold_metrics, top_k_threshold)
from src.split import SEED, patient_split

GROUP_COL = "race_pooled"
RW_PRED_FILE = data.DATA_DIR / "test_predictions_reweighed.csv"


def kamiran_calders_weights(groups: pd.Series, y: pd.Series) -> tuple[np.ndarray, pd.DataFrame]:
    """Weight per row and the weight table (group x label)."""
    p_g = groups.value_counts(normalize=True)
    p_y = y.value_counts(normalize=True)
    p_gy = pd.crosstab(groups, y, normalize=True)
    table = pd.DataFrame({lab: p_g * p_y[lab] / p_gy[lab] for lab in (0, 1)})
    w = np.array([table.at[g, lab] for g, lab in zip(groups, y)])
    return w, table


def run(seed: int = SEED, weighted: bool = True) -> dict:
    """Refit the step 2 pipeline with reweighing weights; save test predictions.

    weighted=False refits without weights; it must reproduce step 2 exactly
    (used as a check).
    """
    df = data.clean(data.load_raw())
    y, groups, X = data.make_target(df), data.make_groups(df), data.make_features(df)
    idx = patient_split(df, y, seed)
    tr = idx["train"]

    g_train = groups.loc[tr, "race"].replace(POOLED_RACE)
    w, table = kamiran_calders_weights(g_train, y.loc[tr])
    if not weighted:
        w = np.ones(len(tr))

    model = build_pipeline(X.loc[tr])
    model.fit(X.loc[tr], y.loc[tr], clf__sample_weight=w)

    p = {k: model.predict_proba(X.loc[v])[:, 1] for k, v in idx.items()}
    yy = {k: y.loc[v].to_numpy() for k, v in idx.items()}
    thresholds = {r: top_k_threshold(p["val"], r) for r in FLAG_RATES}

    scores = pd.DataFrame({k: score_metrics(yy[k], p[k]) for k in ["train", "val", "test"]}).T
    decisions = pd.DataFrame([
        {"split": k, "flag_rate": r, **threshold_metrics(yy[k], p[k], t)}
        for k in ["val", "test"] for r, t in thresholds.items()])
    pred = prediction_frame(df, groups, idx["test"], yy["test"], p["test"], thresholds)
    if weighted:
        pred.to_csv(RW_PRED_FILE, index=False)
    return {"weights": table.reindex(ORDER[GROUP_COL]), "thresholds": thresholds,
            "scores": scores, "decisions": decisions, "predictions": pred}


def load_both() -> dict:
    """Test predictions of the baseline and the reweighed model."""
    if not RW_PRED_FILE.exists():
        raise FileNotFoundError(f"{RW_PRED_FILE} is missing: run `python -m src.reweighing` first.")
    return {"baseline": add_intersections(load_predictions("test")),
            "reweighed": add_intersections(pd.read_csv(RW_PRED_FILE))}


def overall_table(both: dict, flag: str = MAIN_FLAG) -> pd.DataFrame:
    """Threshold-free and decision metrics on test, baseline vs reweighed."""
    rows = {}
    for name, d in both.items():
        y, s, f = d["y"].to_numpy(), d["score"].to_numpy(), d[flag].to_numpy()
        m = score_metrics(y, s)
        tp = int(((f == 1) & (y == 1)).sum())
        rows[name] = {"roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "brier": m["brier"],
                      "n_flagged": int(f.sum()), "recall": tp / y.sum(),
                      "precision": tp / f.sum(), "readmitted_found": tp}
    return pd.DataFrame(rows).T


def group_by_model(both: dict, attr: str = GROUP_COL, flag: str = MAIN_FLAG, **kw) -> pd.DataFrame:
    """Group metrics with 95% intervals (recall, FPR, calibration) for both models."""
    return pd.concat({name: bootstrap_ci(d, attr, flag, **kw)[0] for name, d in both.items()},
                     names=["model"])


def gap_by_model(both: dict, flag: str = MAIN_FLAG, **kw) -> pd.DataFrame:
    """Main recall / FPR gaps with 95% intervals for both models (same set as step 5a)."""
    rows = []
    for name, d in both.items():
        parts = [bootstrap_ci(d, a, flag, **kw)[1].drop(index="all groups")
                 for a in ("race_pooled", "gender", "age_band")]
        parts.append(intersection_ci(d, "race_gender", flag, **kw)[1].drop(index="all groups"))
        g = pd.concat(parts)
        g = g[(g.index != "max - min") & ~g.index.duplicated()]
        g["model"] = name
        rows.append(g)
    return pd.concat(rows).reset_index().set_index(["comparison", "model"])


def calib_by_model(both: dict, **kw) -> pd.DataFrame:
    """Within-group calibration gap (mean score - base rate) with 95% intervals,
    for the race groups and the race x gender cells (Kleinberg trade-off, A7)."""
    out = {}
    for name, d in both.items():
        a = bootstrap_ci(d, GROUP_COL, MAIN_FLAG, **kw)[0]
        b = intersection_ci(d, "race_gender", MAIN_FLAG, **kw)[0]
        b = b.loc[[i for i in b.index if i.split(" × ")[0] in ("AfricanAmerican", "Caucasian")]]
        out[name] = pd.concat([a, b])
    return pd.concat(out, names=["model"])


def plot_reliability_both(both: dict, ax=None, lim: float = 0.3):
    """Reliability curves of the 4 race groups, baseline (left) vs reweighed (right)."""
    from sklearn.calibration import calibration_curve
    if ax is None:
        _, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    markers = ["o", "s", "^", "D"]
    for a, (name, d) in zip(ax, both.items()):
        for i, grp in enumerate(ORDER[GROUP_COL]):
            dd = d[d[GROUP_COL] == grp]
            small = dd["y"].sum() < SMALL_CELL
            frac, mean_p = calibration_curve(dd["y"], dd["score"], n_bins=5 if small else 10,
                                             strategy="quantile")
            a.plot(mean_p, frac, marker=markers[i], ms=4, ls="--" if small else "-",
                   lw=2.2 if grp == POOLED_LABEL else (1 if small else 1.8),
                   color="black" if grp == POOLED_LABEL else None, alpha=0.6 if small else 1,
                   label=grp + (" (small)" if small else ""))
        a.plot([0, lim], [0, lim], c="grey", lw=1, ls=":")
        a.set_xlim(0, lim); a.set_ylim(0, lim)
        a.set_title(name); a.set_xlabel("mean predicted risk (bin)")
        a.legend(fontsize=7, loc="upper left")
    ax[0].set_ylabel("observed readmission rate <30 days")
    return ax


if __name__ == "__main__":
    # python -m src.reweighing  -> refits with weights, saves test predictions, prints a summary.
    pd.set_option("display.width", 200)
    out = run()
    print("\nKamiran & Calders weights (train):\n", out["weights"].round(3))
    print("\nThresholds (validation):", {f"{int(r * 100)}%": round(t, 4) for r, t in out["thresholds"].items()})
    both = load_both()
    print("\nTest, overall (top 20%):\n", overall_table(both).round(3).to_string())
    g = gap_by_model(both)
    print("\nTest, gaps (95% CI):\n",
          pd.concat([ci_text(g, "recall_gap"), ci_text(g, "fpr_gap")], axis=1).to_string())
    c = calib_by_model(both)
    print("\nTest, recall and calibration gap by group (95% CI):\n",
          pd.concat([c[["n_pos"]], ci_text(c, "recall"), ci_text(c, "calib_gap")], axis=1).to_string())
