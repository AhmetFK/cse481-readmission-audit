"""Step 5, mitigation 2 (A6): group-specific thresholds (post-processing).

The model is not refitted: the saved validation and test scores of step 2 are
used. Thresholds are chosen on validation, the test set is only looked up once.

Decisions (see history.md, "Mitigation hazırlığı: kapasite kararı K2"):
* groups: race_pooled = 4 groups (AfricanAmerican, Caucasian, Pooled
  (Asian+Hispanic+Other), Unknown); results are still reported for all groups;
* version 1, Fairlearn ThresholdOptimizer (Hardt et al. 2016):
  constraints="true_positive_rate_parity" (main metric is equal opportunity),
  objective="balanced_accuracy_score" (accuracy would flag almost nobody at an
  11% base rate), random_state=42 for its randomised thresholds. It does not
  keep the 20% capacity, so the flag rate is always reported with it;
* version 2, capacity-fixed (our own code): one threshold per group so that
  every group has the same recall r on validation, and r is set by bisection
  so that exactly 20% of validation encounters are flagged. No randomisation.

Scores do not change here, so within-group calibration of the score is the
same as before; only the decisions change.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin

from src import data
from src.bootstrap import bootstrap_ci, ci_text, intersection_ci
from src.fairness import MAIN_FLAG, ORDER, add_intersections, load_predictions
from src.model import MAIN_RATE
from src.split import SEED

GROUP_COL = "race_pooled"
FLAGS_MIT = {"baseline (top 20%)": MAIN_FLAG,
             "ThresholdOptimizer": "flag_to",
             "capacity-fixed 20%": "flag_cap20"}
MIT_PRED_FILE = data.DATA_DIR / "test_predictions_threshold.csv"


class _SavedScore(BaseEstimator, ClassifierMixin):
    """Pass-through 'model': its prediction is the saved score in column 0.

    Lets Fairlearn's ThresholdOptimizer (prefit=True) work on the saved step 2
    scores without refitting the logistic regression.
    """

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, 0]


def fit_threshold_optimizer(val: pd.DataFrame, group_col: str = GROUP_COL) -> ThresholdOptimizer:
    """Version 1: Fairlearn ThresholdOptimizer fitted on validation scores."""
    to = ThresholdOptimizer(estimator=_SavedScore().fit(val[["score"]]),
                            constraints="true_positive_rate_parity",
                            objective="balanced_accuracy_score",
                            prefit=True, predict_method="predict")
    to.fit(val[["score"]], val["y"], sensitive_features=val[group_col])
    return to


def threshold_optimizer_table(to: ThresholdOptimizer) -> pd.DataFrame:
    """Fairlearn's per-group rule: with probability p0 use threshold t0, else t1."""
    rows = {}
    for g, d in to.interpolated_thresholder_.interpolation_dict.items():
        rows[g] = {"p0": d["p0"], "t0": d["operation0"].threshold,
                   "p1": d["p1"], "t1": d["operation1"].threshold}
    t = pd.DataFrame(rows).T
    return t.reindex([g for g in ORDER[GROUP_COL] if g in t.index])


def _thresholds_for_recall(scores, y, groups, r):
    """Per-group cut-off so that a share r of the group's positives is flagged."""
    return {g: float(np.quantile(scores[(groups == g) & (y == 1)], 1 - r))
            for g in np.unique(groups)}


def _apply(scores, groups, thr):
    return (scores >= pd.Series(groups).map(thr).to_numpy()).astype(int)


def fit_capacity_fixed(val: pd.DataFrame, rate: float = MAIN_RATE,
                       group_col: str = GROUP_COL, tol: float = 1e-6) -> tuple[dict, float]:
    """Version 2: equal recall r in every group on validation, total flag rate = rate.

    The flag rate grows with r, so r is found by bisection.
    Returns (thresholds per group, r).
    """
    s, y, g = val["score"].to_numpy(), val["y"].to_numpy(), val[group_col].to_numpy()
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        r = (lo + hi) / 2
        if _apply(s, g, _thresholds_for_recall(s, y, g, r)).mean() < rate:
            lo = r
        else:
            hi = r
    r = (lo + hi) / 2
    return _thresholds_for_recall(s, y, g, r), r


def run(seed: int = SEED) -> dict:
    """Fit both versions on validation, apply them once to test, save the flags."""
    val = add_intersections(load_predictions("val"))
    test = add_intersections(load_predictions("test"))

    to = fit_threshold_optimizer(val)
    val["flag_to"] = to.predict(val[["score"]], sensitive_features=val[GROUP_COL], random_state=seed)
    test["flag_to"] = to.predict(test[["score"]], sensitive_features=test[GROUP_COL], random_state=seed)

    thr, r = fit_capacity_fixed(val)
    val["flag_cap20"] = _apply(val["score"].to_numpy(), val[GROUP_COL].to_numpy(), thr)
    test["flag_cap20"] = _apply(test["score"].to_numpy(), test[GROUP_COL].to_numpy(), thr)

    cols = ["encounter_id", "patient_nbr", "race", "gender", "age_band", "y", "score",
            MAIN_FLAG, "flag_to", "flag_cap20"]
    test[cols].to_csv(MIT_PRED_FILE, index=False)
    return {"threshold_optimizer": threshold_optimizer_table(to),
            "capacity_thresholds": pd.Series(thr).reindex(ORDER[GROUP_COL]),
            "capacity_recall_target": r,
            "val_flag_rate": {k: val[c].mean() for k, c in FLAGS_MIT.items()},
            "val_recall_by_group": pd.DataFrame(
                {k: val[val.y == 1].groupby(GROUP_COL)[c].mean() for k, c in FLAGS_MIT.items()}
            ).reindex(ORDER[GROUP_COL])}


def load_mitigated() -> pd.DataFrame:
    """Test predictions with the baseline and both mitigated flags."""
    if not MIT_PRED_FILE.exists():
        raise FileNotFoundError(f"{MIT_PRED_FILE} is missing: run `python -m src.mitigation` first.")
    return add_intersections(pd.read_csv(MIT_PRED_FILE))


def overall_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Overall decision metrics on test for each version (capacity = n flagged)."""
    rows = {}
    for name, c in FLAGS_MIT.items():
        f, y = pred[c], pred["y"]
        tp = int(((f == 1) & (y == 1)).sum())
        rows[name] = {"n_flagged": int(f.sum()), "flag_rate": f.mean(),
                      "recall": tp / y.sum(), "precision": tp / f.sum(),
                      "fpr": ((f == 1) & (y == 0)).sum() / (y == 0).sum(),
                      "readmitted_found": tp}
    return pd.DataFrame(rows).T


def recall_by_version(pred: pd.DataFrame, attr: str = GROUP_COL, **kw) -> pd.DataFrame:
    """Group recall with 95% intervals (patient bootstrap) for each version."""
    out = {}
    for name, c in FLAGS_MIT.items():
        gt, _ = bootstrap_ci(pred, attr, c, **kw)
        out[name] = gt
    return pd.concat(out, names=["version"])


def gap_by_version(pred: pd.DataFrame, **kw) -> pd.DataFrame:
    """Main recall / FPR gaps with 95% intervals for each version.

    Same comparisons as steps 3-4: race (incl. the pooled group), gender,
    the two large age bands, and the race gap among women / men.
    """
    rows = []
    for name, c in FLAGS_MIT.items():
        parts = [bootstrap_ci(pred, a, c, **kw)[1].drop(index="all groups")
                 for a in ("race_pooled", "gender", "age_band")]
        parts.append(intersection_ci(pred, "race_gender", c, **kw)[1].drop(index="all groups"))
        g = pd.concat(parts)
        g = g[g.index != "max - min"]
        g = g[~g.index.duplicated()]
        g["version"] = name
        rows.append(g)
    return pd.concat(rows).reset_index().set_index(["comparison", "version"])


def plot_mitigation(pred: pd.DataFrame, rec: pd.DataFrame = None, axes=None):
    """Left: recall per race group (4 groups) for each version, with 95% CIs.
    Right: overall recall vs number of flagged patients (the capacity cost)."""
    if rec is None:
        rec = recall_by_version(pred)
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    groups = ORDER[GROUP_COL]
    width = 0.27
    colors = ["tab:blue", "tab:green", "tab:orange"]
    for i, (name, col) in enumerate(zip(FLAGS_MIT, colors)):
        t = rec.loc[name].reindex(groups)
        x = np.arange(len(groups)) + (i - 1) * width
        err = np.vstack([t["recall"] - t["recall_lo"], t["recall_hi"] - t["recall"]])
        ax.bar(x, t["recall"], width, color=col, edgecolor="black", label=name)
        ax.errorbar(x, t["recall"], yerr=err, fmt="none", ecolor="black", capsize=2, lw=1)
    n_pos = rec.loc[next(iter(FLAGS_MIT)), "n_pos"]
    labels = [f"{g.replace(' (', chr(10) + '(')}\nn_pos={n_pos[g]}" for g in groups]
    ax.set_xticks(np.arange(len(groups)), labels, fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("recall on test (95% CI)")
    ax.set_title("Recall by race group"); ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    ov = overall_table(pred)
    # baseline and capacity-fixed sit almost on the same point: label one above, one below
    offsets = [(8, 8), (-100, -16), (8, -16)]
    for (name, r), col, off in zip(ov.iterrows(), colors, offsets):
        ax.scatter(r["n_flagged"], r["recall"], s=80, color=col, edgecolor="black", zorder=3)
        ax.annotate(name, (r["n_flagged"], r["recall"]), textcoords="offset points",
                    xytext=off, fontsize=8)
    ax.axvline(ov.iloc[0]["n_flagged"], ls="--", c="grey", lw=1, label="capacity (top 20%)")
    ax.set_xlabel("patients flagged on test"); ax.set_ylabel("overall recall")
    ax.set_xlim(0, 9000); ax.set_ylim(0, 0.8)
    ax.set_title("Cost: number of follow-ups"); ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    return axes


if __name__ == "__main__":
    # python -m src.mitigation  -> fits both versions, saves test flags, prints a summary.
    pd.set_option("display.width", 160)
    out = run()
    print("ThresholdOptimizer rule per group:\n", out["threshold_optimizer"].round(4))
    print("\nCapacity-fixed thresholds:\n", out["capacity_thresholds"].round(4),
          f"\ncommon recall target on val: {out['capacity_recall_target']:.3f}")
    print("\nValidation flag rate:", {k: round(v, 3) for k, v in out["val_flag_rate"].items()})
    print("\nValidation recall by group:\n", out["val_recall_by_group"].round(3))
    pred = load_mitigated()
    print("\nTest, overall:\n", overall_table(pred).round(3).to_string())
    g = gap_by_version(pred)
    print("\nTest, gaps (95% CI):\n",
          pd.concat([ci_text(g, "recall_gap"), ci_text(g, "fpr_gap")], axis=1).to_string())
