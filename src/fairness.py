"""Step 3: first fairness results on the saved test predictions.

Reads data/test_predictions.csv written by step 2, so the model is not
refitted and the test set is not scored again. The same functions will be
reused for the before/after comparison of the mitigations (weeks 4-5).

Decisions (see history.md, step 3):
* main metric: recall gap (equal opportunity); second: within-group calibration;
  equalized odds and demographic parity are reported, not targeted;
* main comparisons: AfricanAmerican - Caucasian, Female - Male, max - min over
  age bands; Fairlearn's all-groups difference is reported next to them;
* a group with fewer than SMALL_CELL positives is marked, not merged.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (MetricFrame, count, demographic_parity_difference,
                               equalized_odds_difference, false_positive_rate,
                               selection_rate, true_positive_rate)
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_score

from src.model import PRED_FILE, VAL_PRED_FILE

ATTRS = ["race", "gender", "age_band"]
FLAGS = {"top 10%": "flag_10", "top 20%": "flag_20", "top 30%": "flag_30"}
MAIN_FLAG = "flag_20"
SMALL_CELL = 50  # fewer positives than this -> results marked as unreliable
MAIN_PAIRS = {"race": ("AfricanAmerican", "Caucasian"), "gender": ("Female", "Male")}
ORDER = {"race": ["AfricanAmerican", "Caucasian", "Asian", "Hispanic", "Other", "Unknown"],
         "gender": ["Female", "Male"],
         "age_band": ["<30", "30-60", "60+"]}

# Intersectional view (proposal section 5): race x gender and race x age band.
SEP = " × "
INTERSECTIONS = {"race_gender": ("race", "gender"), "race_age": ("race", "age_band")}
for _name, (_a, _b) in INTERSECTIONS.items():
    ORDER[_name] = [f"{x}{SEP}{y}" for x in ORDER[_a] for y in ORDER[_b]]

# Extra view (history.md, step 3 item 2): the three small race groups pooled.
# The separate groups stay in every table; Unknown is missing data, not a race,
# so it is not pooled with them.
POOLED_LABEL = "Pooled (Asian+Hispanic+Other)"
POOLED_RACE = {"Asian": POOLED_LABEL, "Hispanic": POOLED_LABEL, "Other": POOLED_LABEL}
ORDER["race_pooled"] = ["AfricanAmerican", "Caucasian", POOLED_LABEL, "Unknown"]
MAIN_PAIRS["race_pooled"] = MAIN_PAIRS["race"]


def add_intersections(pred: pd.DataFrame) -> pd.DataFrame:
    """Copy of pred with the combined group columns: one per intersection
    (e.g. 'AfricanAmerican × Female') and race_pooled (small race groups pooled)."""
    out = pred.copy()
    for name, (a, b) in INTERSECTIONS.items():
        out[name] = out[a].astype(str) + SEP + out[b].astype(str)
    out["race_pooled"] = out["race"].replace(POOLED_RACE)
    return out


def load_predictions(split: str = "test") -> pd.DataFrame:
    """Saved step 2 predictions: "test" for the audit, "val" for fitting mitigations."""
    path = {"test": PRED_FILE, "val": VAL_PRED_FILE}[split]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m src.model` first.")
    return pd.read_csv(path)


def group_table(pred: pd.DataFrame, attr: str, flag: str = MAIN_FLAG) -> pd.DataFrame:
    """One row per group: size, decision metrics and calibration."""
    # Decision metrics use the 0/1 flag (Fairlearn MetricFrame).
    mf = MetricFrame(
        metrics={"n": count,
                 "n_pos": lambda y, p: int(np.sum(y)),
                 "base_rate": lambda y, p: np.mean(y),
                 "selection_rate": selection_rate,
                 "recall": true_positive_rate,
                 "fpr": false_positive_rate,
                 "precision": lambda y, p: precision_score(y, p, zero_division=0)},
        y_true=pred["y"], y_pred=pred[flag], sensitive_features=pred[attr])
    t = mf.by_group
    # Calibration uses the score itself, not the flag.
    g = pred.groupby(attr)
    t["mean_score"] = g["score"].mean()          # compare with base_rate
    t["brier"] = g.apply(lambda d: np.mean((d["score"] - d["y"]) ** 2))
    t["small_cell"] = t["n_pos"] < SMALL_CELL
    t = t.reindex([x for x in ORDER.get(attr, sorted(t.index)) if x in t.index])
    return t.astype({"n": int, "n_pos": int})


def gap_table(pred: pd.DataFrame, flag: str = MAIN_FLAG) -> pd.DataFrame:
    """Fairness gaps per attribute: main comparison + Fairlearn all-groups difference."""
    rows = []
    for attr in ATTRS:
        t = group_table(pred, attr, flag)
        num = t.drop(columns="small_cell")
        if attr in MAIN_PAIRS:
            a, b = MAIN_PAIRS[attr]
            d, comp = num.loc[a] - num.loc[b], f"{a} - {b}"
        else:
            d, comp = num.max() - num.min(), "max - min"
        rows.append({
            "attribute": attr, "comparison": comp,
            "recall_gap (equal opp.)": d["recall"],
            "fpr_gap": d["fpr"],
            "equalized_odds": max(abs(d["recall"]), abs(d["fpr"])),
            "selection_gap (dem. parity)": d["selection_rate"],
            "brier_gap": d["brier"],
            # Fairlearn: largest difference between ANY two groups (small cells included)
            "all_groups_recall_gap": t["recall"].max() - t["recall"].min(),
            "all_groups_equalized_odds": equalized_odds_difference(
                pred["y"], pred[flag], sensitive_features=pred[attr]),
            "all_groups_dem_parity": demographic_parity_difference(
                pred["y"], pred[flag], sensitive_features=pred[attr]),
        })
    return pd.DataFrame(rows).set_index("attribute")


def recall_by_threshold(pred: pd.DataFrame, attr: str) -> pd.DataFrame:
    """Recall of every group at each flag rate (sensitivity check)."""
    return pd.DataFrame({name: group_table(pred, attr, col)["recall"]
                         for name, col in FLAGS.items()})


def plot_recall(pred: pd.DataFrame, flag: str = MAIN_FLAG, ax=None):
    """Recall per group; small cells are hatched and n_pos is written on each bar."""
    if ax is None:
        _, ax = plt.subplots(1, len(ATTRS), figsize=(13, 4),
                             gridspec_kw={"width_ratios": [6, 2, 3]}, sharey=True)
    overall = pred.loc[pred.y == 1, flag].mean()
    for a, attr in zip(ax, ATTRS):
        t = group_table(pred, attr, flag)
        bars = a.bar(t.index, t["recall"], color="tab:blue",
                     alpha=0.9, edgecolor="black")
        for bar, (_, r) in zip(bars, t.iterrows()):
            if r.small_cell:
                bar.set_alpha(0.35); bar.set_hatch("//")
            a.text(bar.get_x() + bar.get_width() / 2, r.recall + 0.01,
                   f"n_pos={r.n_pos}", ha="center", fontsize=8)
        a.axhline(overall, ls="--", c="grey", lw=1, label=f"overall = {overall:.3f}")
        a.set_title(attr); a.tick_params(axis="x", rotation=30)
    ax[0].set_ylabel("recall (TPR) on test"); ax[0].legend(loc="upper right")
    ax[0].set_ylim(0, 0.7)
    return ax


def plot_reliability(pred: pd.DataFrame, ax=None):
    """Reliability curve per group (quantile bins; 5 bins for small cells, dashed)."""
    if ax is None:
        _, ax = plt.subplots(1, len(ATTRS), figsize=(13, 4), sharey=True)
    for a, attr in zip(ax, ATTRS):
        for grp in ORDER[attr]:
            d = pred[pred[attr] == grp]
            small = d["y"].sum() < SMALL_CELL
            frac, mean_p = calibration_curve(d["y"], d["score"],
                                             n_bins=5 if small else 10, strategy="quantile")
            a.plot(mean_p, frac, marker="o", ms=3, ls="--" if small else "-",
                   lw=1 if small else 1.8, label=grp + (" (small)" if small else ""))
        lim = 0.4
        a.plot([0, lim], [0, lim], c="grey", lw=1, ls=":")
        a.set_xlim(0, lim); a.set_ylim(0, lim)
        a.set_xticks(np.arange(0, lim + 0.01, 0.1))
        a.set_title(attr); a.set_xlabel("mean predicted risk (bin)")
        a.legend(fontsize=7)
    ax[0].set_ylabel("observed readmission rate <30 days")
    return ax


if __name__ == "__main__":
    # python -m src.fairness  -> prints the step 3 tables (main setting: top 20%).
    pd.set_option("display.width", 160)
    pred = load_predictions()
    for attr in ATTRS:
        print(f"\n== {attr} ==\n", group_table(pred, attr).round(3))
    print("\n== gaps (top 20%) ==\n", gap_table(pred).round(3).T)
