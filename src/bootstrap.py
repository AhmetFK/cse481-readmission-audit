"""Step 4: bootstrap 95% confidence intervals (4a) and the intersectional view (4b).

Decisions (see history.md, steps 4a and 4b):
* resampling unit is the PATIENT, not the encounter: one patient can have
  several encounters and they are not independent, so a drawn patient brings
  all of their test encounters with them (cluster bootstrap);
* 1,000 resamples, seed 42, percentile intervals (2.5% and 97.5%);
* nothing is refitted and the test set is not re-scored: only the saved test
  predictions (score, flags) are resampled;
* intersections (race x gender, race x age band): the main race comparison
  (AfricanAmerican - Caucasian) is repeated inside every gender / age band,
  and the difference between two of these gaps is the intersectional effect.

Implementation: drawing patients with replacement is the same as giving every
patient a weight = how many times they were drawn. Each metric is then a
weighted sum over encounters, so no table is copied 1,000 times.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.fairness import (ATTRS, FLAGS, INTERSECTIONS, MAIN_FLAG, MAIN_PAIRS, ORDER, POOLED_LABEL, SEP,
                          SMALL_CELL, add_intersections, load_predictions)
from src.split import SEED

N_BOOT = 1000
METRICS = ["base_rate", "selection_rate", "recall", "fpr", "precision", "mean_score", "calib_gap", "brier"]
GAP_KEYS = ["recall", "fpr", "selection_rate", "brier"]
# Extra pair for age: max - min is always >= 0, so its interval can never contain 0.
# The two large bands give a signed comparison that can.
EXTRA_PAIRS = {"age_band": ("60+", "30-60"),
               # pooled small race groups vs the reference group
               "race_pooled": (POOLED_LABEL, "Caucasian")}


def _group_metrics(y, flag, score, codes, n_groups, w):
    """Weighted per-group metrics. Returns {metric: array of shape (n_groups,)}."""
    def s(x):
        return np.bincount(codes, weights=w * x, minlength=n_groups)

    n, pos, sel = s(np.ones_like(y)), s(y), s(flag)
    tp, fp = s(y * flag), s((1 - y) * flag)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"n": n, "n_pos": pos,
                "base_rate": pos / n, "selection_rate": sel / n,
                "recall": tp / pos, "fpr": fp / (n - pos), "precision": tp / sel,
                "mean_score": s(score) / n,
                # > 0: the model over-estimates the group's risk on average
                "calib_gap": (s(score) - pos) / n,
                "brier": s((score - y) ** 2) / n}


def default_pairs(attr: str) -> list:
    """Comparisons of step 3 for one attribute: (label, first group, second group).

    (label, None, None) means max - min over the groups.
    """
    if attr in MAIN_PAIRS:
        a, b = MAIN_PAIRS[attr]
        out = [(f"{a} - {b}", a, b)]
    else:
        out = [("max - min", None, None)]
    if attr in EXTRA_PAIRS:
        a, b = EXTRA_PAIRS[attr]
        out.append((f"{a} - {b}", a, b))
    return out


def intersection_pairs(name: str) -> tuple[list, list]:
    """Pairs and contrasts for an intersection, e.g. race_gender.

    Pairs: the main race gap inside each level of the second attribute,
    e.g. 'Female: AfricanAmerican - Caucasian'.
    Contrast: the race gap in one level minus the race gap in the other,
    e.g. 'race gap, Female - Male' (> 0: the race gap is larger among women,
    i.e. less negative). The levels are the main pair of the second attribute
    (Female - Male) or its extra pair (60+ - 30-60).
    """
    first, second = INTERSECTIONS[name]
    r1, r2 = MAIN_PAIRS[first]
    label = {lvl: f"{lvl}: {r1} - {r2}" for lvl in ORDER[second]}
    pairs = [(label[lvl], f"{r1}{SEP}{lvl}", f"{r2}{SEP}{lvl}") for lvl in ORDER[second]]
    l1, l2 = MAIN_PAIRS.get(second) or EXTRA_PAIRS[second]
    contrasts = [(f"race gap, {l1} - {l2}", label[l1], label[l2])]
    return pairs, contrasts


def _gaps(m, groups, pairs, contrasts):
    """Gap statistics from one set of group metrics (same definitions as fairness.gap_table)."""
    idx = {g: i for i, g in enumerate(groups)}
    rows = {}
    for label, a, b in pairs:
        if a is None:
            d = {k: np.nanmax(m[k]) - np.nanmin(m[k]) for k in GAP_KEYS}
        else:
            d = {k: m[k][idx[a]] - m[k][idx[b]] for k in GAP_KEYS}
        rows[label] = {"recall_gap": d["recall"], "fpr_gap": d["fpr"],
                       "equalized_odds": max(abs(d["recall"]), abs(d["fpr"])),
                       "selection_gap": d["selection_rate"], "brier_gap": d["brier"]}
    for label, p, q in contrasts:
        rows[label] = {k: rows[p][k] - rows[q][k]
                       for k in ("recall_gap", "fpr_gap", "selection_gap", "brier_gap")}
    rows["all groups"] = {"recall_gap": np.nanmax(m["recall"]) - np.nanmin(m["recall"])}
    return rows


def bootstrap_ci(pred: pd.DataFrame, attr: str, flag: str = MAIN_FLAG, n_boot: int = N_BOOT,
                 seed: int = SEED, pairs: list = None, contrasts: list = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group metrics and gaps with patient-level bootstrap 95% intervals.

    Works for any group column of pred (also a combined one such as race_gender;
    then pass pairs/contrasts from intersection_pairs). Returns (groups, gaps):
    one row per group / comparison, columns <metric>, <metric>_lo, <metric>_hi.
    A comparison is marked small_cell if any group in it has < SMALL_CELL positives.
    """
    if pairs is None:
        pairs = default_pairs(attr)
    contrasts = contrasts or []
    present = set(pred[attr])
    groups = [g for g in ORDER.get(attr, []) if g in present] or sorted(present)
    codes = pd.Categorical(pred[attr], categories=groups).codes
    y = pred["y"].to_numpy(float)
    f = pred[flag].to_numpy(float)
    sc = pred["score"].to_numpy(float)
    pat = pd.factorize(pred["patient_nbr"])[0]
    n_pat = pat.max() + 1
    k = len(groups)

    def stats(w):
        m = _group_metrics(y, f, sc, codes, k, w)
        return m, _gaps(m, groups, pairs, contrasts)

    point_m, point_g = stats(np.ones(len(pred)))

    rng = np.random.default_rng(seed)
    boot_m = {key: np.empty((n_boot, k)) for key in METRICS}
    boot_g = {lab: {key: np.empty(n_boot) for key in d} for lab, d in point_g.items()}
    for b in range(n_boot):
        drawn = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)  # times each patient drawn
        m, g = stats(drawn[pat].astype(float))
        for key in METRICS:
            boot_m[key][b] = m[key]
        for lab, d in g.items():
            for key, v in d.items():
                boot_g[lab][key][b] = v

    def lo_hi(a):
        # A metric can be undefined in a resample (e.g. recall of a cell with no
        # positives drawn); those resamples are skipped. Cells with no positives
        # at all get NaN.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanpercentile(a, 2.5, axis=0), np.nanpercentile(a, 97.5, axis=0)

    gt = pd.DataFrame({"n": point_m["n"].astype(int), "n_pos": point_m["n_pos"].astype(int)}, index=groups)
    for key in METRICS:
        lo, hi = lo_hi(boot_m[key])
        gt[key], gt[f"{key}_lo"], gt[f"{key}_hi"] = point_m[key], lo, hi
    gt["small_cell"] = gt["n_pos"] < SMALL_CELL
    gt.index.name = attr

    # Which groups each comparison rests on (for the small-cell mark).
    members = {lab: ([a, b] if a else groups) for lab, a, b in pairs}
    for lab, p, q in contrasts:
        members[lab] = members[p] + members[q]
    rows = []
    for lab, d in point_g.items():
        r = {"comparison": lab}
        for key, v in d.items():
            lo, hi = lo_hi(boot_g[lab][key])
            r[key], r[f"{key}_lo"], r[f"{key}_hi"] = v, lo, hi
        r["small_cell"] = bool(gt.loc[members.get(lab, groups), "small_cell"].any())
        rows.append(r)
    return gt, pd.DataFrame(rows).set_index("comparison")


def intersection_ci(pred: pd.DataFrame, name: str, flag: str = MAIN_FLAG, **kw):
    """bootstrap_ci for an intersection (race_gender or race_age)."""
    if name not in pred:
        pred = add_intersections(pred)
    pairs, contrasts = intersection_pairs(name)
    return bootstrap_ci(pred, name, flag, pairs=pairs, contrasts=contrasts, **kw)


def ci_text(t: pd.DataFrame, key: str, digits: int = 3) -> pd.Series:
    """'0.371 [0.32, 0.42]' strings for printing."""
    f = f"{{:.{digits}f}} [{{:.{digits}f}}, {{:.{digits}f}}]"
    return pd.Series([f.format(v, lo, hi) for v, lo, hi in
                      zip(t[key], t[f"{key}_lo"], t[f"{key}_hi"])], index=t.index, name=key)


def plot_recall_ci(gt: pd.DataFrame, ax=None, overall: float = None, title: str = None):
    """Recall per group with 95% intervals; small cells are faded and hatched."""
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 0.55 * len(gt)), 4))
    x = np.arange(len(gt))
    err = np.vstack([gt["recall"] - gt["recall_lo"], gt["recall_hi"] - gt["recall"]])
    bars = ax.bar(x, gt["recall"], color="tab:blue", edgecolor="black", alpha=0.9)
    ax.errorbar(x, gt["recall"], yerr=err, fmt="none", ecolor="black", capsize=3, lw=1)
    for bar, (name, r) in zip(bars, gt.iterrows()):
        if r.small_cell:
            bar.set_alpha(0.35); bar.set_hatch("//")
        if name == POOLED_LABEL:  # extra view, not a separate group
            bar.set_facecolor("tab:orange")
        ax.text(bar.get_x() + bar.get_width() / 2, 0.01, f"{r.n_pos}",
                ha="center", va="bottom", fontsize=7, color="white" if not r.small_cell else "black")
    if overall is not None:
        ax.axhline(overall, ls="--", c="grey", lw=1, label=f"overall = {overall:.3f}")
        ax.legend(loc="upper right", fontsize=8)
    labels = [g.replace(" (", "\n(") if g == POOLED_LABEL else g for g in gt.index]
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylim(0, 0.8); ax.set_ylabel("recall on test (95% CI)")
    if title:
        ax.set_title(title)
    return ax


if __name__ == "__main__":
    # python -m src.bootstrap  -> 95% intervals for every attribute and flag rate,
    # then the intersectional view at the main setting.
    pd.set_option("display.width", 200)
    pred = add_intersections(load_predictions())
    for name, flag in FLAGS.items():
        for attr in ATTRS:
            gt, gaps = bootstrap_ci(pred, attr, flag)
            print(f"\n=== {attr}, {name} ===")
            show = pd.concat([gt[["n", "n_pos"]]] + [ci_text(gt, k) for k in ["recall", "fpr", "precision", "calib_gap"]]
                             + [gt["small_cell"]], axis=1)
            print(show.to_string())
            print(pd.concat([ci_text(gaps.dropna(subset=["fpr_gap"]), k)
                             for k in ["recall_gap", "fpr_gap", "selection_gap"]], axis=1).to_string())
            print("all groups recall gap:", ci_text(gaps.loc[["all groups"]], "recall_gap").iloc[0])
    for flag_name, flag in FLAGS.items():
        gt, gaps = bootstrap_ci(pred, "race_pooled", flag)
        print(f"\n=== race_pooled, {flag_name} ===")
        print(pd.concat([gt[["n", "n_pos"]], ci_text(gt, "recall"), ci_text(gt, "fpr"),
                         ci_text(gt, "calib_gap"), gt["small_cell"]], axis=1).to_string())
        g = gaps.drop(index="all groups")
        print(pd.concat([ci_text(g, "recall_gap"), ci_text(g, "fpr_gap")], axis=1).to_string())
    for name in INTERSECTIONS:
        for flag_name, flag in FLAGS.items():
            gt, gaps = intersection_ci(pred, name, flag)
            print(f"\n=== {name}, {flag_name} ===")
            if flag == MAIN_FLAG:
                print(pd.concat([gt[["n", "n_pos"]], ci_text(gt, "recall"), ci_text(gt, "fpr"),
                                 ci_text(gt, "calib_gap"), gt["small_cell"]], axis=1).to_string())
            g = gaps.drop(index="all groups")
            print(pd.concat([ci_text(g, "recall_gap"), ci_text(g, "fpr_gap"), g["small_cell"]], axis=1).to_string())
