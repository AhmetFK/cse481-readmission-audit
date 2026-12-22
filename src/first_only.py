"""Step 4c: keep only each patient's first encounter (Strack et al., 2014) and compare.

Proposal section 2: "we will compare this with keeping only each patient's
first encounter". The main model and its saved predictions are NOT changed;
this variant writes its own file.

Decisions (see history.md, step 4c):
* same patients in every split: the patient split of the main analysis is
  kept and only the first encounter of each patient is kept inside it, so the
  first-only test set is a subset of the main test set (same people);
* "first" = lowest encounter_id among the encounters left after the
  death/hospice and gender filters (data.clean, first_only=True);
* same pipeline, same top-X% thresholds chosen on (first-only) validation.

Three settings are compared on test:
  A. main model, all test encounters            (step 2/3 results)
  B. main model, first-encounter test rows only (same people as C)
  C. first-only model, first-encounter test rows
A vs B shows the effect of WHO is evaluated; B vs C the effect of the TRAINING data.
"""
import numpy as np
import pandas as pd

from src import data
from src.bootstrap import bootstrap_ci, intersection_ci
from src.fairness import FLAGS, MAIN_FLAG, add_intersections, load_predictions
from src.model import (FLAG_RATES, build_pipeline, prediction_frame, score_metrics,
                       threshold_metrics, top_k_threshold)
from src.split import SEED, patient_split

FIRST_PRED_FILE = data.DATA_DIR / "test_predictions_first_only.csv"
SETTINGS = {"A": "main model, all encounters",
            "B": "main model, first encounters",
            "C": "first-only model, first encounters"}


def run(seed: int = SEED) -> dict:
    """Train the first-only variant on the main patient split and score its test rows once."""
    raw = data.load_raw()
    full = data.clean(raw)
    first = data.clean(raw, first_only=True)
    # Main split, then keep only first encounters inside each split (same patients).
    idx_full = patient_split(full, data.make_target(full), seed)
    idx = {k: v[v.isin(first.index)] for k, v in idx_full.items()}

    y, groups, X = data.make_target(first), data.make_groups(first), data.make_features(first)
    model = build_pipeline(X.loc[idx["train"]])
    model.fit(X.loc[idx["train"]], y.loc[idx["train"]])

    p = {k: model.predict_proba(X.loc[v])[:, 1] for k, v in idx.items()}
    yy = {k: y.loc[v].to_numpy() for k, v in idx.items()}
    thresholds = {r: top_k_threshold(p["val"], r) for r in FLAG_RATES}

    pred = prediction_frame(first, groups, idx["test"], yy["test"], p["test"], thresholds)
    pred.to_csv(FIRST_PRED_FILE, index=False)

    sizes = pd.DataFrame([{"data": name, "split": k, "rows": len(v),
                           "patients": d.loc[v, "patient_nbr"].nunique(),
                           "positives": int(t.loc[v].sum()), "pos_rate": t.loc[v].mean()}
                          for name, d, t, ix in [("all encounters", full, data.make_target(full), idx_full),
                                                 ("first encounters", first, y, idx)]
                          for k, v in ix.items()]).set_index(["data", "split"])
    scores = pd.DataFrame({k: score_metrics(yy[k], p[k]) for k in ["train", "val", "test"]}).T
    return {"model": model, "idx": idx, "thresholds": thresholds, "predictions": pred,
            "sizes": sizes, "scores": scores, "n_features": X.shape[1]}


def load_settings() -> dict:
    """Test predictions of the three settings A, B, C (run `python -m src.first_only` first)."""
    main = load_predictions()
    first = pd.read_csv(FIRST_PRED_FILE)
    b = main[main["encounter_id"].isin(first["encounter_id"])]
    assert len(b) == len(first), "first-only test rows must be a subset of the main test set"
    return {"A": main, "B": b, "C": first}


def metric_table(settings: dict, flag: str = MAIN_FLAG) -> pd.DataFrame:
    """Threshold-free metrics and decision metrics at the given flag, one row per setting."""
    rows = []
    for key, d in settings.items():
        y, s, f = d["y"].to_numpy(), d["score"].to_numpy(), d[flag].to_numpy()
        m = score_metrics(y, s)
        rows.append({"setting": f"{key}. {SETTINGS[key]}", **m,
                     "selection_rate": f.mean(), "recall": f[y == 1].mean(),
                     "precision": y[f == 1].mean()})
    return pd.DataFrame(rows).set_index("setting")


def gap_comparison(settings: dict, flag: str = MAIN_FLAG, **kw) -> pd.DataFrame:
    """Main fairness gaps (with 95% CI) for every setting: race, gender, age, race x gender."""
    rows = []
    for key, d in settings.items():
        d = add_intersections(d)
        parts = [bootstrap_ci(d, a, flag, **kw)[1] for a in ["race", "gender", "age_band"]]
        parts.append(intersection_ci(d, "race_gender", flag, **kw)[1])
        g = pd.concat(parts).drop(index=["all groups", "max - min"], errors="ignore")
        g = g.loc[[i for i in g.index if i != "Male: AfricanAmerican - Caucasian"]]
        g.insert(0, "setting", key)
        rows.append(g)
    return pd.concat(rows).reset_index()


if __name__ == "__main__":
    # python -m src.first_only  -> trains the variant, then prints the A/B/C comparison.
    pd.set_option("display.width", 200)
    out = run()
    print("\nSplit sizes:\n", out["sizes"].round(4))
    print("\nFirst-only model, threshold-free metrics:\n", out["scores"].round(4))
    st = load_settings()
    for name, flag in FLAGS.items():
        print(f"\n=== metrics, {name} ===\n", metric_table(st, flag).round(4).to_string())
    from src.bootstrap import ci_text
    for name, flag in FLAGS.items():
        g = gap_comparison(st, flag).set_index(["comparison", "setting"]).sort_index(level=0, sort_remaining=False)
        print(f"\n=== recall gap, {name} ===\n",
              pd.concat([ci_text(g, "recall_gap"), ci_text(g, "fpr_gap")], axis=1).to_string())
