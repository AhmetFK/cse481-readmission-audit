"""Step 6a: SHAP explanations (B1) and faithfulness checks (B2).

Decisions (see history.md, "faithfulness yöntemi K5" and step 6a):
* the step 2 model is refitted exactly (same split, seed, pipeline) because the
  explanations need the model itself; its test scores must equal the saved
  ones (checked). Nothing is written over the saved predictions;
* SHAP values are in LOG-ODDS (the scale where the model is additive), with the
  training split as background. The one-hot columns of a feature are summed to
  one value, so a feature's SHAP value does not depend on which category would
  be the reference;
* deletion test (main faithfulness test): the k features SHAP ranks highest for
  a patient are set to a neutral RAW value (train median / most frequent
  category), the pipeline scores the changed row, and the change is compared
  with deleting other features. Replacing by the train MEAN of the encoded
  columns would be circular: for a linear model the change is then exactly the
  SHAP value (see additivity check);
* permutation importance (method agreement): ROC-AUC drop on test;
* explanations never change the model or the threshold, so using the test split
  here does not leak into any choice.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from src import data
from src.bootstrap import N_BOOT
from src.fairness import MAIN_FLAG, add_intersections, load_predictions
from src.model import build_pipeline, column_types
from src.split import SEED, patient_split

KS = (1, 3, 5, 10)
N_RANDOM = 10   # random deletions per patient and k
N_REPEATS = 10  # shuffles per feature (permutation importance)
N_JOBS = max(1, (os.cpu_count() or 2) // 2)  # half of the cores; does not change the results
STRATEGIES = {"shap": "SHAP top-k (this patient)",
              "global": "global top-k (same for all)",
              "random_active": "random k, non-neutral features",
              "random": "random k, any feature"}


def fit_main_model() -> dict:
    """Refit step 2 without touching its files; check against the saved test scores."""
    df = data.clean(data.load_raw())
    y, X = data.make_target(df), data.make_features(df)
    idx = patient_split(df, y, SEED)
    X_train, X_test = X.loc[idx["train"]], X.loc[idx["test"]]
    model = build_pipeline(X_train).fit(X_train, y.loc[idx["train"]])

    pred = add_intersections(load_predictions("test"))
    assert (pred["encounter_id"].to_numpy() == df.loc[idx["test"], "encounter_id"].to_numpy()).all()
    diff = np.abs(model.predict_proba(X_test)[:, 1] - pred["score"].to_numpy()).max()
    assert diff < 1e-6, f"refitted model differs from the saved scores by {diff}"
    return {"model": model, "X_train": X_train, "X_test": X_test.reset_index(drop=True),
            "pred": pred, "max_score_diff": diff,
            # all rows, used by the membership-inference test (src/privacy.py)
            "df": df, "X": X, "y": y, "idx": idx, "groups": data.make_groups(df)}


def _encode(model, X: pd.DataFrame) -> np.ndarray:
    Z = model.named_steps["pre"].transform(X)
    return Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)


def column_owner(model) -> list:
    """Raw feature behind every encoded column, in column order."""
    pre = model.named_steps["pre"]
    num, cat = (cols for _, _, cols in pre.transformers_[:2])
    enc = pre.named_transformers_["cat"]
    # all infrequent categories of a feature share one column
    sizes = [len(c) - (0 if inf is None else len(inf) - 1)
             for c, inf in zip(enc.categories_, enc.infrequent_categories_)]
    owner = list(num) + [c for c, n in zip(cat, sizes) for _ in range(n)]
    assert len(owner) == len(pre.get_feature_names_out())
    return owner


def shap_by_feature(fit: dict) -> dict:
    """SHAP values on test, summed per raw feature. Also returns the base value
    and the additivity error |base + sum(SHAP) - logit(score)|."""
    model = fit["model"]
    Z_train, Z_test = _encode(model, fit["X_train"]), _encode(model, fit["X_test"])
    masker = shap.maskers.Independent(Z_train, max_samples=len(Z_train))
    sv = shap.LinearExplainer(model.named_steps["clf"], masker)(Z_test)
    owner = column_owner(model)
    phi = pd.DataFrame(sv.values, columns=owner).T.groupby(level=0, sort=False).sum().T
    base = float(np.ravel(sv.base_values)[0])
    err = np.abs(base + phi.sum(axis=1) - logit(model.predict_proba(fit["X_test"])[:, 1])).max()
    return {"phi": phi[fit["X_test"].columns], "base": base, "additivity_error": err}


def global_importance(phi: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per feature (log-odds), largest first."""
    return phi.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")


def local_cases(fit: dict, phi: pd.DataFrame, top: int = 8) -> dict:
    """Three example patients, picked by a rule and not by hand: in each category
    the patient whose score is closest to the category's median score."""
    p = fit["pred"]
    f, y = p[MAIN_FLAG], p["y"]
    cats = {"Found: readmitted and flagged": (y == 1) & (f == 1),
            "Missed: readmitted, not flagged (African American woman)":
                (y == 1) & (f == 0) & (p["race_gender"] == "AfricanAmerican × Female"),
            "False alarm: flagged, not readmitted": (y == 0) & (f == 1)}
    out = {}
    for name, mask in cats.items():
        s = p.loc[mask, "score"]
        i = (s - s.median()).abs().idxmin()
        order = phi.loc[i].abs().sort_values(ascending=False).index[:top]
        out[name] = {"row": i, "score": p.at[i, "score"], "group": p.at[i, "race_gender"],
                     "table": pd.DataFrame({"value": fit["X_test"].loc[i, order].astype(str),
                                            "shap": phi.loc[i, order]}),
                     "rest": phi.loc[i].drop(order).sum()}
    return out


def neutral_values(X_train: pd.DataFrame) -> pd.Series:
    """Raw replacement values: train median (numeric), most frequent category (categorical)."""
    num, cat = column_types(X_train)
    return pd.concat([X_train[num].median(), X_train[cat].mode().iloc[0]])[X_train.columns]


def neutral_shap(fit: dict, phi: pd.DataFrame) -> pd.Series:
    """SHAP value of every feature at its neutral value: coef * (x_neutral - train mean)."""
    model, neutral = fit["model"], neutral_values(fit["X_train"])
    row = _delete(fit["X_test"].iloc[[0]], np.ones((1, len(neutral)), bool), neutral)
    delta = (_encode(model, row) - _encode(model, fit["X_test"].iloc[[0]]))[0]
    change = pd.Series(delta * model.named_steps["clf"].coef_[0], index=column_owner(model))
    return phi.iloc[0] + change.groupby(level=0, sort=False).sum()[phi.columns]


def _delete(X: pd.DataFrame, mask: np.ndarray, neutral: pd.Series) -> pd.DataFrame:
    out = X.copy()
    for j, c in enumerate(X.columns):
        out[c] = out[c].where(~mask[:, j], neutral[c])
    return out


def _top_mask(rank_by: np.ndarray, k: int) -> np.ndarray:
    """True for the k largest entries of every row."""
    m = np.zeros(rank_by.shape, dtype=bool)
    np.put_along_axis(m, np.argpartition(-rank_by, k - 1, axis=1)[:, :k], True, axis=1)
    return m


def deletion_test(fit: dict, phi: pd.DataFrame, ks=KS, n_random: int = N_RANDOM,
                  seed: int = SEED) -> dict:
    """Mean |change of the log-odds| on all test encounters when k features are deleted.

    Four ways to choose the k features (STRATEGIES). "random_active" only draws
    features whose value differs from the neutral one; it is the fair random
    comparison, because deleting e.g. a drug that was not given changes nothing.
    "global" asks whether the PATIENT-specific ranking adds anything.
    """
    model, X, neutral = fit["model"], fit["X_test"], neutral_values(fit["X_train"])
    rng = np.random.default_rng(seed)
    base_p = model.predict_proba(X)[:, 1]
    # The log-odds are additive, so the effect of deleting feature j is the same
    # whatever else is deleted: D[i, j] = SHAP(x_ij) - SHAP(neutral_j). This
    # replaces ~90 pipeline runs; it is checked against the pipeline below.
    D = phi.to_numpy() - neutral_shap(fit, phi).to_numpy()
    flagged = fit["pred"][MAIN_FLAG].to_numpy() == 1
    thr = base_p[flagged].min()
    active = np.column_stack([(X[c] != neutral[c]).to_numpy() for c in X.columns])
    A = phi.abs().to_numpy()
    G = np.tile(global_importance(phi)[X.columns].to_numpy(), (len(X), 1))

    def score_after(mask):
        return expit(logit(base_p) - (D * mask).sum(axis=1))

    def change(mask):
        q = score_after(mask)
        return np.abs(logit(q) - logit(base_p)), np.abs(q - base_p), (q < thr)[flagged].mean()

    for m in (_top_mask(A, 5), _top_mask(rng.random(A.shape), 10)):
        real = model.predict_proba(_delete(X, m, neutral))[:, 1]
        assert np.allclose(real, score_after(m), atol=1e-9), "deletion shortcut differs from the pipeline"
    rng = np.random.default_rng(seed)

    per_row, rows = {}, []
    for k in ks:
        for s in STRATEGIES:
            runs = []
            for _ in range(n_random if s.startswith("random") else 1):
                if s == "shap":
                    m = _top_mask(A, k)
                elif s == "global":
                    m = _top_mask(G, k)
                else:
                    u = rng.random(A.shape)
                    m = _top_mask(u + (active if s == "random_active" else 0), k)
                runs.append(change(m))
            per_row[(k, s)] = np.mean([r[0] for r in runs], axis=0)
            rows.append({"k": k, "strategy": s, "abs_change_logodds": per_row[(k, s)].mean(),
                         "abs_change_prob": np.mean([r[1].mean() for r in runs]),
                         "flags_lost": np.mean([r[2] for r in runs])})
    top1 = A.argmax(axis=1)
    return {"table": pd.DataFrame(rows).set_index(["k", "strategy"]), "per_row": per_row,
            "n_active": active.sum(axis=1),
            "top1_neutral_by_feature": pd.Series(X.columns[top1])[~active[np.arange(len(X)), top1]]
            .value_counts(normalize=True),
            "top1_already_neutral": 1 - active[np.arange(len(X)), top1].mean()}


def _patient_weights(pred: pd.DataFrame, n_boot: int, seed: int):
    """Cluster bootstrap as in step 4a: yields one weight per encounter."""
    pat = pd.factorize(pred["patient_nbr"])[0]
    n = pat.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n, n), minlength=n)[pat].astype(float)


def deletion_ci(fit: dict, dele: dict, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """SHAP top-k change divided by the change of each comparison, with 95% intervals."""
    pr = dele["per_row"]
    keys = [(k, s) for k in sorted({k for k, _ in pr}) for s in STRATEGIES if s != "shap"]
    boot = np.array([[(w @ pr[(k, "shap")]) / (w @ pr[(k, s)]) for k, s in keys]
                     for w in _patient_weights(fit["pred"], n_boot, seed)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"ratio": [pr[(k, "shap")].mean() / pr[(k, s)].mean() for k, s in keys],
                         "ratio_lo": lo, "ratio_hi": hi},
                        index=pd.MultiIndex.from_tuples(keys, names=["k", "compared with"]))


def permutation_table(fit: dict, phi: pd.DataFrame, n_repeats: int = N_REPEATS) -> pd.DataFrame:
    """ROC-AUC drop when a feature is shuffled on test, next to mean |SHAP|."""
    r = permutation_importance(fit["model"], fit["X_test"], fit["pred"]["y"], scoring="roc_auc",
                               n_repeats=n_repeats, random_state=SEED, n_jobs=N_JOBS)
    t = pd.DataFrame({"mean_abs_shap": global_importance(phi)[fit["X_test"].columns],
                      "auc_drop": r.importances_mean, "auc_drop_sd": r.importances_std},
                     index=fit["X_test"].columns)
    t["shap_rank"] = t["mean_abs_shap"].rank(ascending=False).astype(int)
    t["perm_rank"] = t["auc_drop"].rank(ascending=False, method="first").astype(int)
    return t.sort_values("shap_rank")


def agreement(t: pd.DataFrame, top: int = 10) -> dict:
    """Overlap of the two top lists and Spearman rank correlations."""
    a, b = set(t.index[t.shap_rank <= top]), set(t.index[t.perm_rank <= top])
    head = t[t.shap_rank <= top]
    return {"top_overlap": len(a & b), "only_shap": sorted(a - b), "only_permutation": sorted(b - a),
            "spearman_all": spearmanr(t.mean_abs_shap, t.auc_drop)[0],
            "spearman_shap_top": spearmanr(head.mean_abs_shap, head.auc_drop)[0]}


def gap_decomposition(fit: dict, phi: pd.DataFrame, a: str = "AfricanAmerican × Female",
                      b: str = "Caucasian × Female", label: int = 1, n_boot: int = N_BOOT,
                      seed: int = SEED) -> pd.DataFrame:
    """Which features make the mean log-odds of group a differ from group b?

    Mean SHAP in a minus mean SHAP in b, per feature, among encounters with the
    given true label (1 = readmitted, the patients recall is about; None = all).
    SHAP is additive, so the rows sum exactly to the difference of the mean
    log-odds. Descriptive: it says which inputs carry the gap, not why.
    """
    p = fit["pred"]
    keep = np.ones(len(p), bool) if label is None else (p["y"] == label).to_numpy()
    ma = ((p["race_gender"] == a).to_numpy() & keep)
    mb = ((p["race_gender"] == b).to_numpy() & keep)
    V = np.column_stack([phi.to_numpy(), phi.sum(axis=1)])
    ia, ib = np.flatnonzero(ma), np.flatnonzero(mb)
    Va, Vb = V[ia], V[ib]

    def gap(w):
        return w[ia] @ Va / w[ia].sum() - w[ib] @ Vb / w[ib].sum()

    boot = np.array([gap(w) for w in _patient_weights(p, n_boot, seed)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    t = pd.DataFrame({"gap": gap(np.ones(len(p))), "gap_lo": lo, "gap_hi": hi},
                     index=list(phi.columns) + ["TOTAL (mean log-odds)"])
    order = t.index[:-1][np.argsort(-t["gap"].abs().to_numpy()[:-1])]
    return t.loc[["TOTAL (mean log-odds)", *order]]


def plot_global(t: pd.DataFrame, top: int = 15):
    """Mean |SHAP| (left) and ROC-AUC drop (right), same feature order."""
    d = t.head(top).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.32 * top + 1.2), sharey=True)
    ax[0].barh(d.index, d.mean_abs_shap, color="tab:blue")
    ax[0].set_xlabel("mean |SHAP| on test (log-odds)"); ax[0].set_title("SHAP (global)")
    ax[1].barh(d.index, d.auc_drop, xerr=d.auc_drop_sd, color="tab:orange", ecolor="black", capsize=2)
    ax[1].set_xlabel("ROC-AUC drop when shuffled (± sd)"); ax[1].set_title("Permutation importance")
    fig.tight_layout()
    return fig


def plot_local(cases: dict):
    """One panel per example patient: the largest SHAP values with the raw values."""
    fig, axes = plt.subplots(len(cases), 1, figsize=(8.5, 2.9 * len(cases)))
    for ax, (name, c) in zip(axes, cases.items()):
        t = c["table"].iloc[::-1]
        names = [f"{f} = {v}" for f, v in t["value"].items()]
        vals = [c["rest"], *t["shap"]]
        ax.barh(["all other features", *names], vals,
                color=["tab:red" if v > 0 else "tab:blue" for v in vals])
        ax.axvline(0, c="black", lw=0.8); ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"{name}\nscore {c['score']:.3f}", fontsize=9)
    axes[-1].set_xlabel("SHAP value (log-odds): red raises the risk score, blue lowers it")
    fig.tight_layout()
    return fig


def plot_deletion(table: pd.DataFrame, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4))
    for (s, lab), m in zip(STRATEGIES.items(), "os^D"):
        d = table.xs(s, level="strategy")["abs_change_logodds"]
        ax.plot(d.index, d, marker=m, label=lab, ls="-" if s == "shap" else "--")
    ax.set_xticks(list(KS)); ax.set_ylim(0); ax.legend(fontsize=8)
    ax.set_xlabel("features deleted (k)"); ax.set_ylabel("mean |change of log-odds| on test")
    return ax


if __name__ == "__main__":
    # python -m src.explain  -> refits the main model (checked) and prints all step 6a tables.
    pd.set_option("display.width", 180)
    fit = fit_main_model()
    print(f"\nrefit vs saved test scores: max difference {fit['max_score_diff']:.1e}")
    sh = shap_by_feature(fit)
    phi = sh["phi"]
    print(f"base value (log-odds) {sh['base']:.3f}; additivity error {sh['additivity_error']:.1e}")
    t = permutation_table(fit, phi)
    print("\nGlobal importance:\n", t.head(15).round(4).to_string())
    print("\nAgreement:", agreement(t))
    for name, c in local_cases(fit, phi).items():
        print(f"\n{name}: score {c['score']:.3f} ({c['group']}), other features {c['rest']:+.3f}")
        print(c["table"].round(3).to_string())
    d = deletion_test(fit, phi)
    print("\nDeletion test:\n", d["table"].round(4).to_string())
    print("\nSHAP top-k / comparison:\n", deletion_ci(fit, d).round(2).to_string())
    print(f"\nnon-neutral features per patient: median {np.median(d['n_active']):.0f}, min {d['n_active'].min()}; "
          f"top-1 SHAP feature already at its neutral value: {d['top1_already_neutral']:.1%}\n",
          d["top1_neutral_by_feature"].head(4).round(3).to_string())
    for lab, name in [(1, "readmitted"), (0, "not readmitted"), (None, "all")]:
        for g in ("Female", "Male"):
            r = gap_decomposition(fit, phi, f"AfricanAmerican × {g}", f"Caucasian × {g}", lab)
            print(f"\nMean log-odds gap AA - Caucasian, {g}, {name}:\n", r.head(9).round(3).to_string())
