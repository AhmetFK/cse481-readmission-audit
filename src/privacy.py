"""Step 6b (C1): membership-inference test on our own model.

Question: can an attacker who sees the model's score for a patient (and knows
the patient's record and true outcome) tell whether that patient was in the
TRAINING data? Members = train encounters, non-members = test encounters; the
split is by patient, so a patient is never on both sides.

Two attacks (decision K4, history.md):
* loss attack (Yeom et al., 2018): low loss -> "member". One rule for everybody;
* LiRA (Carlini et al., 2022): shadow models, trained on random halves of the
  patients, show how each encounter is scored when its patient is IN and when
  it is OUT; the attack asks which of the two the real score looks like.

Shadow models: N_SHADOW copies of the step 2 pipeline. The pool is all patients
(train + val + test), so a half (50% of the data) is close to the real training
size (60%). Every patient is IN for exactly half of the shadow models. The
attack is evaluated on train and test only.

Measures: attack AUC (0.5 = guessing), advantage = TPR - FPR at a threshold
fixed in advance (not the best one on these data, which would always be > 0),
and TPR at a low FPR (guessing: TPR = FPR). Intervals: patient-level bootstrap.

Positive control: the same code attacks a model that is overfitted on purpose.
If it did not succeed there, a result near 0.5 on the real model would mean nothing.

The main model, its threshold and the saved predictions are not changed.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import data
from src.bootstrap import N_BOOT
from src.explain import fit_main_model
from src.fairness import ORDER, POOLED_LABEL, POOLED_RACE, SMALL_CELL
from src.model import build_pipeline
from src.split import SEED

N_SHADOW = 64
N_JOBS = max(1, (os.cpu_count() or 2) // 2)  # half of the cores
FPRS = (0.01, 0.001)
GROUP_FPR = 0.01  # 0.1% of a group's non-members is only a few encounters
ATTACKS = {"loss": "Loss attack (Yeom)", "lira": "LiRA (Carlini)"}
MIA_FILE = data.DATA_DIR / "membership_scores.csv"
CONTROL_PATIENTS = 2000


def true_class_logit(log_odds: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log(p / (1 - p)) where p is the probability given to the TRUE outcome."""
    return np.where(y == 1, log_odds, -log_odds)


def balanced_halves(n_patients: int, n_models: int, seed: int = SEED) -> np.ndarray:
    """Boolean (patients, models): every patient is IN for exactly half of the models."""
    rank = np.random.default_rng(seed).random((n_patients, n_models)).argsort(axis=1)
    return rank < n_models // 2


def _shadow_score(X, y, in_rows, pipe_kw, clf_kw):
    m = build_pipeline(X, **pipe_kw).set_params(**clf_kw)
    m.fit(X[in_rows], y[in_rows])
    return true_class_logit(m.decision_function(X), y.to_numpy())


def shadow_scores(X, y, patients, n_models=N_SHADOW, seed=SEED, pipe_kw=None, clf_kw=None):
    """True-class logit of every row under every shadow model, and the IN mask."""
    code = pd.factorize(patients)[0]
    is_in = balanced_halves(code.max() + 1, n_models, seed)[code]
    cols = Parallel(n_jobs=N_JOBS)(
        delayed(_shadow_score)(X, y, is_in[:, j], pipe_kw or {}, clf_kw or {})
        for j in range(n_models))
    return np.column_stack(cols), is_in


def lira_score(phi: np.ndarray, shadow: np.ndarray, is_in: np.ndarray) -> np.ndarray:
    """Log-likelihood ratio IN vs OUT for each row (> 0: looks like a member).

    Normal distributions with one mean per side and one shared variance per row
    (more stable than two variances from n_models / 2 values each).
    """
    k = is_in.sum(1)
    out = ~is_in
    mu_in = (shadow * is_in).sum(1) / k
    mu_out = (shadow * out).sum(1) / out.sum(1)
    res = shadow - np.where(is_in, mu_in[:, None], mu_out[:, None])
    var = (res ** 2).sum(1) / (shadow.shape[1] - 2)
    return ((phi - mu_out) ** 2 - (phi - mu_in) ** 2) / (2 * np.maximum(var, 1e-12))


def _attack_frame(phi, shadow, is_in, member, patients) -> pd.DataFrame:
    """Attack scores (higher = more like a member) and the fixed-threshold guesses."""
    loss = np.logaddexp(0, -phi)
    lira = lira_score(phi, shadow, is_in)
    return pd.DataFrame({
        "patient_nbr": np.asarray(patients), "member": member.astype(int),
        "loss": -loss, "lira": lira,
        # Yeom: "member" if the loss is below the average training loss.
        "guess_loss": (loss < loss[member].mean()).astype(int),
        "guess_lira": (lira > 0).astype(int)})


def run(seed: int = SEED, n_models: int = N_SHADOW) -> dict:
    """Both attacks on the main model. Saves one row per train/test encounter."""
    fit = fit_main_model()  # step 2 model, checked against the saved scores
    df, X, y, idx = fit["df"], fit["X"], fit["y"], fit["idx"]
    shadow, is_in = shadow_scores(X, y, df["patient_nbr"], n_models, seed)

    member = X.index.isin(idx["train"])
    keep = member | X.index.isin(idx["test"])
    phi = true_class_logit(fit["model"].decision_function(X), y.to_numpy())
    att = _attack_frame(phi[keep], shadow[keep], is_in[keep], member[keep],
                        df["patient_nbr"][keep])
    groups = fit["groups"][keep].reset_index(drop=True)
    att = pd.concat([att, groups], axis=1)
    att["race_pooled"] = att["race"].replace(POOLED_RACE)
    att["y"] = y[keep].to_numpy()
    att.to_csv(MIA_FILE, index=False)
    return {"attack": att, "max_score_diff": fit["max_score_diff"], "fit": fit}


def positive_control(fit: dict, n_patients: int = CONTROL_PATIENTS, seed: int = SEED) -> pd.DataFrame:
    """Same attacks on a model overfitted on purpose: few patients, almost no
    regularisation, every rare category kept. Half of the patients are members."""
    df = fit["df"]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(df["patient_nbr"].unique(), n_patients, replace=False)
    rows = df["patient_nbr"].isin(chosen).to_numpy()
    X, y, pat = fit["X"][rows], fit["y"][rows], df["patient_nbr"][rows]
    member = pat.isin(chosen[:n_patients // 2]).to_numpy()
    kw = {"pipe_kw": {"min_frequency": 1}, "clf_kw": {"clf__C": 1000.0}}
    phi = _shadow_score(X, y, member, **kw)
    shadow, is_in = shadow_scores(X, y, pat, seed=seed + 1, **kw)
    return _attack_frame(phi, shadow, is_in, member, pat)


def _measures(score, guess, member, fprs):
    """Function w -> [AUC, advantage, TPR at each FPR] for encounter weights w."""
    order = np.argsort(-score, kind="stable")
    s, m, g = score[order], member[order].astype(bool), guess[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # equal scores enter together

    def f(w):
        w = w[order]
        wm, wn = w * m, w * ~m
        tpr = np.r_[0, np.cumsum(wm)[ends]] / wm.sum()
        fpr = np.r_[0, np.cumsum(wn)[ends]] / wn.sum()
        auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
        adv = (wm @ g) / wm.sum() - (wn @ g) / wn.sum()
        # highest TPR whose FPR does not exceed the limit
        low = [tpr[np.searchsorted(fpr, a + 1e-12, side="right") - 1] for a in fprs]
        return np.array([auc, adv, *low])
    return f


def attack_ci(att: pd.DataFrame, attack: str, fprs=FPRS, n_boot: int = N_BOOT,
              seed: int = SEED) -> dict:
    """Measures with 95% intervals. Member and non-member patients are resampled
    separately. The models are not retrained, so training randomness is not included."""
    f = _measures(att[attack].to_numpy(), att[f"guess_{attack}"].to_numpy(),
                  att["member"].to_numpy(), fprs)
    pat = pd.factorize(att["patient_nbr"])[0]
    mem = att["member"].to_numpy() == 1
    sides = [np.unique(pat[mem]), np.unique(pat[~mem])]
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2 + len(fprs)))
    for b in range(n_boot):
        drawn = np.zeros(pat.max() + 1)
        for s in sides:
            drawn[s] = np.bincount(rng.integers(0, len(s), len(s)), minlength=len(s))
        boot[b] = f(drawn[pat])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out = {}
    names = ["auc", "advantage"] + [f"tpr@{a:.1%}" for a in fprs]
    for k, v, l, h in zip(names, f(np.ones(len(att))), lo, hi):
        out[k], out[f"{k}_lo"], out[f"{k}_hi"] = v, l, h
    return out


def overall_table(att: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    return pd.DataFrame({name: attack_ci(att, a, n_boot=n_boot)
                         for a, name in ATTACKS.items()}).T


def group_table(att: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Attack results inside every group. Small cells (< SMALL_CELL test positives): AUC only."""
    jobs = []
    for attr in ["race", "race_pooled", "gender", "age_band"]:
        for g in ([POOLED_LABEL] if attr == "race_pooled" else ORDER[attr]):
            d = att[att[attr] == g]
            jobs += [(attr, g, a, d) for a in ATTACKS]
    res = Parallel(n_jobs=N_JOBS)(
        delayed(attack_ci)(d, a, (GROUP_FPR,), n_boot) for _, _, a, d in jobs)
    rows = []
    for (attr, g, a, d), r in zip(jobs, res):
        non = d[d.member == 0]
        small = int(non["y"].sum()) < SMALL_CELL
        if small:
            r = {k: (v if k.startswith("auc") else np.nan) for k, v in r.items()}
        rows.append({"attribute": attr, "group": g, "attack": a, "members": int(d.member.sum()),
                     "non_members": len(non), "small_cell": small, **r})
    return pd.DataFrame(rows).set_index(["attribute", "group", "attack"])


def format_ci(t: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """'value [lo, hi]' text for every measure."""
    out = t[[c for c in t if c in ("members", "non_members", "small_cell")]].copy()
    for c in [c for c in t if f"{c}_lo" in t]:
        out[c] = [f"{v:.{digits}f} [{l:.{digits}f}, {h:.{digits}f}]" if pd.notna(v) else "-"
                  for v, l, h in zip(t[c], t[f"{c}_lo"], t[f"{c}_hi"])]
    return out


def _roc(att, attack):
    from sklearn.metrics import roc_curve
    return roc_curve(att["member"], att[attack])[:2]


def plot_attacks(att: pd.DataFrame, control: pd.DataFrame, groups: pd.DataFrame):
    """Left: ROC of the attacks on log axes, main model and control. Right: LiRA AUC per group."""
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"loss": "#eb6834", "lira": "#2a78d6"}
    for d, style, who in [(att, "-", "our model"), (control, "--", "overfitted control")]:
        for a, name in ATTACKS.items():
            fpr, tpr = _roc(d, a)
            a0.plot(fpr, tpr, style, color=colors[a], lw=1.8, label=f"{name}, {who}")
    a0.plot([1e-4, 1], [1e-4, 1], color="grey", lw=1, ls=":", label="guessing")
    a0.set(xscale="log", yscale="log", xlim=(1e-3, 1), ylim=(1e-3, 1.05),
           xlabel="False positive rate (non-members called members)",
           ylabel="True positive rate (members found)", title="Attack ROC (log axes)")
    a0.legend(fontsize=8, loc="lower right")
    t = groups.xs("lira", level="attack").iloc[::-1]
    for i, (_, r) in enumerate(t.iterrows()):
        a1.errorbar(r.auc, i, xerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="o", capsize=3,
                    color=colors["lira"], mfc="white" if r.small_cell else colors["lira"])
    a1.axvline(0.5, color="grey", ls=":", lw=1)
    a1.set_yticks(range(len(t)), [g for _, g in t.index])
    a1.set(xlabel="LiRA attack AUC, 95% interval (0.5 = guessing)",
           title="Per group (hollow: small cell)")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # python -m src.privacy  (needs python -m src.model first)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    out = run()
    att = out["attack"]
    print(f"\nrefit vs saved test scores, max difference: {out['max_score_diff']:.1e}")
    print(f"members {att.member.sum():,}, non-members {(att.member == 0).sum():,}, shadow models {N_SHADOW}")
    print("\nAttacks on our model:\n", format_ci(overall_table(att), 4).T)
    ctl = positive_control(out["fit"])
    print("\nPositive control (overfitted on purpose):\n", format_ci(overall_table(ctl), 4).T)
    print("\nPer group:\n", format_ci(group_table(att)).to_string())
    print(f"\nAttack scores saved to {MIA_FILE}")
