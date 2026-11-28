"""Patient-level train / validation / test split (about 60 / 20 / 20).

One patient can have many encounters. If the same patient appeared in both
train and test, the model could memorise the patient instead of learning the
risk, and the test score would be too optimistic. So we split by patient_nbr.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def _one_fold(y, groups, n_splits, seed):
    """Return (rest_idx, held_out_idx) for one stratified, grouped fold."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return next(cv.split(np.zeros(len(y)), y, groups))


def patient_split(df: pd.DataFrame, y: pd.Series, seed: int = SEED) -> dict:
    """Split row labels of df into train/val/test without sharing any patient."""
    patients = df["patient_nbr"].to_numpy()
    # 1/5 of patients -> test
    rest, test = _one_fold(y.to_numpy(), patients, 5, seed)
    # 1/4 of the remaining 4/5 -> validation (= 1/5 of all)
    tr, va = _one_fold(y.to_numpy()[rest], patients[rest], 4, seed)
    idx = {"train": df.index[rest[tr]], "val": df.index[rest[va]], "test": df.index[test]}

    # Leakage checks: no patient may appear in two splits, no row is lost.
    sets = {k: set(df.loc[v, "patient_nbr"]) for k, v in idx.items()}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]
    assert sum(len(v) for v in idx.values()) == len(df)
    return idx


def split_summary(df: pd.DataFrame, y: pd.Series, idx: dict) -> pd.DataFrame:
    return pd.DataFrame([{"split": k, "rows": len(v),
                          "patients": df.loc[v, "patient_nbr"].nunique(),
                          "positives": int(y.loc[v].sum()),
                          "pos_rate": round(y.loc[v].mean(), 4)}
                         for k, v in idx.items()]).set_index("split")


if __name__ == "__main__":
    # python -m src.split  -> runs step 1 end to end and prints every count.
    from src import data

    pd.set_option("display.width", 120)
    raw = data.load_raw()
    df = data.clean(raw)
    y, groups, X = data.make_target(df), data.make_groups(df), data.make_features(df)
    print(f"\nfeatures: {X.shape[1]} columns, positive rate {y.mean():.4f}\n")

    idx = patient_split(df, y)
    print("Split (no patient shared between splits - checked):")
    print(split_summary(df, y, idx), "\n")

    print("Group sizes on the TEST split:")
    print(data.group_sizes(y.loc[idx["test"]], groups.loc[idx["test"]]).to_string(index=False))
