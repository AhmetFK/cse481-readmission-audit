"""Load and clean the Diabetes 130-US Hospitals dataset (UCI id 296).

Only row-wise, label-free cleaning happens here. Anything that is *fitted*
(encoders, scalers, rare-category grouping, thresholds) belongs to the model
pipeline and is fitted on the training split only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "diabetic_data.csv"
URL = ("https://archive.ics.uci.edu/static/public/296/"
       "diabetes+130-us+hospitals+for+years+1999-2008.zip")

# discharge_disposition_id codes for death or hospice (see IDS_mapping.csv):
# 11 expired, 13 hospice/home, 14 hospice/medical facility,
# 19/20/21 expired at home / in a facility / place unknown.
DEATH_OR_HOSPICE = {11, 13, 14, 19, 20, 21}

ID_COLS = ["encounter_id", "patient_nbr"]
SENSITIVE_COLS = ["race", "gender"]
# Coded as integers in the file but they are categories, not quantities.
CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]


def _log(step: str, df: pd.DataFrame) -> None:
    print(f"{step:<55} rows={len(df):>7,}  patients={df['patient_nbr'].nunique():>7,}")


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read the raw CSV. Download it first if it is missing."""
    if not path.exists():
        import io, urllib.request, zipfile
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA_DIR)
    # keep_default_na=False: pandas would otherwise read the string "None"
    # (= "test not done" in max_glu_serum / A1Cresult) as missing.
    # Only "?" marks a truly missing value in this file.
    return pd.read_csv(path, keep_default_na=False, na_values=["?"], low_memory=False)


def icd9_group(code) -> str:
    """Map an ICD-9 code to one of the 9 groups used by Strack et al. (2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code[0] in "VE":                 # supplementary / external-cause codes
        return "Other"
    x = float(code)
    if 390 <= x <= 459 or int(x) == 785:
        return "Circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "Respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "Digestive"
    if int(x) == 250:
        return "Diabetes"
    if 800 <= x <= 999:
        return "Injury"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "Genitourinary"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


def clean(df: pd.DataFrame, first_only: bool = False) -> pd.DataFrame:
    """Row filters and label-free column fixes. Prints the row count after each step."""
    _log("0. raw file", df)

    df = df[~df["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)]
    _log("1. drop death / hospice discharges", df)

    df = df[df["gender"] != "Unknown/Invalid"]
    _log("2. drop gender == Unknown/Invalid", df)

    if first_only:
        # Optional variant (Strack et al.): keep each patient's first encounter.
        df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
        _log("3. keep first encounter per patient", df)

    df = df.copy()
    # weight is ~97% missing; examide and citoglipton have a single value.
    constant = [c for c in df.columns if df[c].nunique(dropna=False) == 1]
    df = df.drop(columns=["weight"] + constant)
    print(f"   dropped columns: weight + constant {constant}")

    # "?" is kept as its own category: unknown race is a group we audit.
    for c in ["race", "payer_code", "medical_specialty"]:
        df[c] = df[c].fillna("Unknown")
    for c in CODE_COLS:
        df[c] = df[c].astype(str)
    for c in DIAG_COLS:
        df[c] = df[c].map(icd9_group)

    # "[70-80)" -> 75: an ordinal age for the model (audit bands are separate).
    df["age_num"] = df["age"].str.extract(r"\[(\d+)-").astype(int)[0] + 5
    return df


def make_target(df: pd.DataFrame) -> pd.Series:
    """1 = readmitted within 30 days. '>30' and 'NO' are both 0."""
    return (df["readmitted"] == "<30").astype(int).rename("y")


def make_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Audit attributes. Kept apart from the features."""
    band = pd.cut(df["age_num"], bins=[0, 30, 60, 100], right=False,
                  labels=["<30", "30-60", "60+"])
    return pd.DataFrame({"race": df["race"], "gender": df["gender"],
                         "age_band": band.astype(str)}, index=df.index)


def make_features(df: pd.DataFrame, include_sensitive: bool = False) -> pd.DataFrame:
    """Model inputs. The label, IDs and raw age string are never features.

    include_sensitive=False drops race and gender (fairness through unawareness);
    age stays because it is clinically relevant.
    """
    drop = ID_COLS + ["readmitted", "age"]
    if not include_sensitive:
        drop += SENSITIVE_COLS
    return df.drop(columns=drop)


def group_sizes(y: pd.Series, groups: pd.DataFrame) -> pd.DataFrame:
    """n, number of positives and base rate for every audit group."""
    rows = []
    for attr in groups.columns:
        for g, idx in groups.groupby(attr).groups.items():
            yy = y.loc[idx]
            rows.append({"attribute": attr, "group": g, "n": len(yy),
                         "n_pos": int(yy.sum()), "base_rate": round(yy.mean(), 3)})
    return pd.DataFrame(rows)
