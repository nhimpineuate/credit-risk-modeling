"""Loading, cleaning and splitting the UCI "Default of Credit Card Clients" dataset.

Dataset: 30,000 Taiwanese credit-card clients (April-September 2005).
  LIMIT_BAL            credit limit (NT$)
  SEX                  1 = male, 2 = female
  EDUCATION            1 = graduate school, 2 = university, 3 = high school, 4 = other
  MARRIAGE             1 = married, 2 = single, 3 = other
  AGE                  years
  PAY_1 ... PAY_6      repayment status, month 1 = September (latest) ... month 6 = April
                       -2 = no consumption, -1 = paid in full, 0 = revolving credit,
                       1..8 = payment delayed by that many months
  BILL_AMT1 ... 6      bill statement amount per month
  PAY_AMT1 ... 6       amount paid per month
  default              1 = defaulted next month (target)
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RANDOM_STATE, RAW_DIR, TARGET

PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
RAW_FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS

# Different copies of the dataset (UCI .xls, Kaggle .csv) use slightly different headers.
RENAME_MAP = {
    "PAY_0": "PAY_1",
    "default.payment.next.month": TARGET,
    "default payment next month": TARGET,
    "DEFAULT": TARGET,
}


def find_raw_file():
    """Return the first dataset file found in data/raw/, or None."""
    for pattern in ("*.csv", "*.xls", "*.xlsx"):
        files = sorted(RAW_DIR.glob(pattern))
        if files:
            return files[0]
    return None


def load_raw(path):
    """Read the UCI file (.xls/.xlsx/.csv). The UCI Excel file has an extra title row."""
    path = Path(path)
    is_csv = path.suffix.lower() == ".csv"
    read = pd.read_csv if is_csv else pd.read_excel
    df = read(path)
    if "LIMIT_BAL" not in df.columns:  # title row on top: real header is the second row
        df = read(path, header=1)
    return df


def standardize_input(df):
    """Validate and clean applicant records. Used for training data AND for app uploads."""
    df = df.rename(columns=RENAME_MAP)
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    out = df[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = int(out.isna().any(axis=1).sum())
    if bad:
        raise ValueError(f"{bad} row(s) contain missing or non-numeric values.")
    # Undocumented category codes in the original data are merged into "other".
    out["EDUCATION"] = out["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    out["MARRIAGE"] = out["MARRIAGE"].replace({0: 3})
    return out


def clean_raw(df):
    """Training-data cleaning: standardized features + target."""
    df = df.rename(columns=RENAME_MAP)
    if TARGET not in df.columns:
        raise ValueError(f"Target column not found (expected '{TARGET}' or "
                         "'default payment next month').")
    keep = df[TARGET].notna()
    X = standardize_input(df[keep])
    X[TARGET] = df.loc[keep, TARGET].astype(int).values
    return X.reset_index(drop=True)


def split_data(df, val_size=0.15, test_size=0.15):
    """Stratified train / validation / test split (70 / 15 / 15)."""
    y = df[TARGET]
    X = df.drop(columns=TARGET)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=val_size + test_size, stratify=y, random_state=RANDOM_STATE)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=test_size / (val_size + test_size),
        stratify=y_tmp, random_state=RANDOM_STATE)
    return {"train": (X_tr, y_tr), "val": (X_val, y_val), "test": (X_te, y_te)}
