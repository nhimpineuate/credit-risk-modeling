"""Row-level feature engineering. Stateless, so it can live inside the saved sklearn pipeline."""
import numpy as np

from .data_processing import BILL_COLS, CAT_COLS, PAY_COLS, PAYAMT_COLS


def add_features(X):
    """Add credit-behaviour features to raw applicant data (a DataFrame)."""
    X = X.copy()
    limit = X["LIMIT_BAL"].where(X["LIMIT_BAL"] > 0)
    bills, pays, delays = X[BILL_COLS], X[PAYAMT_COLS], X[PAY_COLS]

    # Credit utilization: how much of the limit is being used
    X["util_avg"] = (bills.mean(axis=1) / limit).clip(-1, 5)
    X["util_latest"] = (X["BILL_AMT1"] / limit).clip(-1, 5)

    # Repayment behaviour
    X["avg_repayment"] = pays.mean(axis=1)
    X["repay_vs_limit"] = (X["avg_repayment"] / limit).clip(0, 5)

    # Payment delay frequency and severity (PAY_i > 0 means the payment was late)
    X["delay_freq"] = (delays > 0).sum(axis=1)
    X["max_delay"] = delays.max(axis=1)
    X["avg_delay"] = delays.clip(lower=0).mean(axis=1)

    # Outstanding balance trend: latest bill minus oldest bill, relative to the limit
    X["bill_trend"] = ((X["BILL_AMT1"] - X["BILL_AMT6"]) / limit).clip(-5, 5)

    # Payment-to-bill ratio: payment in month t pays the bill of month t+1,
    # so PAY_AMT1..5 are compared with BILL_AMT2..6
    paid = pays[PAYAMT_COLS[:5]].sum(axis=1).to_numpy()
    billed = bills[BILL_COLS[1:]].clip(lower=0).sum(axis=1).to_numpy()
    ratio = np.where(billed > 0, paid / np.where(billed > 0, billed, 1), 1.0)
    X["pay_to_bill"] = np.clip(ratio, 0, 5)

    X = X.fillna(0)
    for c in CAT_COLS:
        X[c] = X[c].astype(int)
    return X


ENGINEERED = ["util_avg", "util_latest", "avg_repayment", "repay_vs_limit", "delay_freq",
              "max_delay", "avg_delay", "bill_trend", "pay_to_bill"]
