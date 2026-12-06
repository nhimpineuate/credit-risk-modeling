"""Synthetic stand-in for the UCI dataset (same columns) so the pipeline and app can be tested
without downloading anything. Numbers produced from this data are NOT real results."""
import numpy as np
import pandas as pd

from .data_processing import BILL_COLS, PAY_COLS, PAYAMT_COLS


def make_demo_data(n=30000, seed=42):
    rng = np.random.default_rng(seed)
    limit = np.clip(np.round(rng.lognormal(11.6, 0.8, n), -4), 10000, 1_000_000)
    age = np.clip(rng.normal(35, 9, n).round(), 21, 75)
    risk = rng.normal(0, 1, n)  # latent "financial stress"; drives delays, utilization, default

    pay = []
    for _ in range(6):
        s = 0.9 * risk + 0.7 * rng.normal(size=n)
        p = np.select([s < -0.8, s < 0.5, s < 1.1, s < 1.7, s < 2.3], [-1, 0, 1, 2, 3], default=4)
        p = np.where((p == -1) & (rng.random(n) < 0.25), -2, p)
        pay.append(p)
    util = np.clip(0.35 + 0.18 * risk[:, None] + rng.normal(0, 0.2, (n, 6)), 0, 1.3)
    bills = np.round(util * limit[:, None])
    paid_frac = np.clip(0.35 - 0.2 * risk[:, None] + rng.normal(0, 0.25, (n, 6)), 0, 1.5)
    nxt = np.roll(bills, -1, axis=1)
    pay_amt = np.round(paid_frac * np.clip(nxt, 0, None) * (rng.random((n, 6)) < 0.9))

    z = -1.9 + 0.55 * np.clip(pay[0], 0, None) + 0.2 * np.clip(pay[1], 0, None) \
        + 0.5 * risk - 0.000002 * limit + 0.02 * (35 - age) - 0.6 * paid_frac.mean(axis=1)
    lo, hi = -6.0, 6.0
    for _ in range(40):  # find the intercept shift that gives a ~22% default rate
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() > 0.22:
            hi = mid
        else:
            lo = mid
    default = (rng.random(n) < 1 / (1 + np.exp(-(z + mid)))).astype(int)

    df = pd.DataFrame({
        "ID": np.arange(1, n + 1), "LIMIT_BAL": limit,
        "SEX": rng.choice([1, 2], n, p=[0.4, 0.6]),
        "EDUCATION": rng.choice([1, 2, 3, 4], n, p=[0.35, 0.47, 0.16, 0.02]),
        "MARRIAGE": rng.choice([1, 2, 3], n, p=[0.46, 0.53, 0.01]), "AGE": age,
    })
    for i, c in enumerate(PAY_COLS):
        df[c] = pay[i]
    for i, c in enumerate(BILL_COLS):
        df[c] = bills[:, i]
    for i, c in enumerate(PAYAMT_COLS):
        df[c] = pay_amt[:, i]
    df["default"] = default
    return df
