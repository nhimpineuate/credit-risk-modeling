"""SHAP explanations for the saved model."""
import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from .data_processing import CAT_COLS

warnings.filterwarnings("ignore", message="LightGBM binary classifier")

FRIENDLY = {
    "LIMIT_BAL": "Credit limit", "AGE": "Age",
    "util_avg": "Average credit utilization", "util_latest": "Latest credit utilization",
    "avg_repayment": "Average repayment amount", "repay_vs_limit": "Repayment relative to limit",
    "delay_freq": "Number of delayed payments", "max_delay": "Worst payment delay",
    "avg_delay": "Average payment delay", "bill_trend": "Outstanding balance trend",
    "pay_to_bill": "Payment-to-bill ratio",
}
CAT_LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}
# Plain-English reasons, used only for the direction that the SHAP value indicates.
RISK_TEXT = {
    "util_avg": "High credit utilization", "util_latest": "High latest credit utilization",
    "delay_freq": "Repeated payment delays", "max_delay": "Severe payment delay",
    "avg_delay": "Persistent payment delays", "pay_to_bill": "Low repayment-to-bill ratio",
    "avg_repayment": "Low average repayment amount", "repay_vs_limit": "Low repayment relative to limit",
    "bill_trend": "Growing outstanding balance", "LIMIT_BAL": "Low credit limit",
    "PAY_1": "Recent payment delay", "AGE": "Age profile associated with higher risk",
}
SAFE_TEXT = {
    "util_avg": "Low credit utilization", "util_latest": "Low latest credit utilization",
    "delay_freq": "Few or no payment delays", "max_delay": "No serious payment delay",
    "avg_delay": "On-time payment history", "pay_to_bill": "Healthy repayment-to-bill ratio",
    "avg_repayment": "Strong average repayment", "repay_vs_limit": "Strong repayment relative to limit",
    "bill_trend": "Shrinking outstanding balance", "LIMIT_BAL": "High credit limit",
    "PAY_1": "Paid on time recently",
}


# A plain-English reason is shown only when the applicant's actual value supports it. Correlated
# features can get SHAP values of the "wrong" sign, and a contradictory sentence would mislead.
RISK_CHECK = {
    "util_avg": lambda v: v >= 0.5, "util_latest": lambda v: v >= 0.5,
    "delay_freq": lambda v: v >= 1, "max_delay": lambda v: v >= 1, "avg_delay": lambda v: v >= 0.5,
    "pay_to_bill": lambda v: v <= 0.5, "bill_trend": lambda v: v > 0, "PAY_1": lambda v: v >= 1,
}
SAFE_CHECK = {
    "util_avg": lambda v: v <= 0.3, "util_latest": lambda v: v <= 0.3,
    "delay_freq": lambda v: v == 0, "max_delay": lambda v: v <= 0, "avg_delay": lambda v: v == 0,
    "pay_to_bill": lambda v: v >= 0.8, "bill_trend": lambda v: v < 0, "PAY_1": lambda v: v <= 0,
}


def pretty_feature(name):
    if name in FRIENDLY:
        return FRIENDLY[name]
    for c in CAT_COLS:
        if name.startswith(c + "_"):
            code = int(float(name[len(c) + 1:]))
            return f"{c.title()}: {CAT_LABELS[c].get(code, code)}"
    if name.startswith("PAY_AMT"):
        return f"Payment amount (month {name[-1]})"
    if name.startswith("BILL_AMT"):
        return f"Bill amount (month {name[-1]})"
    if name.startswith("PAY_"):
        return f"Repayment status (month {name[-1]})"
    return name


def _to_2d(sv):
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return sv


class ShapExplainer:
    """Wraps the fitted pipeline: raw applicant data in, SHAP values per feature out."""

    def __init__(self, calibrated_model, background_raw):
        pipe = calibrated_model.pipeline
        self.features, self.prep = pipe.named_steps["features"], pipe.named_steps["prep"]
        self.model = pipe.named_steps["model"]
        self.names = list(self.prep.get_feature_names_out())
        if isinstance(self.model, LogisticRegression):
            _, bg = self._transform(background_raw)
            self.explainer = shap.LinearExplainer(self.model, bg)
            self._linear = True
        else:
            self.explainer = shap.TreeExplainer(self.model)
            self._linear = False

    def _transform(self, raw):
        Xf = self.features.transform(raw)
        return Xf, np.asarray(self.prep.transform(Xf), dtype=float)

    def explain(self, raw):
        """Return (SHAP DataFrame, engineered-feature DataFrame) for the given raw rows."""
        Xf, Xt = self._transform(raw)
        if self._linear:
            sv = self.explainer.shap_values(Xt)
        else:
            sv = self.explainer.shap_values(Xt, check_additivity=False)
        return pd.DataFrame(_to_2d(sv), columns=self.names, index=raw.index), Xf


def _fmt(v):
    v = float(v)
    return f"{v:,.0f}" if abs(v) >= 1000 or v == int(v) else f"{v:,.2f}"


def local_factors(shap_row, feature_row, top=8):
    """Top contributing features for one applicant."""
    order = shap_row.abs().sort_values(ascending=False).index[:top]
    rows = []
    for name in order:
        contrib = float(shap_row[name])
        if name in feature_row.index:
            value = _fmt(feature_row[name])
        else:
            value = "yes"  # one-hot category
        text = (RISK_TEXT if contrib > 0 else SAFE_TEXT).get(name)
        check = (RISK_CHECK if contrib > 0 else SAFE_CHECK).get(name)
        if text and check and name in feature_row.index and not check(float(feature_row[name])):
            text = None
        rows.append({"feature": name, "label": pretty_feature(name), "value": value,
                     "contribution": contrib, "text": text})
    return pd.DataFrame(rows)


def global_importance(explainer, raw_sample):
    sv, _ = explainer.explain(raw_sample)
    imp = sv.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": imp.index, "label": [pretty_feature(n) for n in imp.index],
                         "mean_abs_shap": imp.values})
