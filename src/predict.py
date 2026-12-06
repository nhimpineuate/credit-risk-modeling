"""Load the saved model and score applicants."""
import joblib

from .config import ARTIFACT_PATH
from .data_processing import standardize_input
from .models import assign_tier


def load_bundle(path=ARTIFACT_PATH):
    """Returns {"model": CalibratedModel, "meta": {...}} saved by src/train.py."""
    return joblib.load(path)


def score_dataframe(df, bundle):
    """Score applicant records (UCI column format). Returns the cleaned inputs plus
    default_probability, risk_tier and predicted_default."""
    X = standardize_input(df)
    meta = bundle["meta"]
    p = bundle["model"].predict_proba_pos(X)
    out = X.copy()
    if "ID" in df.columns:
        out.insert(0, "ID", df["ID"].values)
    out["default_probability"] = p.round(4)
    out["risk_tier"] = assign_tier(p, meta["risk_cutoffs"])
    out["predicted_default"] = (p >= meta["threshold"]).astype(int)
    return out
