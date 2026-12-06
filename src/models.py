"""Model zoo, preprocessing pipeline and the calibrated model that gets saved with Joblib."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .data_processing import CAT_COLS
from .feature_engineering import add_features


def numeric_columns(df):
    return [c for c in df.columns if c not in CAT_COLS]


def build_preprocessor():
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
         ("num", StandardScaler(), numeric_columns)],
        verbose_feature_names_out=False,
    )


def make_pipeline(estimator, smote=False):
    """raw applicant data -> engineered features -> encode/scale -> [SMOTE] -> model."""
    steps = [("features", FunctionTransformer(add_features)), ("prep", build_preprocessor())]
    if smote:  # SMOTE is applied only while fitting, never when predicting
        steps.append(("smote", SMOTE(sampling_strategy=0.7, random_state=RANDOM_STATE)))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def build_candidates(pos_weight):
    return {
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Logistic Regression + SMOTE": make_pipeline(
            LogisticRegression(max_iter=2000), smote=True),
        "Decision Tree": make_pipeline(DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE)),
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=20, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)),
        "XGBoost": make_pipeline(XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight, eval_metric="logloss", tree_method="hist", n_jobs=-1,
            random_state=RANDOM_STATE)),
        "LightGBM": make_pipeline(LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=pos_weight,
            verbose=-1, n_jobs=-1, random_state=RANDOM_STATE)),
    }


class CalibratedModel:
    """Fitted pipeline + isotonic calibrator. Class weights/SMOTE inflate raw scores, so the
    calibrator maps them back to honest default probabilities (fitted on validation data)."""

    def __init__(self, pipeline, calibrator, name):
        self.pipeline, self.calibrator, self.name = pipeline, calibrator, name

    def raw_score(self, X):
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba_pos(self, X):
        return np.clip(self.calibrator.predict(self.raw_score(X)), 0.0, 1.0)


def assign_tier(p, cutoffs):
    p = np.asarray(p)
    return np.where(p >= cutoffs["high_min"], "High",
                    np.where(p >= cutoffs["low_max"], "Medium", "Low"))
