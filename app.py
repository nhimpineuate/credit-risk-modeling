"""Credit Risk Assessment - Streamlit app.   Run with:  streamlit run app.py"""
import hashlib
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ARTIFACT_PATH, REPORTS_DIR, TARGET
from src.data_processing import BILL_COLS, PAY_COLS, PAYAMT_COLS, RAW_FEATURES, standardize_input
from src.explain import ShapExplainer, global_importance, local_factors
from src.models import assign_tier
from src.predict import load_bundle, score_dataframe

st.set_page_config(page_title="Credit Risk Assessment", page_icon="💳", layout="wide")

TIER_COLORS = {"Low": "#2e9e5b", "Medium": "#e0a100", "High": "#d64545"}
PAGES = ["Executive Dashboard", "Applicant Assessment", "Risk Analysis", "Explainability",
         "Batch Prediction"]

if not ARTIFACT_PATH.exists():
    st.error("No trained model found. Train one first:\n\n"
             "`python -m src.train` (real data in `data/raw/`) or `python -m src.train --demo`.")
    st.stop()

_MTIME = ARTIFACT_PATH.stat().st_mtime  # cache keys: retraining refreshes the app automatically


@st.cache_resource
def get_bundle(mtime):
    return load_bundle()


@st.cache_data
def get_reports(mtime):
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    curves = json.loads((REPORTS_DIR / "curves.json").read_text())
    scored = pd.read_csv(REPORTS_DIR / "scored_test.csv")
    return metrics, curves, scored


@st.cache_resource
def get_explainer(mtime):
    bundle = get_bundle(mtime)
    _, _, scored = get_reports(mtime)
    return ShapExplainer(bundle["model"], scored[RAW_FEATURES].sample(
        min(100, len(scored)), random_state=0))


@st.cache_data
def get_global_importance(mtime):
    _, _, scored = get_reports(mtime)
    sample = scored[RAW_FEATURES].sample(min(400, len(scored)), random_state=1)
    return global_importance(get_explainer(mtime), sample)


bundle = get_bundle(_MTIME)
metrics, curves, scored = get_reports(_MTIME)
meta, model = bundle["meta"], bundle["model"]
cutoffs, threshold = meta["risk_cutoffs"], meta["threshold"]


### Streamlit ###
# ------------------------------------------------------------------------------- #
st.sidebar.title("💳 Credit Risk")
page = st.sidebar.radio("Navigate", PAGES, key="page")
st.sidebar.caption(f"Model: **{meta['model_name']}** (calibrated)  \n"
                   f"Data: {meta['data_source']}  \nTrained: {meta['trained_at'][:10]}")
if meta["is_demo"]:
    st.warning("⚠️ This model was trained on **synthetic demo data**. Figures are for testing the "
               "app only. Train on the real UCI dataset (`python -m src.train`) before reporting results.")


def tier_badge(tier):
    return f"<span style='background:{TIER_COLORS[tier]};color:white;padding:4px 14px;" \
           f"border-radius:14px;font-weight:600'>{tier} risk</span>"


# ------------------------------------------------------------------------------- #
def page_dashboard():
    st.title("Executive Dashboard")
    final = metrics["final_test"]
    n_pred = int(scored["predicted_default"].sum())
    c = st.columns(5)
    c[0].metric("Applications scored", f"{len(scored):,}")
    c[1].metric("Predicted defaults", f"{n_pred:,}", f"{n_pred / len(scored):.1%} of applications",
                delta_color="off", delta_arrow="off")
    c[2].metric("Actual default rate", f"{scored[TARGET].mean():.1%}")
    c[3].metric("ROC-AUC", f"{final['roc_auc']:.3f}")
    c[4].metric("PR-AUC", f"{final['pr_auc']:.3f}")
    st.caption("Applications = the held-out test set (15% of the data, never used for training).")

    left, right = st.columns(2)
    tiers = scored["risk_tier"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    fig = px.bar(x=tiers.index, y=tiers.values, color=tiers.index, color_discrete_map=TIER_COLORS,
                 labels={"x": "Risk tier", "y": "Applications"}, title="Risk distribution")
    fig.update_layout(showlegend=False)
    left.plotly_chart(fig, width="stretch")

    rows = [{"Model": n, "ROC-AUC": r["test"]["roc_auc"], "PR-AUC": r["test"]["pr_auc"],
             "Precision": r["test"]["precision"], "Recall": r["test"]["recall"],
             "F1": r["test"]["f1"]} for n, r in metrics["models"].items()]
    table = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    right.subheader("Model comparison (test set)")
    right.dataframe(table.style.format({c: "{:.3f}" for c in table.columns[1:]})
                    .highlight_max(subset=["ROC-AUC", "PR-AUC", "F1"], color="#cfe8d5"),
                    hide_index=True, width="stretch")
    right.caption(f"Selected model: **{meta['model_name']}** (best validation ROC-AUC). "
                  f"Operating threshold {threshold:.2f} (max F1 on validation).")


# ------------------------------------------------------------------------------- #
EXAMPLES = {
    "Typical applicant": dict(LIMIT_BAL=120000, AGE=35, SEX=2, EDUCATION=2, MARRIAGE=2,
                              PAY=[0, 0, 0, 0, 0, 0], BILL=[40000, 38000, 36000, 35000, 33000, 32000],
                              PAYAMT=[2000, 2000, 1800, 1800, 1500, 1500]),
    "Low-risk example": dict(LIMIT_BAL=300000, AGE=42, SEX=1, EDUCATION=1, MARRIAGE=1,
                             PAY=[-1, -1, -1, -1, -1, -1], BILL=[12000, 10000, 9000, 8000, 9000, 7000],
                             PAYAMT=[10000, 9000, 8000, 9000, 7000, 6000]),
    "High-risk example": dict(LIMIT_BAL=50000, AGE=27, SEX=2, EDUCATION=3, MARRIAGE=2,
                              PAY=[3, 3, 2, 2, 2, 2], BILL=[49000, 48000, 47500, 46000, 45000, 44000],
                              PAYAMT=[0, 1500, 0, 1000, 0, 0]),
}
PAY_OPTIONS = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
PAY_LABELS = {-2: "-2 · no use", -1: "-1 · paid full", 0: "0 · revolving",
              **{i: f"{i} · {i}m late" for i in range(1, 9)}}


def page_assessment():
    st.title("Applicant Assessment")
    st.write("Enter the applicant's financial information to estimate the probability of default "
             "in the next month.")
    example = st.selectbox("Start from", list(EXAMPLES), key="example")
    ex = EXAMPLES[example]

    def key(name):  # new example -> new widget keys -> widgets reset to the example's values
        return f"{example}|{name}"

    with st.form("assessment"):
        c = st.columns(5)
        limit = c[0].number_input("Credit limit (NT$)", 10000, 1_000_000, ex["LIMIT_BAL"], 10000,
                                  key=key("limit"))
        age = c[1].number_input("Age", 18, 100, ex["AGE"], key=key("age"))
        sex = c[2].selectbox("Sex", [1, 2], ex["SEX"] - 1, key=key("sex"),
                             format_func={1: "Male", 2: "Female"}.get)
        edu = c[3].selectbox("Education", [1, 2, 3, 4], ex["EDUCATION"] - 1, key=key("edu"),
                             format_func={1: "Graduate school", 2: "University", 3: "High school",
                                          4: "Other"}.get)
        mar = c[4].selectbox("Marital status", [1, 2, 3], ex["MARRIAGE"] - 1, key=key("mar"),
                             format_func={1: "Married", 2: "Single", 3: "Other"}.get)

        st.markdown("**Repayment status** (month 1 = most recent, month 6 = oldest)")
        cols, pay = st.columns(6), []
        for i in range(6):
            pay.append(cols[i].selectbox(f"Month {i + 1}", PAY_OPTIONS, PAY_OPTIONS.index(ex["PAY"][i]),
                                         format_func=PAY_LABELS.get, key=key(f"pay{i}")))
        st.markdown("**Bill statement amounts (NT$)**")
        cols, bill = st.columns(6), []
        for i in range(6):
            bill.append(cols[i].number_input(f"Month {i + 1}", -200000, 1_000_000, ex["BILL"][i],
                                             1000, key=key(f"bill{i}")))
        st.markdown("**Amounts paid (NT$)**")
        cols, paid = st.columns(6), []
        for i in range(6):
            paid.append(cols[i].number_input(f"Month {i + 1}", 0, 1_000_000, ex["PAYAMT"][i], 500,
                                             key=key(f"paid{i}")))
        submitted = st.form_submit_button("Assess default risk", type="primary")

    if not submitted:
        st.info("Fill in the form (or pick an example) and press **Assess default risk**.")
        return

    row = dict(LIMIT_BAL=limit, SEX=sex, EDUCATION=edu, MARRIAGE=mar, AGE=age)
    row.update(dict(zip(PAY_COLS, pay)))
    row.update(dict(zip(BILL_COLS, bill)))
    row.update(dict(zip(PAYAMT_COLS, paid)))
    raw = pd.DataFrame([row])[RAW_FEATURES]
    result = score_dataframe(raw, bundle).iloc[0]
    p, tier = float(result["default_probability"]), result["risk_tier"]
    ref = "CR-" + hashlib.md5(json.dumps(row, sort_keys=True).encode()).hexdigest()[:6].upper()

    st.divider()
    st.subheader(f"Credit Risk Assessment · {ref}")
    left, right = st.columns([1, 1.4])
    with left:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Estimated probability of default"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": TIER_COLORS[tier]},
                   "steps": [{"range": [0, cutoffs["low_max"] * 100], "color": "#e3f4ea"},
                             {"range": [cutoffs["low_max"] * 100, cutoffs["high_min"] * 100],
                              "color": "#fdf1d3"},
                             {"range": [cutoffs["high_min"] * 100, 100], "color": "#fadcdc"}]}))
        fig.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(fig, width="stretch")
        st.markdown(tier_badge(tier), unsafe_allow_html=True)
        st.caption(f"Model flags a default when probability ≥ {threshold:.0%}: "
                   f"**{'flagged' if result['predicted_default'] else 'not flagged'}**.")
    with right:
        sv, Xf = get_explainer(_MTIME).explain(standardize_input(raw))
        factors = local_factors(sv.iloc[0], Xf.iloc[0], top=8)
        up = factors[(factors["contribution"] > 0) & factors["text"].notna()].head(3)
        down = factors[(factors["contribution"] < 0) & factors["text"].notna()].head(2)
        st.markdown("**Main contributing factors**")
        for t in up["text"]:
            st.markdown(f"- 🔺 {t}")
        for t in down["text"]:
            st.markdown(f"- 🟢 {t}")
        if up.empty and down.empty:
            st.markdown("- No single dominant factor.")
        fig = px.bar(factors.iloc[::-1], x="contribution", y="label", orientation="h",
                     color=factors.iloc[::-1]["contribution"] > 0,
                     color_discrete_map={True: TIER_COLORS["High"], False: TIER_COLORS["Low"]},
                     labels={"contribution": "SHAP contribution to risk score", "label": ""})
        fig.update_layout(showlegend=False, height=330, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    st.caption("Illustrative decision support only, not an actual lending decision.")


# ------------------------------------------------------------------------------- #
def page_risk():
    st.title("Risk Analysis")
    df = scored.copy()
    c = st.columns(3)
    tiers = df["risk_tier"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    for col, t in zip(c, tiers.index):
        col.metric(f"{t} risk", f"{int(tiers[t]):,}", f"{tiers[t] / len(df):.1%} of borrowers",
                   delta_color="off", delta_arrow="off")
    st.caption(f"Tiers by predicted probability: Low < {cutoffs['low_max']:.0%}, "
               f"Medium {cutoffs['low_max']:.0%}-{cutoffs['high_min']:.0%}, "
               f"High ≥ {cutoffs['high_min']:.0%}.")

    a, b = st.columns(2)
    actual = (df.groupby("risk_tier")[TARGET].mean().reindex(["Low", "Medium", "High"]) * 100)
    fig = px.bar(x=actual.index, y=actual.values, color=actual.index, color_discrete_map=TIER_COLORS,
                 labels={"x": "Risk tier", "y": "Actual default rate (%)"},
                 title="Do tiers separate real defaulters? (actual default rate per tier)")
    fig.update_layout(showlegend=False)
    a.plotly_chart(fig, width="stretch")
    fig = px.histogram(df, x="default_probability", color=df[TARGET].map({0: "Repaid", 1: "Defaulted"}),
                       nbins=40, barmode="overlay", opacity=0.65,
                       labels={"default_probability": "Predicted probability of default", "color": ""},
                       title="Predicted probability by actual outcome")
    b.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    df["Age band"] = pd.cut(df["AGE"], [17, 25, 35, 45, 55, 100], labels=["<=25", "26-35", "36-45",
                                                                         "46-55", "56+"])
    by_age = df.groupby("Age band", observed=True)["default_probability"].mean() * 100
    fig = px.bar(x=by_age.index.astype(str), y=by_age.values,
                 labels={"x": "Age band", "y": "Mean predicted default risk (%)"},
                 title="Average predicted risk by age band")
    a.plotly_chart(fig, width="stretch")
    df["Limit band"] = pd.qcut(df["LIMIT_BAL"], 5, duplicates="drop")
    by_lim = df.groupby("Limit band", observed=True)["default_probability"].mean() * 100
    fig = px.bar(x=[f"{int(i.left / 1000)}k-{int(i.right / 1000)}k" for i in by_lim.index],
                 y=by_lim.values, labels={"x": "Credit limit band (NT$)",
                                          "y": "Mean predicted default risk (%)"},
                 title="Average predicted risk by credit limit")
    b.plotly_chart(fig, width="stretch")

    cal = curves["calibration"]
    fig = go.Figure()
    fig.add_scatter(x=cal["raw"]["predicted"], y=cal["raw"]["observed"], mode="lines+markers",
                    name="Before calibration")
    fig.add_scatter(x=cal["calibrated"]["predicted"], y=cal["calibrated"]["observed"],
                    mode="lines+markers", name="After calibration")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"),
                    name="Perfect")
    fig.update_layout(title="Calibration: predicted vs observed default frequency",
                      xaxis_title="Predicted probability", yaxis_title="Observed frequency")
    st.plotly_chart(fig, width="stretch")
    st.caption("Class weights and SMOTE inflate raw scores, so the saved model is calibrated "
               "to produce realistic probabilities.")


# ------------------------------------------------------------------------------- #
def page_explain():
    st.title("Explainability")
    st.write("SHAP values show how much each feature pushed the model's risk score up (red) or "
             "down (green).")
    imp = get_global_importance(_MTIME).head(15).iloc[::-1]
    fig = px.bar(imp, x="mean_abs_shap", y="label", orientation="h",
                 labels={"mean_abs_shap": "Mean |SHAP value|", "label": ""},
                 title="Global feature importance (what drives risk overall)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Why was this applicant scored this way?")
    tier_filter = st.selectbox("Filter applicants by tier", ["All", "High", "Medium", "Low"])
    pool = scored if tier_filter == "All" else scored[scored["risk_tier"] == tier_filter]
    idx = st.number_input(f"Applicant # (0-{len(pool) - 1})", 0, max(len(pool) - 1, 0), 0)
    rec = pool.iloc[[int(idx)]]
    sv, Xf = get_explainer(_MTIME).explain(rec[RAW_FEATURES])
    factors = local_factors(sv.iloc[0], Xf.iloc[0], top=10)
    c = st.columns(3)
    c[0].metric("Predicted default probability", f"{rec['default_probability'].iloc[0]:.1%}")
    c[1].metric("Risk tier", rec["risk_tier"].iloc[0])
    c[2].metric("Actual outcome", "Defaulted" if rec[TARGET].iloc[0] == 1 else "Repaid")
    fig = px.bar(factors.iloc[::-1], x="contribution", y="label", orientation="h",
                 color=factors.iloc[::-1]["contribution"] > 0,
                 color_discrete_map={True: TIER_COLORS["High"], False: TIER_COLORS["Low"]},
                 hover_data={"value": True, "contribution": ":.3f"},
                 labels={"contribution": "SHAP contribution", "label": ""})
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(factors[["label", "value", "contribution"]].rename(
        columns={"label": "Feature", "value": "Applicant's value", "contribution": "Effect on risk"}),
        hide_index=True, width="stretch")


# ------------------------------------------------------------------------------- #
def page_batch():
    st.title("Batch Prediction")
    st.write("Upload a CSV of applicants in the UCI column format "
             f"(`{', '.join(RAW_FEATURES[:5])}, PAY_1…PAY_6, BILL_AMT1…6, PAY_AMT1…6`). "
             "`PAY_0` is accepted as `PAY_1`; an optional `ID` column is kept.")
    st.download_button("Download a sample input file",
                       scored[RAW_FEATURES].head(50).to_csv(index=False), "sample_applicants.csv",
                       "text/csv")
    up = st.file_uploader("Applicants CSV", type=["csv"])
    if up is None:
        return
    try:
        raw = pd.read_csv(up)
        if len(raw) > 200_000:
            st.error("Please upload at most 200,000 rows.")
            return
        out = score_dataframe(raw, bundle)
    except Exception as e:  # shows a readable message instead of a stack trace
        st.error(f"Could not score this file: {e}")
        return
    st.success(f"Scored {len(out):,} applicants.")
    c = st.columns(4)
    c[0].metric("Predicted defaults", f"{int(out['predicted_default'].sum()):,}")
    for col, t in zip(c[1:], ["High", "Medium", "Low"]):
        col.metric(f"{t} risk", f"{int((out['risk_tier'] == t).sum()):,}")
    st.dataframe(out.sort_values("default_probability", ascending=False).head(1000),
                 hide_index=True, width="stretch")
    st.download_button("Download predictions (CSV)", out.to_csv(index=False),
                       "credit_risk_predictions.csv", "text/csv", type="primary")


{"Executive Dashboard": page_dashboard, "Applicant Assessment": page_assessment,
 "Risk Analysis": page_risk, "Explainability": page_explain, "Batch Prediction": page_batch}[page]()
