"""Train, compare, calibrate and save the credit-risk model.

    python -m src.train                  # uses the file in data/raw/
    python -m src.train --data path.xls  # explicit file
    python -m src.train --demo           # synthetic demo data (testing only)
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression

from .config import ARTIFACT_PATH, DEMO_DIR, MODELS_DIR, REPORTS_DIR, TARGET
from .data_processing import clean_raw, find_raw_file, load_raw, split_data
from .evaluate import (best_f1_threshold, calibration_points, classification_metrics,
                       curve_points, save_report_plots)
from .feature_engineering import ENGINEERED
from .models import CalibratedModel, assign_tier, build_candidates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", help="path to the UCI dataset (.xls/.xlsx/.csv)")
    ap.add_argument("--demo", action="store_true", help="use synthetic demo data")
    args = ap.parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    # 1. Data --------------------------------------------------------------------- #
    if args.demo:
        from .make_demo_data import make_demo_data
        df = clean_raw(make_demo_data())
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        source = "demo (synthetic)"
        print("Using SYNTHETIC demo data. Do not report these numbers.")
    else:
        path = Path(args.data) if args.data else find_raw_file()
        if path is None or not Path(path).exists():
            raise SystemExit("No dataset found. Download 'Default of Credit Card Clients' from "
                             "https://archive.ics.uci.edu/dataset/350 and put the file in data/raw/ "
                             "(or run with --demo for a test run).")
        df = clean_raw(load_raw(path))
        source = Path(path).name
    print(f"Loaded {len(df):,} rows | default rate {df[TARGET].mean():.2%}")

    splits = split_data(df)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = splits["train"], splits["val"], splits["test"]
    print(f"Split -> train {len(X_tr):,} | val {len(X_val):,} | test {len(X_te):,}")

    # 2. Train and compare --------------------------------------------------------- #
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    results, curves, fitted, val_scores = {}, {}, {}, {}
    for name, pipe in build_candidates(pos_weight).items():
        t = time.time()
        pipe.fit(X_tr, y_tr)
        p_val, p_te = pipe.predict_proba(X_val)[:, 1], pipe.predict_proba(X_te)[:, 1]
        thr = best_f1_threshold(y_val, p_val)  # operating point chosen on validation only
        results[name] = {"val": classification_metrics(y_val, p_val, thr),
                         "test": classification_metrics(y_te, p_te, thr)}
        curves[name] = curve_points(y_te, p_te)
        fitted[name], val_scores[name] = pipe, p_val
        m = results[name]["test"]
        print(f"  {name:<28s} ROC-AUC {m['roc_auc']:.4f} | PR-AUC {m['pr_auc']:.4f} | "
              f"F1 {m['f1']:.4f} | {time.time() - t:5.1f}s")

    # 3. Select (validation ROC-AUC), calibrate, evaluate ---------------------------- #
    best = max(results, key=lambda n: results[n]["val"]["roc_auc"])
    print(f"\nBest model on validation ROC-AUC: {best}")
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(val_scores[best], y_val)
    final = CalibratedModel(fitted[best], calibrator, best)

    p_val_cal, p_te_cal = final.predict_proba_pos(X_val), final.predict_proba_pos(X_te)
    thr = best_f1_threshold(y_val, p_val_cal)
    final_metrics = classification_metrics(y_te, p_te_cal, thr)
    base = float(y_tr.mean())
    cutoffs = {"low_max": round(0.7 * base, 2), "high_min": round(1.8 * base, 2)}
    print(f"Final (calibrated) test metrics: ROC-AUC {final_metrics['roc_auc']:.4f} | "
          f"PR-AUC {final_metrics['pr_auc']:.4f} | precision {final_metrics['precision']:.3f} | "
          f"recall {final_metrics['recall']:.3f} | F1 {final_metrics['f1']:.3f}")

    # 4. Save: model, metrics, curves, scored test set ------------------------------- #
    meta = {
        "model_name": best, "data_source": source, "is_demo": bool(args.demo),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": int(len(df)), "default_rate": float(df[TARGET].mean()),
        "split_sizes": {"train": len(X_tr), "val": len(X_val), "test": len(X_te)},
        "threshold": thr, "risk_cutoffs": cutoffs, "engineered_features": ENGINEERED,
    }
    joblib.dump({"model": final, "meta": meta}, ARTIFACT_PATH, compress=3)

    cal_curve = {"calibrated": calibration_points(y_te, p_te_cal),
                 "raw": calibration_points(y_te, final.raw_score(X_te))}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(
        {"meta": meta, "models": results, "final_test": final_metrics}, indent=2))
    (REPORTS_DIR / "curves.json").write_text(json.dumps(
        {"curves": curves, "calibration": cal_curve}))

    scored = X_te.copy()
    scored[TARGET] = y_te.values
    scored["default_probability"] = p_te_cal.round(4)
    scored["risk_tier"] = assign_tier(p_te_cal, cutoffs)
    scored["predicted_default"] = (p_te_cal >= thr).astype(int)
    scored.to_csv(REPORTS_DIR / "scored_test.csv", index=False)

    lines = ["| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |", "|---|---|---|---|---|---|"]
    for n, r in sorted(results.items(), key=lambda kv: -kv[1]["test"]["roc_auc"]):
        m = r["test"]
        lines.append(f"| {n} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['precision']:.4f} | "
                     f"{m['recall']:.4f} | {m['f1']:.4f} |")
    (REPORTS_DIR / "metrics.md").write_text("\n".join(lines) + "\n")
    save_report_plots(curves, y_te, p_te_cal, thr, best, REPORTS_DIR)
    print(f"\nSaved model to {ARTIFACT_PATH.relative_to(ARTIFACT_PATH.parents[1])} "
          f"and reports to reports/")


if __name__ == "__main__":
    main()
