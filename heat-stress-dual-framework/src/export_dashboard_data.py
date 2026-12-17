"""Write the tidy CSV files the dashboard reads, from the two exported runs and the crosswalk outputs.

Usage:
  python src/crosswalk.py
  python src/export_dashboard_data.py --nist data/bundles/nist_ai_rmf_bundle.json --out dashboard/data
"""
import argparse, io, json, os
import pandas as pd

MODEL_NAMES = {"persistence": "Persistence", "track1_ridge": "Track 1 Ridge", "track1_q90": "Track 1 high estimate",
               "ecmwf_raw": "Raw ECMWF", "mos_ridge": "Track 2 Ridge", "mos_q90": "Track 2 high estimate",
               "climatology": "Climatology", "damped_persistence": "Damped persistence", "lstm": "LSTM",
               "random_forest": "Random Forest", "ridge": "Ridge", "xgboost": "XGBoost"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nist", default="data/bundles/nist_ai_rmf_bundle.json")
    ap.add_argument("--crosswalk", default="outputs")
    ap.add_argument("--out", default="dashboard/data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    B = json.load(open(a.nist, encoding="utf-8"))
    ev = lambda name: B["evidence"][name]["text"]
    csv = lambda name: pd.read_csv(io.StringIO(ev(name)))
    w = lambda df, name: df.to_csv(f"{a.out}/{name}", index=False)

    # forecast skill at lead 1, test 2024-2025 (one row per method)
    s = csv("results/eval_summary.csv")
    s = s[s.model != "ECMWF + v2 maps"]
    w(s.rename(columns={"tmax RMSE (C)": "tmax_rmse", "tmax MAE (C)": "tmax_mae", "tmax R2": "tmax_r2", "tmax bias (C)": "tmax_bias",
                        "hot-day RMSE (C)": "hotday_rmse", "weighted kappa (4 levels)": "kappa"})
       .drop(columns=["alert TP/FN/FP"]).round(3), "skill_lead1.csv")

    # heat-alert days (>= 40 C) caught and false alarms by lead, pooled 2024-2025
    p = csv("results/pmd_scores_track2_pooled.csv")
    p["model"] = p.model.str.replace(" trigger", "", regex=False)
    p = p[(p.event == ">= alert") & p.model.isin(["persistence", "track1_ridge", "ecmwf_raw", "mos_ridge", "mos_q90"])].copy()
    p["method"] = p.model.map(MODEL_NAMES)
    w(p[["method", "lead", "events", "hits", "misses", "false_alarms", "POD", "FAR", "CSI"]].round(3), "alert_days_by_lead.csv")

    # probability of a heat day: AUC and Brier skill by lead
    w(csv("results/eval_probabilistic_metrics.csv").round(3), "heatday_probability_by_lead.csv")

    # 10-90 % range coverage by lead (target 0.80)
    w(csv("results/coverage_track2.csv").round(3), "range_coverage_by_lead.csv")

    # LSTM comparison on test 2022-2025: tmax MAE by lead, and heat days caught at lead 1
    ls = csv("results/lstm_comparison_scores (leads 1,3,7,14).csv")
    ls = ls[ls.period.str.startswith("test") & (ls.variable == "tmax")].copy()
    ls["method"] = ls.model.map(MODEL_NAMES)
    w(ls[["method", "lead", "MAE", "RMSE", "R2"]].round(3), "lstm_tmax_by_lead.csv")
    le = csv("results/lstm_comparison_events.csv")
    le = le[le.period.str.startswith("test") & (le.lead == 1) & (le.model != "climatology")].copy()
    le["method"] = le.model.map(MODEL_NAMES)
    w(le[["method", "events", "hits", "misses", "false_alarms"]], "lstm_alert_days_lead1.csv")

    # bias correction on the unseen test years 2019-2025
    br = json.loads(ev("station_bias_report.json"))
    be = pd.DataFrame(br["evaluation"])
    be = be[be.period.str.startswith("TEST")].drop(columns="period")
    w(be, "bias_correction_test.csv")

    # latest saved 14-day outlook (run of 8 Dec 2026)
    o = pd.read_csv(io.StringIO(B["sample_forecast"]["outlook_csv"]))
    w(o[["date", "lead", "tmax", "tmax_low", "tmax_high", "tmin", "hi_max", "status", "pmd_level_high_estimate", "nws_category"]], "outlook_20261208.csv")

    # monitors run on that outlook
    mc = [k for k in B["evidence"] if k.startswith("governance/monitoring_check_")]
    w(pd.DataFrame(json.loads(ev(sorted(mc)[-1]))), "monitor_results.csv")
    mp = csv("governance/monitoring_plan.csv")
    mp["what is checked"] = mp["what is checked"].str.replace("thesis record", "frozen record", regex=False)
    mp["how often"] = mp["how often"].str.replace(" (Thesis 2)", "", regex=False)
    w(mp, "monitoring_plan.csv")

    # governance crosswalk (from src/crosswalk.py)
    for f in ["crosswalk_data_checks.csv", "crosswalk_risk_register.csv", "crosswalk_evidence.csv"]:
        w(pd.read_csv(f"{a.crosswalk}/{f}"), f)
    cs = json.load(open(f"{a.crosswalk}/coverage_summary.json"))
    n, e = cs["NIST_AI_RMF_and_Privacy_Framework"], cs["EU_AI_Act"]
    w(pd.DataFrame([{"framework": "NIST AI RMF + Privacy Framework", "requirements": n["requirements_traced"], "with_evidence": n["with_evidence"]},
                    {"framework": "EU AI Act", "requirements": e["requirements_traced"], "with_evidence": e["with_evidence"]}]),
      "framework_coverage.csv")
    w(pd.DataFrame([{"run": k.replace("_run", ""), "entries": v["entries"], "intact": v["intact"]} for k, v in cs["audit_chain"].items()]),
      "audit_chain.csv")
    print("written:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
