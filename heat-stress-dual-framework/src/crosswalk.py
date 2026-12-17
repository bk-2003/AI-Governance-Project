"""Dual-framework crosswalk: NIST AI RMF (+ Privacy Framework ID.IM-P) and EU AI Act.

Reads the governance evidence exported by the two pipeline runs (one mapped to NIST, one to
the EU AI Act; the data, models and results are identical) and joins them into one view:

  outputs/crosswalk_data_checks.csv    each data governance check with its NIST and EU reference
  outputs/crosswalk_risk_register.csv  each model risk (M01-M14) with its NIST and EU reference
  outputs/crosswalk_evidence.csv       each evidence file with the NIST and EU requirements it supports
  outputs/coverage_summary.json        coverage per framework, overlap, and audit-chain checks

Usage:
  python src/crosswalk.py --nist data/bundles/nist_ai_rmf_bundle.json --eu data/bundles/eu_ai_act_bundle.json
"""
import argparse, hashlib, io, json, os
import pandas as pd


def load_bundle(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evidence_csv(bundle, name):
    item = bundle["evidence"][name]
    text = item["text"]
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != item["sha256"]:
        raise ValueError(f"{name}: text does not match its recorded SHA-256")
    return pd.read_csv(io.StringIO(text))


def verify_chain(bundle):
    """Recompute the hash chain: each hash is SHA-256 of (previous hash + sorted JSON of the entry)."""
    prev = "0" * 64
    for i, e in enumerate(bundle["audit_log"]["entries"]):
        rec = json.loads(e["canon"])
        if rec.get("prev_hash") != prev:
            return False, i
        if hashlib.sha256((prev + e["canon"]).encode("utf-8")).hexdigest() != e["hash"]:
            return False, i
        prev = e["hash"]
    return True, len(bundle["audit_log"]["entries"])


def split_files(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nist", default="data/bundles/nist_ai_rmf_bundle.json")
    ap.add_argument("--eu", default="data/bundles/eu_ai_act_bundle.json")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    N, E = load_bundle(a.nist), load_bundle(a.eu)

    # 1. data governance checks: same 12 checks, two mappings
    dn = evidence_csv(N, "governance/data_governance_checks.csv")
    de = evidence_csv(E, "governance/data_governance_checks.csv")
    if list(dn.check) != list(de.check) or list(dn.result) != list(de.result):
        raise ValueError("the two runs disagree on the data checks")
    checks = dn[["check", "result", "detail", "NIST"]].assign(EU_AI_Act=de["EU_AI_Act"].values)
    # same wording as the updated notebook writes
    checks["detail"] = checks.detail.str.replace("; privacy controls apply later to recipients, logs and agent messages", "", regex=False)
    checks.to_csv(f"{a.out}/crosswalk_data_checks.csv", index=False)

    # 2. model risk register: same 14 risks, two mappings
    rn = evidence_csv(N, "governance/model_risk_register.csv")
    re_ = evidence_csv(E, "governance/model_risk_register.csv")
    if list(rn.id) != list(re_.id) or list(rn.status) != list(re_.status):
        raise ValueError("the two runs disagree on the risk register")
    risks = rn[["id", "risk", "NIST"]].assign(EU_AI_Act=re_["EU_AI_Act"].values)
    risks = risks.join(rn[["control", "evidence", "status"]])
    risks["status"] = risks.status.str.replace(r"\s*\(training of approvers.*\)", "", regex=True)
    risks.to_csv(f"{a.out}/crosswalk_risk_register.csv", index=False)

    # 3. traceability matrices joined on the evidence files they cite
    tn = evidence_csv(N, "governance/traceability_matrix.csv")
    te = evidence_csv(E, "governance/traceability_matrix.csv")
    rows = {}
    for fw, tm in (("NIST", tn), ("EU", te)):
        for _, r in tm.iterrows():
            for f in split_files(r.evidence):
                rows.setdefault(f, {"NIST": [], "EU": []})[fw].append(str(r.reference))
    ev = pd.DataFrame([{"evidence_file": f, "NIST_requirements": "; ".join(v["NIST"]),
                        "EU_AI_Act_requirements": "; ".join(v["EU"]),
                        "used_by": "both" if v["NIST"] and v["EU"] else ("NIST only" if v["NIST"] else "EU only")}
                       for f, v in sorted(rows.items())])
    ev.to_csv(f"{a.out}/crosswalk_evidence.csv", index=False)

    # 4. coverage and overlap
    ok_n, n_n = verify_chain(N)
    ok_e, n_e = verify_chain(E)
    def cov(tm):
        present = tm.evidence_present.astype(str).str.lower().eq("true")
        return {"requirements_traced": int(len(tm)), "with_evidence": int(present.sum()),
                "coverage_pct": round(100 * present.mean(), 1)}
    summary = {
        "NIST_AI_RMF_and_Privacy_Framework": {**cov(tn), "ai_rmf_rows": int((tn.framework == "NIST").sum()),
                                              "privacy_framework_rows": int((tn.framework != "NIST").sum())},
        "EU_AI_Act": cov(te),
        "evidence_files": {"total": int(len(ev)), "shared_by_both": int((ev.used_by == "both").sum()),
                           "NIST_only": int((ev.used_by == "NIST only").sum()),
                           "EU_only": int((ev.used_by == "EU only").sum())},
        "data_checks": {"total": int(len(checks)), "mapped_to_both": int((checks.NIST.notna() & checks.EU_AI_Act.notna()).sum()),
                        "pass": int((checks.result == "PASS").sum()), "accepted": int((checks.result == "ACCEPTED").sum())},
        "risk_register": {"total": int(len(risks)), "mapped_to_both": int((risks.NIST.notna() & risks.EU_AI_Act.notna()).sum()),
                          "by_status": risks.status.value_counts().to_dict()},
        "audit_chain": {"NIST_run": {"entries": n_n, "intact": ok_n}, "EU_run": {"entries": n_e, "intact": ok_e}},
        "note": "Evidence present shows that a control produced its file; it does not show the control works.",
    }
    with open(f"{a.out}/coverage_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
