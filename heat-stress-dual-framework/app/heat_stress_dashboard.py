"""Live dashboard (Streamlit) - AI Risk & Governance project - 25K-8027 and 25K-8016
Karachi heat-stress early warning: forecast, data governance, model governance, human oversight and audit,
with every control mapped to both the NIST AI RMF and the EU AI Act. Computed live from the project's own
files (the folder HeatStress_DualFramework_Governance.ipynb writes to).

Run:  streamlit run heat_stress_dashboard.py -- --project /content/drive/MyDrive/heat-stress-thesis
"""
import argparse, copy, datetime as dt, glob, hashlib, html, io, json, os, re, sys

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.linear_model import Ridge

# ------------------------------------------------------------------ configuration
CFG = dict(roll="25K-8027 and 25K-8016", fw_name="NIST AI RMF + EU AI Act",
           fw_long="NIST AI RMF 1.0 (GOVERN, MAP, MEASURE, MANAGE) with the NIST Privacy Framework for personal data, and the EU AI Act (Regulation (EU) 2024/1689) used as a voluntary reference standard",
           own_cols=["NIST", "EU_AI_Act"], supervisor="Dr. Muhammad Farrukh Shahid",
           integrity_ref="NIST MEASURE 2.7 / EU AI Act Art. 15(5) (risk M09)", fault_ref="NIST MEASURE 2.13 / EU AI Act Art. 15(4)",
           pii_ref="NIST Privacy Framework ID.IM-P / EU AI Act Art. 10(5)", chain_ref="NIST MEASURE 2.7 and GOVERN 1.5 / EU AI Act Art. 12")
LAT, LON, TZ = 24.86, 67.01, "Asia/Karachi"
PMD = {"alert": 40.0, "warning": 42.0, "emergency_tmin": 30.0, "emergency_days": 2}
PMD_NAMES = {0: "none", 1: "alert", 2: "warning", 3: "emergency"}
RECIPIENTS_DEFAULT = ["Hospitals", "Ambulance services", "Schools", "KWSC (water board)", "K-Electric", "NDMA / PDMA Sindh / KMC"]
V1_FILE = "karachi_era5land_2000_2025_v1.csv"
V2_FILE = "karachi_era5land_2000_2025_v2_biascorrected.csv"
KNOWN_SHA_V2 = "fb0a661f779ab196900af33d184e8d936ccef8aeec9b52fa15ff370f9d562e81"
LIVE_URL = "https://api.open-meteo.com/v1/forecast"
GOV, RES, MOD = "../governance", "../results", "../models"
VARS3 = ["tmax", "tmin", "hi_max"]

ap = argparse.ArgumentParser()
ap.add_argument("--project", default=os.environ.get("HEAT_PROJECT", "/content/drive/MyDrive/heat-stress-thesis"))
ARGS, _ = ap.parse_known_args()
st.set_page_config(page_title="Heat-stress early warning · NIST + EU AI Act", layout="wide")
if not os.path.isdir(os.path.join(ARGS.project, "data")):
    st.error(f"Project folder not found: {ARGS.project}. Start the app with  -- --project <path to heat-stress-thesis>.")
    st.stop()
os.chdir(os.path.join(ARGS.project, "data"))

# ------------------------------------------------------------------ the notebook's toolbox (Part 0), unchanged
def sha256(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()
def sha256_text(s): return hashlib.sha256(s.encode("utf-8")).hexdigest()
def rh_from(t, td): return np.clip(100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * t / (243.04 + t)), 0, 100)
def heat_index_c(t_c, rh):
    t = np.asarray(t_c) * 9 / 5 + 32; rh = np.asarray(rh)
    simple = 0.5 * (t + 61 + (t - 68) * 1.2 + rh * 0.094)
    hi = (-42.379 + 2.04901523*t + 10.14333127*rh - 0.22475541*t*rh - 6.83783e-3*t**2
          - 5.481717e-2*rh**2 + 1.22874e-3*t**2*rh + 8.5282e-4*t*rh**2 - 1.99e-6*t**2*rh**2)
    hi = np.where((rh < 13) & (t >= 80) & (t <= 112), hi - ((13 - rh) / 4) * np.sqrt(np.clip((17 - abs(t - 95)) / 17, 0, None)), hi)
    hi = np.where((rh > 85) & (t >= 80) & (t <= 87), hi + ((rh - 85) / 10) * ((87 - t) / 5), hi)
    hi = np.where((simple + t) / 2 < 80, simple, hi)
    return (hi - 32) * 5 / 9
def nws_category(hi):
    return pd.cut(pd.Series(hi), [-np.inf, 26.7, 32.2, 39.4, 51.1, np.inf],
                  labels=["none", "caution", "extreme caution", "danger", "extreme danger"]).astype(str).values
def pmd_level_series(tmax, tmin):
    lvl = pd.Series(0, index=tmax.index)
    lvl[tmax >= PMD["alert"]] = 1; lvl[tmax >= PMD["warning"]] = 2
    hot = (tmax >= PMD["warning"]) & (tmin > PMD["emergency_tmin"])
    run = hot.groupby((hot != hot.shift()).cumsum()).transform("sum")
    lvl[hot & (run >= PMD["emergency_days"])] = 3
    return lvl
def doy_of(idx):
    idx = pd.DatetimeIndex(idx); d = idx.dayofyear.values.copy()
    d[idx.is_leap_year & (idx.month > 2)] -= 1
    return d
BLOCK = np.array(["night"] * 6 + ["morning"] * 5 + ["afternoon"] * 6 + ["evening"] * 7)
def apply_qm(values, keys, maps):
    values = np.asarray(values, dtype=float); keys = np.asarray(keys).astype(str); out = values.copy()
    for kk in np.unique(keys):
        if kk not in maps: continue
        sel = keys == kk; mq, oq = np.array(maps[kk]["model_q"]), np.array(maps[kk]["obs_q"]); v = values[sel]
        y = np.interp(v, mq, oq)
        y = np.where(v < mq[0], v + (oq[0] - mq[0]), y); y = np.where(v > mq[-1], v + (oq[-1] - mq[-1]), y)
        out[sel] = y
    return out
hour_key = lambda idx: np.char.add(np.char.add(idx.month.astype(str).values.astype(str), "|"), BLOCK[idx.hour])
month_key = lambda idx: idx.month.astype(str).values.astype(str)
def ec_qm(f, maps):
    f = f.dropna(subset=["temperature_2m", "dew_point_2m"]).copy()
    f["temperature_2m"] = apply_qm(f.temperature_2m.values, hour_key(f.index), maps["t_hourly"])
    f["dew_point_2m"] = apply_qm(f.dew_point_2m.values, month_key(f.index), maps["td_hourly"])
    day = f.index.normalize(); gt = f.temperature_2m.groupby(day)
    dmax = gt.max(); target = apply_qm(dmax.values, month_key(dmax.index), maps["tmax_daily"])
    delta = pd.Series(target - dmax.values, index=dmax.index).reindex(day).values
    tmin, tmax = gt.transform("min").values, gt.transform("max").values
    w = np.clip(np.where(tmax > tmin, (f.temperature_2m.values - tmin) / np.where(tmax > tmin, tmax - tmin, 1), 0), 0, 1)
    f["temperature_2m"] = f.temperature_2m.values + w * delta
    f["dew_point_2m"] = np.minimum(f.dew_point_2m, f.temperature_2m)
    f["relative_humidity_2m"] = rh_from(f.temperature_2m, f.dew_point_2m)
    return f
def ec_lead_frame(H, k, ec_vars):
    suf = "" if k == 0 else f"_previous_day{k}"
    f = pd.DataFrame({v: H[f"{v}{suf}"] for v in ec_vars if f"{v}{suf}" in H}, index=H.index)
    if "relative_humidity_2m" not in f:
        f["relative_humidity_2m"] = rh_from(f.temperature_2m, f.dew_point_2m)
    if "dew_point_2m" not in f:
        a, b = 17.625, 243.04; g = np.log(f.relative_humidity_2m.clip(1) / 100) + a * f.temperature_2m / (b + f.temperature_2m)
        f["dew_point_2m"] = b * g / (a - g)
    return f
def ec_daily(f):
    f = f.dropna(subset=["temperature_2m", "relative_humidity_2m"]).copy()
    f["hi"] = heat_index_c(f.temperature_2m, f.relative_humidity_2m)
    g = f.resample("D")
    d = pd.DataFrame({"tmax": g.temperature_2m.max(), "tmin": g.temperature_2m.min(), "hi_max": g.hi.max(), "n": g.temperature_2m.count()})
    aft = f[f.index.hour.isin(range(11, 17))]
    if "wind_speed_10m" in f:
        d["wspd_aft"] = aft.wind_speed_10m.resample("D").mean()
        rad = np.radians(aft.wind_direction_10m)
        d["wdir_sin"] = np.sin(rad).resample("D").mean(); d["wdir_cos"] = np.cos(rad).resample("D").mean()
    if "cloud_cover" in f:
        d["cloud_aft"] = aft.cloud_cover.resample("D").mean()
    return d[d.n >= 20].drop(columns="n")
RIDGE_ALPHA = 10.0
class MOS:
    """Corrected = ECMWF + predicted error (Ridge on standardised inputs). Same class as in the notebook."""
    def __init__(self, kind, v): self.kind, self.v = kind, v
    def fit(self, X, y):
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        self.m = Ridge(alpha=RIDGE_ALPHA).fit((X - self.mu) / self.sd, y - X[f"ec_{self.v}"].values); return self
    def predict(self, X):
        Z = (X - self.mu) / self.sd if self.kind == "ridge" else X
        return X[f"ec_{self.v}"].values + self.m.predict(Z)
sys.modules["__main__"].MOS = MOS     # the saved model was pickled from the notebook's __main__

# ------------------------------------------------------------------ project files
def read_text(p):
    try: return open(p, encoding="utf-8", errors="replace").read()
    except Exception: return None
def read_json(p):
    try: return json.load(open(p))
    except Exception: return None
def read_csv(p):
    try: return pd.read_csv(p)
    except Exception: return None

@st.cache_resource(show_spinner="Loading the project files...")
def load_project(project):
    import joblib
    P = {}
    T2R = read_json(f"{RES}/modelling_report_track2_v1.json") or {}
    P["ec_model"] = T2R.get("data_availability", {}).get("model", "ecmwf_ifs025")
    P["ec_vars"] = T2R.get("data_availability", {}).get("variables", ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "wind_speed_10m", "wind_direction_10m", "cloud_cover"])
    P["model_file"] = f"{MOD}/track2_mos_final.joblib"
    P["model_sha"] = sha256(P["model_file"])
    reg = read_csv(f"{GOV}/artifact_registry.csv")
    rec = None
    if reg is not None:
        r = reg[reg.file.astype(str).str.endswith("track2_mos_final.joblib")]
        rec = r.sha256.iloc[0] if len(r) else None
    P["model_registered"] = rec or T2R.get("outputs", {}).get("../models/track2_mos_final.joblib")
    T2M = joblib.load(P["model_file"])
    P["models"] = T2M["models"]; P["inputs"] = list(T2M["inputs"]); P["leads"] = sorted({k for (_, k) in T2M["models"]})
    P["qm"] = json.load(open("qm_maps_v2.json"))["maps"]; P["qm_sha"] = sha256("qm_maps_v2.json")
    cj = json.load(open("climatology_train_v1.json")); P["clim_sha"] = sha256("climatology_train_v1.json")
    P["clim"] = {v: pd.Series({int(k): x for k, x in cj[v]["mean"].items()}).sort_index() for v in VARS3}
    # archived lead-1 ranges per month (monitor "inside training experience", notebook Part 11.2)
    files = [f for f in sorted(glob.glob("raw_ecmwf_previous_runs/*.json")) if not f.endswith("manifest.json")]
    P["train_range"] = {}
    if files:
        H = pd.concat([pd.DataFrame(json.load(open(f))["hourly"]) for f in files]); H["time"] = pd.to_datetime(H.time); H = H.set_index("time")
        arch = ec_daily(ec_lead_frame(H, 1, P["ec_vars"])).tmax
        P["train_range"] = {m: (arch[arch.index.month == m].min(), arch[arch.index.month == m].max()) for m in range(1, 13) if (arch.index.month == m).any()}
    # reference data: hourly v2 -> daily view (for the integrity test), and file fingerprints
    v2 = pd.read_csv(V2_FILE, parse_dates=["time"]).set_index("time")
    v2["hi"] = heat_index_c(v2.temperature_2m, v2.relative_humidity_2m)
    g = v2.resample("D")
    daily = pd.DataFrame({"tmax": g.temperature_2m.max(), "tmin": g.temperature_2m.min(), "tmean": g.temperature_2m.mean(),
                          "td_mean": g.dew_point_2m.mean(), "rh_mean": g.relative_humidity_2m.mean(), "hi_max": g.hi.max(),
                          "hours": g.temperature_2m.count()}).round(2)
    daily.index.name = "date"; daily.index = daily.index.strftime("%Y-%m-%d")
    P["daily_v2"] = daily; P["daily_v2_sha"] = sha256_text(daily.to_csv(lineterminator="\n"))
    meta = read_json("karachi_era5land_v1_metadata.json") or {}
    P["fp"] = [("v1 hourly data (frozen)", meta.get("sha256"), sha256(V1_FILE) if os.path.exists(V1_FILE) else None),
               ("v2 corrected hourly data", _reg_sha(reg, V2_FILE) or KNOWN_SHA_V2, sha256(V2_FILE)),
               ("Quantile-mapping maps (v2)", _reg_sha(reg, "qm_maps_v2.json"), P["qm_sha"]),
               ("Climate normals 2000–2018", _reg_sha(reg, "climatology_train_v1.json"), P["clim_sha"]),
               ("Track 2 model", P["model_registered"], P["model_sha"])]
    # saved forecasts with the outlook the notebook produced from them
    pairs = [(l, l.replace("karachi_forecast_live_", "karachi_outlook_track2_")) for l in sorted(glob.glob("karachi_forecast_live_*.csv"))]
    P["pairs"] = [p for p in pairs if os.path.exists(p[1])]
    # inventory of every project file
    inv = []
    for root in [".", GOV, RES, MOD]:
        for p in sorted(glob.glob(f"{root}/*")):
            if os.path.isfile(p):
                inv.append({"path": os.path.normpath(os.path.join("data", p)), "bytes": os.path.getsize(p), "sha256": sha256(p)})
    P["inventory"] = pd.DataFrame(inv)
    return P

def _reg_sha(reg, name):
    if reg is None: return None
    r = reg[reg.file.astype(str).str.endswith(name)]
    return r.sha256.iloc[0] if len(r) else None

P = load_project(ARGS.project)

# ------------------------------------------------------------------ session state
S = st.session_state
def init():
    if "init" in S: return
    S.init = True; S.edits = {}; S.fault = None; S.note = ""; S.coef_delta = 0.0; S.ref_edit = None
    S.session_log = []; S.chain_tamper = False; S.decisions = {}; S.approver = "Reviewer"; S.viewed = set()
    S.flags_reviewed = set(); S.replay = True; S.done = set(); S.notice = None; S.editor_v = 0
    S.source = "saved"; S.live_csv = None; S.live_name = None
    S.pair = P["pairs"][-1] if P["pairs"] else None
init()

# ------------------------------------------------------------------ audit log (same hash chain as the notebook's audit())
AUDIT = f"{GOV}/audit_log.jsonl"
def read_chain():
    out = []
    if os.path.exists(AUDIT):
        for line in open(AUDIT):
            if line.strip(): out.append(json.loads(line))
    return out
def chain_entries():
    base = read_chain()
    if S.chain_tamper and len(base) > 5:
        base = copy.deepcopy(base); base[5]["payload"] = {**(base[5].get("payload") or {}), "edited_after_logging": True}
    return base + S.session_log
def verify(entries):
    prev = "0" * 64
    for i, e in enumerate(entries):
        e2 = {k: v for k, v in e.items() if k != "hash"}
        h = hashlib.sha256((prev + json.dumps(e2, sort_keys=True, default=str)).encode()).hexdigest()
        if e2.get("prev_hash") != prev or h != e["hash"]: return False, i, h, e["hash"]
        prev = e["hash"]
    return True, len(entries), None, None
def audit(event, payload):
    entries = read_chain() + S.session_log
    prev = entries[-1]["hash"] if entries else "0" * 64
    e = {"time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "event": event, "payload": payload, "prev_hash": prev}
    e["hash"] = hashlib.sha256((prev + json.dumps(e, sort_keys=True, default=str)).encode()).hexdigest()
    S.session_log.append(e); return len(entries) + 1, e["hash"]

# ------------------------------------------------------------------ forecast input
def load_hours(csv_text):
    H = pd.read_csv(io.StringIO(csv_text)); H["time"] = pd.to_datetime(H.time); return H.set_index("time")
def current_source():
    if S.source == "live" and S.live_csv: return S.live_csv, S.live_name
    if S.source == "upload" and S.live_csv: return S.live_csv, S.live_name
    if S.pair: return open(S.pair[0]).read(), S.pair[0]
    return None, None
def issue_of(name, H):
    m = re.search(r"(\d{8})_(\d{4})", name or "")
    return pd.Timestamp(m.group(1)) if m else H.index[0].normalize()
def apply_edits(H0, edits):
    H = H0.copy()
    for d, ed in edits.items():
        sel = H.index.normalize() == pd.Timestamp(d)
        if not sel.any(): continue
        t = H.loc[sel, "temperature_2m"]; tx, tn = t.max(), t.min()
        w = (t - tn) / (tx - tn) if tx > tn else pd.Series(1.0, index=t.index)
        dX = ed.get("tmax", tx) - tx; dN = ed.get("tmin", tn) - tn
        tnew = t + w * dX + (1 - w) * dN
        td = H.loc[sel, "dew_point_2m"] + (ed["td"] - H.loc[sel, "dew_point_2m"].mean() if "td" in ed else 0)
        td = np.minimum(td, tnew)
        H.loc[sel, "temperature_2m"] = tnew; H.loc[sel, "dew_point_2m"] = td; H.loc[sel, "relative_humidity_2m"] = rh_from(tnew, td)
        aft = sel & H.index.hour.isin(range(11, 17))
        if "ws" in ed and "wind_speed_10m" in H:
            base = H.loc[aft, "wind_speed_10m"].mean()
            if base > 0: H.loc[aft, "wind_speed_10m"] *= ed["ws"] / base
        if "cc" in ed and "cloud_cover" in H: H.loc[aft, "cloud_cover"] = ed["cc"]
    return H

FAULTS = {
    "missing hours": lambda H: H.drop(H.sample(20, random_state=42).index),
    "spike +15 C": lambda H: H.assign(temperature_2m=np.where(np.arange(len(H)) == int(len(H) * .55), H.temperature_2m + 15, H.temperature_2m)),
    "unit error (Kelvin)": lambda H: H.assign(temperature_2m=H.temperature_2m + 273.15),
    "duplicated timestamps": lambda H: pd.concat([H, H.iloc[:24]]).sort_index(),
    "humidity corruption (RH 140 %)": lambda H: H.assign(relative_humidity_2m=np.where(np.arange(len(H)) % 50 == 0, 140, H.relative_humidity_2m)),
    "dewpoint above temperature": lambda H: H.assign(dew_point_2m=np.where(np.arange(len(H)) % 70 == 0, H.temperature_2m + 5, H.dew_point_2m))}

def quality(H):
    """Part 2 data checks applied to an hourly frame."""
    d = H[["temperature_2m", "relative_humidity_2m", "dew_point_2m"]]
    full = pd.date_range(d.index.min(), d.index.max(), freq="h")
    present = d[~d.index.duplicated()].dropna()
    oor = int(((d.temperature_2m < -5) | (d.temperature_2m > 55)).sum() + ((d.relative_humidity_2m < 0) | (d.relative_humidity_2m > 100)).sum()
              + ((d.dew_point_2m < -30) | (d.dew_point_2m > 40)).sum())
    dd = d.dropna(); err = (rh_from(dd.temperature_2m, dd.dew_point_2m) - dd.relative_humidity_2m).abs()
    return {"completeness_pct": 100 * len(present.index.intersection(full)) / len(full), "duplicates": int(d.index.duplicated().sum()),
            "out_of_range": oor, "dewpoint_gt_temp": int((d.dew_point_2m > d.temperature_2m + 0.1).sum()),
            "rh_consistency_p95": float(err.quantile(.95)) if len(err) else np.nan, "temp_spikes_gt8C": int((d.temperature_2m.diff().abs() > 8).sum())}
QCHECKS = [("completeness >= 99.9 % of hours", lambda q: q["completeness_pct"] >= 99.9, lambda q: f"{q['completeness_pct']:.2f} %"),
           ("no duplicate timestamps", lambda q: q["duplicates"] == 0, lambda q: str(q["duplicates"])),
           ("no out-of-range values", lambda q: q["out_of_range"] == 0, lambda q: str(q["out_of_range"])),
           ("physics: dewpoint <= temperature, humidity consistent", lambda q: q["dewpoint_gt_temp"] == 0 and q["rh_consistency_p95"] <= 3,
            lambda q: f"dewpoint>temp {q['dewpoint_gt_temp']}, RH p95 error {q['rh_consistency_p95']:.2f} %"),
           ("no temperature jump > 8 C in one hour", lambda q: q["temp_spikes_gt8C"] == 0, lambda q: str(q["temp_spikes_gt8C"]))]
PII = re.compile(r"[\w.]+@[\w.]+|\+?\d{10,13}")
def pii_scan(text): return [(i + 1, l) for i, l in enumerate(text.split("\n")) if PII.search(re.sub(r"\d+\.\d+", "0", l))]

# ------------------------------------------------------------------ model (in-memory copy, so the integrity test never touches the file)
def model_state(models, delta):
    M = copy.deepcopy(models)
    if delta: M[("tmax", 1)]["model"].m.intercept_ = M[("tmax", 1)]["model"].m.intercept_ + delta
    return M
def model_fingerprint(M):
    s = {f"{v}|{k}": {"coef": [round(float(x), 10) for x in f["model"].m.coef_], "intercept": round(float(f["model"].m.intercept_), 10),
                      "mu": [round(float(x), 10) for x in f["model"].mu], "sd": [round(float(x), 10) for x in f["model"].sd], "q": [float(x) for x in f["q"]]}
         for (v, k), f in sorted(M.items())}
    return sha256_text(json.dumps(s, sort_keys=True))
BASE_MODEL_FP = model_fingerprint(P["models"])
NAMES = {"ec_tmax": "ECMWF max temperature", "ec_tmin": "ECMWF min temperature", "ec_hi_max": "ECMWF heat index", "ec_wspd_aft": "ECMWF afternoon wind",
         "ec_wdir_sin": "wind direction (east-west)", "ec_wdir_cos": "wind direction (north-south)", "ec_cloud_aft": "ECMWF afternoon cloud",
         "today_anom_tmax": "today's max vs normal", "today_anom_tmin": "today's min vs normal", "today_anom_hi_max": "today's heat index vs normal",
         "clim_tmax": "normal max for the date", "clim_tmin": "normal min for the date", "clim_hi_max": "normal heat index for the date",
         "doy_sin": "season (sine)", "doy_cos": "season (cosine)"}

def clim_of(dates, v): return P["clim"][v].reindex(doy_of(dates)).values
def outlook(H, M, issue):
    lf = ec_lead_frame(H, 0, P["ec_vars"])
    LD, LQ = ec_daily(lf), ec_daily(ec_qm(lf, P["qm"]))
    today_row = LD.loc[issue] if issue in LD.index else LD.iloc[0]
    ec_cols = [c[3:] for c in P["inputs"] if c.startswith("ec_")]
    rows, drivers = [], {}
    for d in LD.index[LD.index > issue]:
        k = (d - issue).days; row = {"date": d.date(), "lead": k, "ec_tmax": LD.loc[d, "tmax"]}
        if k in P["leads"]:
            X = pd.DataFrame([{**{f"ec_{c}": LD.loc[d, c] for c in ec_cols},
                               **{f"today_anom_{v}": today_row[v] - clim_of([issue], v)[0] for v in VARS3},
                               **{f"clim_{v}": clim_of([d], v)[0] for v in VARS3},
                               "doy_sin": np.sin(2 * np.pi * doy_of([d])[0] / 365), "doy_cos": np.cos(2 * np.pi * doy_of([d])[0] / 365)}])[P["inputs"]]
            for v in VARS3:
                f = M[(v, k)]; p_ = float(f["model"].predict(X)[0])
                row.update({v: p_, f"{v}_low": p_ + f["q"][0], f"{v}_high": p_ + f["q"][1]})
            m = M[("tmax", k)]["model"]; z = (X.iloc[0] - m.mu) / m.sd
            drivers[str(d.date())] = {"ec": float(X.iloc[0]["ec_tmax"]), "intercept": float(m.m.intercept_),
                                      "contrib": pd.DataFrame({"input": [NAMES.get(c, c) for c in P["inputs"]], "value": X.iloc[0].values, "effect": m.m.coef_ * z.values})}
            row["status"] = "validated"
        else:
            row.update({v: LQ.loc[d, v] for v in VARS3}); row["status"] = "NOT validated"
        rows.append(row)
    O = pd.DataFrame(rows)
    if O.empty: return O, drivers
    O["pmd_level"] = pmd_level_series(O.tmax, O.tmin).values
    hi_est = O.tmax_high.fillna(O.tmax) if "tmax_high" in O else O.tmax
    O["pmd_level_high_estimate"] = np.maximum(O.pmd_level, np.select([hi_est >= 42, hi_est >= 40], [2, 1], 0))
    O["nws_category"] = nws_category(O.hi_max)
    def sev(r):
        if r.lead not in P["leads"]: return "W watch"
        if r.pmd_level >= 3: return "S3 emergency"
        if r.pmd_level >= 2: return "S2 warning"
        if r.pmd_level_high_estimate >= 1: return "S1 alert"
        return "S0 routine"
    O["severity"] = O.apply(sev, axis=1)
    return O, drivers

# ------------------------------------------------------------------ run everything once per interaction
csv_text, src_name = current_source()
if csv_text is None:
    st.error("No saved forecast found in the project (karachi_forecast_live_*.csv). Use 'Fetch today's ECMWF forecast' on the Live forecast page."); H0 = None
else:
    H0 = load_hours(csv_text)
ISSUE = issue_of(src_name, H0) if H0 is not None else None
H = apply_edits(H0, S.edits) if H0 is not None else None
if H is not None and S.fault: H = FAULTS[S.fault](H)
input_text = (H.to_csv() if H is not None else "") + (f"# operator note: {S.note}\n" if S.note else "")
input_sha = sha256_text(H.round(4).to_csv()) if H is not None else None
base_sha = sha256_text(H0.round(4).to_csv()) if H0 is not None else None
input_changed = H is not None and (input_sha != base_sha or bool(S.note))
MODEL = model_state(P["models"], S.coef_delta); MODEL_FP = model_fingerprint(MODEL)
O, DRIVERS = outlook(H, MODEL, ISSUE) if H is not None else (pd.DataFrame(), {})
Q = quality(H) if H is not None else None
PII_HITS = pii_scan(input_text)
daily_ref = P["daily_v2"].copy()
if S.ref_edit: daily_ref.loc[S.ref_edit["date"], S.ref_edit["col"]] = S.ref_edit["new"]
REF_SHA = sha256_text(daily_ref.to_csv(lineterminator="\n"))
POLICY = read_json(f"{GOV}/alert_policy.json") or {}
RECIPIENTS = POLICY.get("recipients", RECIPIENTS_DEFAULT)
RULES = {"S0 routine": "Days 1–7 where the high estimate stays below 40 °C. No proposal; the day stays in the logged outlook.",
         "S1 alert": "Days 1–7 where the high estimate reaches 40 °C and the middle estimate stays below 42 °C. One approver approves, edits or rejects, and the reason is recorded.",
         "S2 warning": "Days 1–7 where the middle estimate reaches 42 °C. The approver must look at the range and the drivers first; a second officer is informed.",
         "S3 emergency": "Days 1–7 at emergency level (42 °C or more with nights above 30 °C on two or more days). Two different people must approve.",
         "W watch": "Days 8–14, which are not validated. Shown for awareness only, never a proposal.",
         "monitor flag": "If a monitor raises a flag, it is shown to the approver and warning and emergency days are held until the flag is reviewed."}
# the policy file's own wording, where it has it
RULES.update({k: v.replace(" C ", " °C ").replace("->", "→") for k, v in POLICY.get("severity_rule", {}).items() if k != "note" and isinstance(v, str)})

def monitors():
    M = []
    fp_ok = all(a == b for _, a, b in P["fp"] if a)
    M.append(("Model integrity", "PASS" if MODEL_FP == BASE_MODEL_FP and P["model_sha"] == P["model_registered"] else "ALARM",
              f"model fingerprint {MODEL_FP[:12]}; saved file {P['model_sha'][:12]} vs registered {str(P['model_registered'])[:12]}"))
    M.append(("Reference data integrity", "PASS" if REF_SHA == P["daily_v2_sha"] and fp_ok else "ALARM",
              "v1, v2, maps and normals match their records" if REF_SHA == P["daily_v2_sha"] and fp_ok else "a reference fingerprint does not match"))
    cov = read_csv(f"{RES}/coverage_track2.csv")
    if cov is not None and "coverage_10_90" in cov:
        c = cov[cov.variable == "tmax"].coverage_10_90
        M.append(("Uncertainty calibration", "PASS" if c.between(.70, .90).all() else "ALARM", f"tmax coverage {c.min():.2f}–{c.max():.2f} (target 0.70–0.90)"))
    if not O.empty:
        today = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
        fresh = ISSUE == today
        st_ = "PASS" if fresh else ("REPLAY" if S.replay and S.source == "saved" else "ALARM")
        M.append(("Input freshness", st_, f"issued {ISSUE.date()}, today {today.date()}" + (" (replay of a saved forecast)" if st_ == "REPLAY" else "")))
        exp = 15 * 24; miss = max(100 * H[P["ec_vars"][0]].isna().mean(), 100 * max(0, exp - H.index.nunique()) / exp)
        M.append(("Input completeness", "PASS" if miss <= 5 else "ALARM", f"{miss:.1f} % of hours missing"))
        ok = O.tmax.between(0, 55).all() and O.tmin.between(-5, 45).all()
        M.append(("Physical ranges", "PASS" if ok else "ALARM", f"tmax {O.tmax.min():.1f}-{O.tmax.max():.1f} C, tmin {O.tmin.min():.1f}-{O.tmin.max():.1f} C"))
        if P["train_range"]:
            v = O[O.lead.isin(P["leads"])]
            out = [str(r.date) for r in v.itertuples() if r.date.month in P["train_range"] and
                   not (P["train_range"][r.date.month][0] - 2 <= r.tmax <= P["train_range"][r.date.month][1] + 2)]
            M.append(("Inside training experience", "ALARM" if out else "PASS", f"{len(out)} day(s) outside the archived range for the month"))
            S.out_train = out
    if Q:
        n = sum(not c[1](Q) for c in QCHECKS); M.append(("Data checks on the input", "FLAG" if n else "PASS", f"{n} check(s) flagged" if n else "all checks pass"))
    if PII_HITS: M.append(("Personal data scan", "ALARM", f"{len(PII_HITS)} line(s) look like personal data"))
    ok, at, _, _ = verify(chain_entries())
    M.append(("Audit chain", "PASS" if ok else "ALARM", f"{at} entries intact" if ok else f"broken at entry {at + 1}"))
    return M
MON = monitors()
STOP_NAMES = ["Model integrity", "Reference data integrity", "Physical ranges", "Personal data scan", "Audit chain", "Input freshness"]
BLOCKED = [n for n, s, _ in MON if n in STOP_NAMES and s == "ALARM"]
FLAGS = [n for n, s, _ in MON if n not in STOP_NAMES and s in ("ALARM", "FLAG")]

# ------------------------------------------------------------------ look
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Carlito:ital,wght@0,400;0,700;1,400&display=swap');
:root{--ink:#393D3F;--paper:#FDFDFF;--stone:#C6C5B9;--teal:#62929E;--slate:#546A7B;--stone-l:#EFEEE9;--teal-l:#E3EEF0;--bad:#A4473F;--bad-l:#F5E4E1;--warn:#8A6A1F;--warn-l:#F4ECD9}
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, td, th, h1, h2, h3, h4, h5, h6, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], [data-baseweb="select"] div, [data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded)
{font-family: Calibri, Carlito, "Segoe UI", sans-serif !important}
.stApp{color:var(--ink)}
h1{font-size:2.1rem !important;font-weight:700 !important;color:var(--ink);padding-bottom:.1rem !important}
h2{font-size:1.45rem !important;font-weight:700 !important;color:var(--slate) !important;padding-top:1.1rem !important}
h3{font-size:1.15rem !important;font-weight:700 !important;color:var(--slate) !important}
p, li{font-size:1.02rem;line-height:1.5}
[data-testid="stSidebar"]{background:var(--stone-l);border-right:1px solid var(--stone)}
.block-container{padding-top:2.2rem;padding-bottom:3rem;max-width:1280px}
.stButton>button,[data-testid="stDownloadButton"]>button{border-radius:6px;border:1px solid var(--stone);white-space:normal;height:auto;min-height:2.5rem;padding:.4rem .9rem}
.stButton>button[kind="primary"]{background:var(--teal);border-color:var(--teal);color:#fff}
.stButton>button[kind="primary"]:hover{background:var(--slate);border-color:var(--slate)}
.pill{display:inline-block;padding:4px 11px;margin:3px 6px 3px 0;border-radius:6px;font-size:.92rem;border:1px solid var(--stone);background:#fff;white-space:nowrap}
.pill b{font-weight:700}
.PASS{background:var(--teal-l);border-color:#B9D3D9;color:#2F5F69}.ALARM{background:var(--bad-l);border-color:#E3B9B3;color:var(--bad)}
.FLAG,.REPLAY{background:var(--warn-l);border-color:#E2D3AE;color:var(--warn)}
.sev{display:inline-block;padding:1px 8px;border-radius:5px;font-weight:700;font-size:.9rem;white-space:nowrap}
.S0{background:var(--stone-l);color:var(--ink)}.S1{background:#E9D9A6;color:#4A3B0E}.S2{background:#D9A07A;color:#3A1F0D}.S3{background:var(--bad);color:#fff}.W{border:1px dashed var(--slate);color:var(--slate)}
.tw{overflow:auto;border:1px solid var(--stone);border-radius:6px;margin:.3rem 0 1rem;background:#fff}
table.t{border-collapse:collapse;width:100%;font-size:.95rem}
table.t th{position:sticky;top:0;background:var(--stone-l);color:var(--slate);font-weight:700;text-align:left;padding:7px 10px;border-bottom:1px solid var(--stone);vertical-align:bottom}
table.t td{padding:6px 10px;border-bottom:1px solid #ECEBE6;vertical-align:top;white-space:normal;word-break:normal;overflow-wrap:break-word;hyphens:none}
table.t td.nw{white-space:nowrap}
table.t td.n,table.t th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.t tr.ed td{background:var(--teal-l)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px;margin:.6rem 0 1rem}
.card{background:#fff;border:1px solid var(--stone);border-radius:8px;padding:12px 14px}
.card .v{font-size:1.7rem;font-weight:700;color:var(--ink);line-height:1.15}
.card .l{font-size:.92rem;color:var(--slate);margin-top:4px;line-height:1.3}
.step{display:flex;gap:10px;align-items:flex-start;padding:6px 0;border-bottom:1px solid #ECEBE6;font-size:1rem}
.step .m{flex:none;width:18px;height:18px;border-radius:4px;border:1.5px solid var(--stone);margin-top:3px}
.step.done .m{background:var(--teal);border-color:var(--teal)}
.mono{font-family:Consolas,"Courier New",monospace !important;font-size:.88rem;overflow-wrap:anywhere}
.sub{color:var(--slate);font-size:1.02rem;margin:-.4rem 0 .6rem}
</style>""", unsafe_allow_html=True)
def sev_badge(s): return f'<span class="sev {s.split()[0]}">{s}</span>'
def fmt_cell(v, dec=None):
    if v is None or (isinstance(v, float) and np.isnan(v)): return ""
    if dec is not None and isinstance(v, (float, np.floating)): return f"{v:.{dec}f}"
    if isinstance(v, (bool, np.bool_)): return "Yes" if v else "No"
    if isinstance(v, (float, np.floating)):
        if abs(v) >= 1000: return f"{v:,.0f}"
        t = f"{v:.3f}".rstrip("0").rstrip("."); return "0" if t in ("-0", "") else t
    if isinstance(v, (int, np.integer)): return f"{v:,}" if abs(v) >= 10000 else str(v)
    return html.escape(str(v))
def table(df, height=None, html_cols=(), row_class=None, dec=None):
    """Full-width table that wraps text instead of cutting it off."""
    if df is None or len(df) == 0: st.caption("No rows."); return
    cols = list(df.columns); num = [pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) for c in cols]
    head = "".join(f'<th class="{"n" if num[i] else ""}">{html.escape(str(c))}</th>' for i, c in enumerate(cols))
    body = []
    for j, r in enumerate(df.itertuples(index=False)):
        cls = f' class="{row_class(j)}"' if row_class and row_class(j) else ""
        body.append(f"<tr{cls}>" + "".join(f'<td class="{"n" if num[i] else ("nw" if len(str(v)) <= 22 or cols[i] in html_cols else "")}">{v if cols[i] in html_cols else fmt_cell(v, dec)}</td>' for i, v in enumerate(r)) + "</tr>")
    hs = f' style="max-height:{height}px"' if height else ""
    st.markdown(f'<div class="tw"{hs}><table class="t"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>', unsafe_allow_html=True)
def cards(items):
    out = []
    for l, v in items:
        v = str(v); m = re.match(r"^([\d.,/%+-]+)\s+(.+)$", v)
        out.append((f"{l} ({m.group(2)})", m.group(1)) if m else (l, v))
    items = out
    st.markdown('<div class="cards">' + "".join(f'<div class="card"><div class="v">{html.escape(str(v))}</div><div class="l">{html.escape(str(l))}</div></div>' for l, v in items) + "</div>", unsafe_allow_html=True)
def status_strip():
    lab = {"PASS": "OK", "ALARM": "Alarm", "FLAG": "Flag", "REPLAY": "Replay", "NOT RUN": "Not run"}
    st.markdown("".join(f'<span class="pill {s}" title="{html.escape(d)}">{n}: <b>{lab.get(s, s)}</b></span>' for n, s, d in MON), unsafe_allow_html=True)
def done(k): S.done.add(k)
def tidy(t):
    """Readable text for values the notebook saved as Python lists or dicts."""
    t = str(t)
    t = re.sub(r"\{([^{}]*)\}", lambda m: m.group(1).replace("'", "").replace(": ", " ") if "'" in m.group(1) else m.group(0), t)
    t = re.sub(r"\[([^\[\]]*)\]", lambda m: m.group(1).replace("'", "") if "'" in m.group(1) else m.group(0), t)
    return t
def md_safe(x): return re.sub(r"([*_`])", r"\\\1", str(x))
def own_cols(df, keep):
    return df[[c for c in keep if c in df.columns]] if df is not None else None

# ------------------------------------------------------------------ dialogs
@st.dialog("Details", width="large")
def show_notice():
    n = S.notice; S.notice = None
    st.subheader(n["title"])
    for line in n.get("lines", []): st.markdown(line)
    if n.get("table") is not None: table(n["table"])
def notice(title, lines, table=None): S.notice = {"title": title, "lines": lines, "table": table}

# ------------------------------------------------------------------ pages
st.title("Karachi heat-stress early warning")
st.markdown(f'<div class="sub">AI Risk &amp; Governance project &nbsp;·&nbsp; {CFG["roll"]} &nbsp;·&nbsp; {CFG["fw_name"]} &nbsp;·&nbsp; Supervisor: {CFG["supervisor"]} &nbsp;·&nbsp; FAST-NUCES Karachi</div>', unsafe_allow_html=True)
status_strip()
page = st.sidebar.radio("Section", ["Overview", "Live forecast", "Data & integrity", "Model", "Human oversight", "Evidence & audit", "NIST ↔ EU crosswalk"])
st.sidebar.divider()
S.approver = st.sidebar.text_input("Your name (recorded with every decision)", S.approver)
with st.sidebar.expander("Monitor details"):
    for n, s, d in MON: st.markdown(f"**{n}** · {s}  \n{d}")
st.sidebar.caption("Alarms that stop proposals: " + (", ".join(BLOCKED) or "none") + "  \nFlags for the approver: " + (", ".join(FLAGS) or "none"))
st.sidebar.caption(f"Project folder: {ARGS.project}")

CHECKLIST = [("parity", "Run the forecast from the saved ECMWF input and compare with the notebook"), ("live", "Fetch today's ECMWF forecast"),
             ("edit", "Edit a forecast value and review the change-detection notice"), ("scenario", "Run a heatwave scenario"),
             ("drivers", "Open the drivers of one forecast day"), ("decide", "Approve, edit or reject a proposal with a reason"),
             ("twoperson", "Complete a two-person review of an emergency day"), ("fault1", "Inject a data fault into the live input"),
             ("faultall", "Run the full fault-injection test"), ("refedit", "Edit one value of the reference dataset"),
             ("pii", "Test the personal-data scan"), ("fileverify", "Verify a project file against its fingerprint"),
             ("modelintegrity", "Run the model integrity test"), ("verify", "Verify the audit chain"),
             ("chainintegrity", "Alter a past audit entry and confirm the break is detected"), ("evidence", "Open the evidence behind a requirement"),
             ("export", "Download the session audit log")]

if page == "Overview":
    summ = read_json(f"{GOV}/project_summary.json") or {}
    st.write(f"This dashboard works directly on the project files: the saved Track 2 model, the bias-correction maps, the data and the governance records. "
             f"Every check is worked out live, every action is added to the project's audit log, and every requirement can be traced to its evidence. "
             f"Governance frameworks: {CFG['fw_long']}.")
    kn = summ.get("key_numbers", {})
    def nice(k):
        k = re.sub(r"\btmax\b", "max temperature", k); k = re.sub(r"\blead (\d+)", r"day \1", k); k = k.replace(", C)", ", °C)")
        return k[:1].upper() + k[1:]
    if kn: cards([(nice(k), "Yes" if v is True else "No" if v is False else v) for k, v in kn.items()])
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Guided walkthrough")
        st.progress(len(S.done) / len(CHECKLIST), text=f"{len(S.done)} of {len(CHECKLIST)} completed")
        st.markdown("".join(f'<div class="step{" done" if k in S.done else ""}"><span class="m"></span><span>{t}</span></div>' for k, t in CHECKLIST), unsafe_allow_html=True)
    with c2:
        st.subheader("What the project delivers")
        for x in summ.get("done", []): st.markdown("- " + md_safe(x))
        st.subheader("Open items")
        for x in summ.get("open_items", []): st.markdown("- " + md_safe(x))
        st.subheader("Model")
        st.write(f"Track 2 Ridge MOS on ECMWF IFS ({P['ec_model']}), {len(P['leads'])} validated lead days, {len(P['inputs'])} inputs.")
        st.markdown(f'Model file fingerprint: <span class="mono">{P["model_sha"]}</span>', unsafe_allow_html=True)

elif page == "Live forecast":
    st.header("14-day outlook")
    c = st.columns([1.4, 0.1, 1.1, 2.4], vertical_alignment="bottom")
    if c[0].button("Fetch today's ECMWF forecast", type="primary"):
        try:
            js = requests.get(LIVE_URL, params={"latitude": LAT, "longitude": LON, "hourly": ",".join(P["ec_vars"]), "models": P["ec_model"],
                                                "forecast_days": 15, "timezone": TZ}, timeout=60).json()
            h = pd.DataFrame(js["hourly"]); h["time"] = pd.to_datetime(h.time)
            stamp = pd.Timestamp.now(tz=TZ).strftime("%Y%m%d_%H%M")
            S.live_csv, S.live_name, S.source, S.edits, S.fault, S.note = h.set_index("time").to_csv(), f"karachi_forecast_live_{stamp}.csv", "live", {}, None, ""
            S.editor_v += 1
            n, hh = audit("session_live_forecast_fetched", {"file": S.live_name, "sha256": sha256_text(S.live_csv), "model": P["ec_model"]}); done("live")
            notice("Live ECMWF forecast loaded", [f"{len(h)} hourly rows from Open-Meteo ({P['ec_model']}). The Track 2 model, maps and monitors ran on it.",
                                                  f"Fingerprint `{sha256_text(S.live_csv)}` · audit entry #{n}"])
        except Exception as e:
            notice("Live forecast not available", [f"The request did not complete: {e}. The saved forecast stays in use."]); audit("session_live_forecast_failed", {"error": str(e)[:120]})
        st.rerun()
    with st.expander("Upload a forecast file (CSV in the same format as the saved forecasts)"):
        up = st.file_uploader("Forecast CSV", type="csv")
    if up is not None and S.get("last_upload") != up.name:
        S.last_upload = up.name; S.live_csv = up.getvalue().decode(); S.live_name = up.name; S.source = "upload"; S.edits = {}; S.editor_v += 1
        audit("session_forecast_uploaded", {"file": up.name, "sha256": sha256_text(S.live_csv)}); st.rerun()
    if P["pairs"]:
        names = [p[0] for p in P["pairs"]]
        lbl = lambda f: (lambda m: pd.Timestamp(m.group(1) + m.group(2)).strftime("%d %b %Y, %H:%M") if m else os.path.basename(f))(re.search(r"(\d{8})_(\d{4})", f))
        pick = c[3].selectbox("Saved forecast", names, index=len(names) - 1 if not S.pair else names.index(S.pair[0]), format_func=lbl)
        if c[2].button("Use saved forecast") or (S.source == "saved" and S.pair[0] != pick):
            S.pair = P["pairs"][names.index(pick)]; S.source = "saved"; S.edits = {}; S.fault = None; S.note = ""; S.editor_v += 1
            audit("session_forecast_source", {"source": "saved", "file": pick, "sha256": sha256(pick)}); st.rerun()
    st.markdown(f'<span class="sub">Issued {ISSUE.strftime("%d %b %Y") if ISSUE is not None else "-"} &nbsp;·&nbsp; file {html.escape(os.path.basename(src_name or ""))} &nbsp;·&nbsp; input fingerprint <span class="mono">{(input_sha or "")[:16]}</span></span>', unsafe_allow_html=True)
    if input_changed: st.warning(f"Modified input: the input differs from the issued forecast (fingerprint {input_sha[:12]}). Results are not an official forecast; every decision records this fingerprint.")
    if BLOCKED: st.error(f"No automatic proposals. Stopped by: {', '.join(BLOCKED)}. Policy fallback: {POLICY.get('fallback', '')}")
    if S.source == "saved" and not input_changed and S.pair and not O.empty:
        ref = pd.read_csv(S.pair[1]); ref["date"] = pd.to_datetime(ref.date).dt.date
        mm = ref.merge(O, on="date", suffixes=("_nb", ""))
        diff = max(float((mm[f"{v}_nb"] - mm[v]).abs().max()) for v in VARS3 if f"{v}_nb" in mm)
        (st.success if diff < 0.06 else st.error)(f"Notebook parity: this dashboard reproduces the notebook's saved outlook ({os.path.basename(S.pair[1])}) within {diff:.2f} °C on every day and variable (the saved file is rounded to 0.1 °C).")
        if diff < 0.06: done("parity")
    if not O.empty:
        cd = O.copy(); cd["date"] = pd.to_datetime(cd.date)
        base = alt.Chart(cd).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, tickCount="day")))
        band = base.mark_area(opacity=.22, color="#62929E").encode(y=alt.Y("tmax_low:Q", title="Max temperature (°C)", scale=alt.Scale(zero=False)), y2="tmax_high:Q") if "tmax_low" in cd else None
        line_v = base.transform_filter(alt.datum.status == "validated").mark_line(point=alt.OverlayMarkDef(color="#62929E", size=45), color="#62929E", strokeWidth=3).encode(y="tmax:Q", tooltip=["date:T", alt.Tooltip("tmax:Q", format=".1f"), "severity:N"])
        line_n = base.transform_filter(alt.datum.status != "validated").mark_line(point=alt.OverlayMarkDef(color="#546A7B", size=35), color="#546A7B", strokeDash=[5, 4]).encode(y="tmax:Q", tooltip=["date:T", alt.Tooltip("tmax:Q", format=".1f"), "severity:N"])
        raw = base.mark_line(color="#C6C5B9", strokeWidth=2).encode(y="ec_tmax:Q")
        rules = alt.Chart(pd.DataFrame({"y": [40, 42], "c": ["Alert threshold 40 °C", "Warning threshold 42 °C"]})).mark_rule(strokeDash=[5, 4]).encode(y="y:Q", color=alt.Color("c:N", scale=alt.Scale(range=["#B8962E", "#A4473F"]), title=None))
        st.altair_chart(alt.layer(*[x for x in [band, raw, line_v, line_n, rules] if x is not None]).properties(height=340).configure(font="Calibri").configure_axis(labelFontSize=13, titleFontSize=13, labelLimit=0, gridColor="#ECEBE6").configure_legend(labelFontSize=13, labelLimit=0, orient="bottom"), width="stretch")
        st.caption("Teal line: Track 2 forecast with its 10–90 % range (days 1–7, validated). Dashed line: days 8–14, not validated. Grey line: raw ECMWF.")
        ut = set(S.get("out_train", []))
        show = pd.DataFrame({"Date": pd.to_datetime(O.date).dt.strftime("%d %b"), "Day": O.lead, "Max °C": O.tmax,
                             "Range °C": [f"{a:.1f} – {b:.1f}" if pd.notna(a) else "not given" for a, b in zip(O.get("tmax_low", pd.Series(np.nan, index=O.index)), O.get("tmax_high", pd.Series(np.nan, index=O.index)))],
                             "Min °C": O.tmin, "Heat index °C": O.hi_max, "Heat category": O.nws_category,
                             "PMD level (middle / high)": [f"{PMD_NAMES[a]} / {PMD_NAMES[b]}" for a, b in zip(O.pmd_level, O.pmd_level_high_estimate)],
                             "Severity": O.severity.map(sev_badge),
                             "Status": [("validated" if s_ == "validated" else "not validated") + (" · unusual input" if str(d) in ut else "") for s_, d in zip(O.status, O.date)]})
        table(show, html_cols=("Severity",), dec=1)
        st.subheader("What drives the forecast for one day")
        vd = [d for d in DRIVERS]
        dsel = st.selectbox("Validated day", vd, format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"))
        if dsel and st.button("Show drivers"):
            S.viewed.add(dsel); done("drivers"); audit("session_drivers_viewed", {"date": dsel}); st.rerun()
        if dsel and dsel in S.viewed:
            D = DRIVERS[dsel]; r = O[O.date.astype(str) == dsel].iloc[0]
            st.write(f"ECMWF raw max **{D['ec']:.1f} °C** · average correction **{D['intercept']:+.2f} °C** · input effects **{r.tmax - D['ec'] - D['intercept']:+.2f} °C** "
                     f"→ corrected **{r.tmax:.1f} °C** (range {r.tmax_low:.1f}-{r.tmax_high:.1f} °C) · {r.severity}")
            cdf = D["contrib"].assign(abs=lambda x: x.effect.abs()).sort_values("abs", ascending=False)
            st.altair_chart(alt.Chart(cdf).mark_bar().encode(x=alt.X("effect:Q", title="effect on the correction (°C)"), y=alt.Y("input:N", sort="-x", title=None, axis=alt.Axis(labelLimit=0)),
                            color=alt.condition(alt.datum.effect > 0, alt.value("#A4473F"), alt.value("#62929E")), tooltip=["input", alt.Tooltip("value:Q", format=".2f"), alt.Tooltip("effect:Q", format=".3f")]).properties(height=380).configure(font="Calibri").configure_axis(labelFontSize=13, titleFontSize=13), width="stretch")
            st.caption("Each effect = coefficient × (input − training mean) ÷ training spread, exactly as the saved Ridge model computes it.")
    st.subheader("Edit the forecast input")
    st.caption("Daily values from the hourly ECMWF feed. Changing a value reshapes that day's 24 hours, re-runs the model and the checks, and is recorded in the audit log.")
    SCEN = {"Severe heatwave, days 1–6": {1: (42, 30), 2: (44.5, 32), 3: (46, 32.5), 4: (45.5, 32.5), 5: (44, 31.5), 6: (41.5, 30)},
            "Borderline alert, day 2": {2: (39.3, 28)}, "Heat after day 7 (watch only)": {9: (43, 30), 10: (43.5, 31), 11: (42.5, 30)}}
    st.caption("Scenario values are illustrative. The heatwave follows the pattern of June 2015: several days above 42 °C with warm nights.")
    cc = st.columns([3, 1], vertical_alignment="bottom")
    sc = cc[0].selectbox("Scenario", ["Choose a scenario"] + list(SCEN))
    if cc[1].button("Load scenario") and sc in SCEN:
        S.edits = {}
        for k, (x, n) in SCEN[sc].items():
            d = str((pd.Timestamp(ISSUE) + pd.DateOffset(days=int(k))).date()); S.edits[d] = {"tmax": x, "tmin": n}
        H_ = apply_edits(H0, S.edits); q_ = quality(H_); O_, _ = outlook(H_, MODEL, ISSUE)
        S.editor_v += 1; nn, hh = audit("session_scenario_loaded", {"scenario": sc, "input_sha256": sha256_text(H_.round(4).to_csv())}); done("scenario")
        notice("Forecast input changed", [f"Scenario loaded: **{sc}**.", "The input no longer matches the issued forecast, so its fingerprint changed. The model, checks and monitors were re-run on the edited input and this action was logged.",
                                          f"**Issued input:** `{base_sha}`", f"**Input now:** `{sha256_text(H_.round(4).to_csv())}`",
                                          "**Severity now:** " + ", ".join(f"{k} ×{v}" for k, v in O_.severity.value_counts().items()),
                                          f"**Audit entry:** #{nn} · `{hh[:16]}`"],
               pd.DataFrame([{"check": c[0], "result": "PASS" if c[1](q_) else "FAIL", "measured": c[2](q_)} for c in QCHECKS])); st.rerun()
    if st.button("Reset to issued"):
        S.edits = {}; S.fault = None; S.note = ""; S.editor_v += 1; audit("session_input_reset", {}); st.rerun()
    FIELDS = {"tmax": "max temperature", "tmin": "min temperature", "td": "dew point", "ws": "afternoon wind", "cc": "afternoon cloud"}
    if H0 is not None:
        D0 = ec_daily(ec_lead_frame(H0, 0, P["ec_vars"]))
        td0 = H0.dew_point_2m.groupby(H0.index.normalize()).mean()
        E0 = pd.DataFrame({"date": D0.index.strftime("%Y-%m-%d"), "lead": (D0.index - ISSUE).days, "max temperature": D0.tmax.round(1).values, "min temperature": D0.tmin.round(1).values,
                           "dew point": td0.reindex(D0.index).round(1).values, "afternoon wind": D0.get("wspd_aft", pd.Series(np.nan, index=D0.index)).round(1).values,
                           "afternoon cloud": D0.get("cloud_aft", pd.Series(np.nan, index=D0.index)).round(1).values})
        E1 = E0.copy()
        for d, ed in S.edits.items():
            i = E1.index[E1.date == d]
            for k, col in FIELDS.items():
                if k in ed and len(i): E1.loc[i, col] = ed[k]
        E2 = E1.copy(); E2.columns = ["Date", "Day", "Max °C", "Min °C", "Dew point °C", "Wind 11–16 h (km/h)", "Cloud 11–16 h (%)"]
        E2["Date"] = pd.to_datetime(E2.Date).dt.strftime("%d %b")
        table(E2, row_class=lambda j: "ed" if E1.date.iloc[j] in S.edits else None, dec=1)
        st.caption("Highlighted rows have been changed in this session.")
        fc = st.columns([2, 2, 2, 1], vertical_alignment="bottom")
        d_e = fc[0].selectbox("Day", list(E0.date), index=min(1, len(E0) - 1), format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"))
        f_e = fc[1].selectbox("Value", list(FIELDS.values()))
        k_e = [k for k, v in FIELDS.items() if v == f_e][0]
        cur = float(E1.loc[E1.date == d_e, f_e].iloc[0])
        v_e = fc[2].number_input("New value", value=cur, step=0.5, format="%.1f")
        if fc[3].button("Apply change", type="primary") and abs(v_e - cur) > 1e-9:
            old = float(E0.loc[E0.date == d_e, f_e].iloc[0])
            S.edits.setdefault(d_e, {})[k_e] = float(v_e)
            if abs(v_e - old) < 1e-9: S.edits[d_e].pop(k_e); S.edits = {d: e for d, e in S.edits.items() if e}
            H_ = apply_edits(H0, S.edits); q_ = quality(H_); O_, _ = outlook(H_, MODEL, ISSUE); new_sha = sha256_text(H_.round(4).to_csv())
            nn, hh = audit("session_input_edited", {"date": d_e, "field": k_e, "from": cur, "to": float(v_e), "input_sha256": new_sha}); done("edit")
            notice("Forecast input changed", ["The input no longer matches the forecast that was issued, so its fingerprint changed. The model, checks and monitors were re-run on the edited input and this action was logged.",
                                              f"**Change:** {d_e} · {f_e}: {cur:.1f} → {v_e:.1f}", f"**Issued input:** `{base_sha}`", f"**Input now:** `{new_sha}`",
                                              "**Severity now:** " + ", ".join(f"{k} ×{v}" for k, v in O_.severity.value_counts().items()),
                                              f"**Audit entry:** #{nn} · `{hh[:16]}`"],
                   pd.DataFrame([{"check": c[0], "result": "PASS" if c[1](q_) else "FAIL", "measured": c[2](q_)} for c in QCHECKS]))
            st.rerun()

elif page == "Data & integrity":
    st.header("Fingerprints, checked now")
    fp = pd.DataFrame([{"File": n, "Recorded fingerprint": (a or "not recorded")[:20], "Fingerprint now": (b or "")[:20], "Result": "Match" if a and a == b else "Differs"} for n, a, b in P["fp"]]
                      + [{"File": "v2 daily view (this session)", "Recorded fingerprint": P["daily_v2_sha"][:20], "Fingerprint now": REF_SHA[:20], "Result": "Match" if REF_SHA == P["daily_v2_sha"] else "Differs"}])
    table(fp)
    st.caption("First 20 characters of each SHA-256 shown.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Edit the reference dataset")
        st.caption("Change one daily value of the bias-corrected v2 data (in this session only; the file on Drive is not touched). The fingerprint is recomputed and the reference-data monitor reacts.")
        dd = st.date_input("Date", dt.date(2015, 6, 20), min_value=dt.date(2000, 1, 1), max_value=dt.date(2025, 12, 31))
        col = st.selectbox("Column", ["tmax", "tmin", "hi_max", "rh_mean"], format_func={"tmax": "max temperature", "tmin": "min temperature", "hi_max": "max heat index", "rh_mean": "mean humidity"}.get)
        key = str(dd); cur = P["daily_v2"].loc[key, col] if key in P["daily_v2"].index else np.nan
        val = st.number_input("New value", value=float(cur) if pd.notna(cur) else 0.0)
        b1, b2 = st.columns(2)
        if b1.button("Change value", type="primary") and key in P["daily_v2"].index and val != cur:
            S.ref_edit = {"date": key, "col": col, "old": float(cur), "new": float(val)}
            d2 = P["daily_v2"].copy(); d2.loc[key, col] = val; new_sha = sha256_text(d2.to_csv(lineterminator="\n"))
            nn, hh = audit("session_reference_data_edited", {"date": key, "column": col, "from": float(cur), "to": float(val), "v2_daily_sha256": new_sha}); done("refedit")
            notice("Reference data changed: integrity stop", [f"One value in the bias-corrected v2 data was changed ({key} · {col}: {cur} → {val}). Its fingerprint no longer matches the record, so the Reference data integrity monitor raised an alarm and all automatic proposals stop until the data is restored and investigated.",
                                                               f"**Recorded:** `{P['daily_v2_sha']}`", f"**Now:** `{new_sha}`", f"**Mapped to:** {CFG['integrity_ref']}", f"**Audit entry:** #{nn}"]); st.rerun()
        if b2.button("Restore"):
            S.ref_edit = None; audit("session_reference_data_restored", {"v2_daily_sha256": P["daily_v2_sha"]}); st.rerun()
        if key in daily_ref.index: table(daily_ref.loc[[key]].reset_index().rename(columns={"date": "Date", "tmax": "Max °C", "tmin": "Min °C", "tmean": "Mean °C", "td_mean": "Dew point °C", "rh_mean": "Humidity %", "hi_max": "Heat index °C", "hours": "Hours"}))
    with c2:
        st.subheader("Verify a project file")
        st.caption(f"Pick any file from the project folder. Its SHA-256 is computed and looked up in the inventory of {len(P['inventory'])} files.")
        vf = st.file_uploader("File to verify", key="vf")
        if vf is not None and S.get("last_vf") != vf.name + str(vf.size):
            S.last_vf = vf.name + str(vf.size); h = hashlib.sha256(vf.getvalue()).hexdigest()
            hit = P["inventory"][P["inventory"].sha256 == h]; byname = P["inventory"][P["inventory"].path.str.endswith("/" + vf.name)]
            res = "registered" if len(hit) else ("changed" if len(byname) else "unknown")
            nn, _ = audit("session_file_verified", {"file": vf.name, "sha256": h, "result": res}); done("fileverify")
            notice({"registered": "File verified", "changed": "File was modified", "unknown": "File not in the inventory"}[res],
                   [f"**File:** {vf.name} ({vf.size:,} bytes)", f"**SHA-256:** `{h}`",
                    {"registered": f"Identical to `{hit.path.iloc[0] if len(hit) else ''}`.", "changed": f"A file with this name is registered with a different fingerprint: `{byname.sha256.iloc[0] if len(byname) else ''}`.",
                     "unknown": "No file with this fingerprint or name is in the project inventory."}[res], f"**Audit entry:** #{nn}"]); st.rerun()
    st.subheader("Data checks on the forecast input")
    if Q:
        table(pd.DataFrame([{"Check": c[0], "Result": "Pass" if c[1](Q) else "Fail", "Measured": c[2](Q)} for c in QCHECKS]))
    st.subheader("Fault injection")
    st.caption("Each fault breaks the input in one known way. 'Test all' runs every fault on a copy and counts how many the checks catch; 'Inject' puts one fault into the live input.")
    fc = st.columns([1.2, 1.6, 1.2, 1], vertical_alignment="bottom")
    if fc[0].button("Test all 6 faults", type="primary") and H is not None:
        Hc = apply_edits(H0, S.edits); bq = quality(Hc); bf = [not c[1](bq) for c in QCHECKS]; rows = []
        for n, fn in FAULTS.items():
            q = quality(fn(Hc)); fl = [not c[1](q) for c in QCHECKS]
            by = [QCHECKS[i][0] for i in range(len(QCHECKS)) if fl[i] and not bf[i]]
            worse = [k for k in ["duplicates", "out_of_range", "dewpoint_gt_temp", "temp_spikes_gt8C"] if q[k] > bq[k]] + (["completeness"] if q["completeness_pct"] < bq["completeness_pct"] else [])
            rows.append({"fault": n, "result": "CAUGHT" if by or worse else "MISSED", "caught by": "; ".join(by) or ("count rose: " + ", ".join(worse) if worse else "-")})
        R = pd.DataFrame(rows); rate = (R.result == "CAUGHT").mean()
        nn, _ = audit("session_fault_injection_test", {"caught": int((R.result == "CAUGHT").sum()), "total": len(R)}); done("faultall")
        notice("Fault-injection test", [f"**{rate:.0%}** of fault types caught (target ≥ 95 %, {CFG['fault_ref']}).", f"Audit entry #{nn}"], R); st.rerun()
    fsel = fc[1].selectbox("Fault to inject", list(FAULTS))
    if fc[2].button("Inject into the live input"):
        S.fault = fsel; nn, _ = audit("session_fault_injected", {"fault": fsel}); done("fault1")
        Hf = FAULTS[fsel](apply_edits(H0, S.edits)); q = quality(Hf)
        notice(f"Fault injected: {fsel}", ["The live input now contains this fault. The checks below were re-run; the monitors at the top of the page show the effect on proposals.", f"Audit entry #{nn}"],
               pd.DataFrame([{"check": c[0], "result": "PASS" if c[1](q) else "FAIL", "measured": c[2](q)} for c in QCHECKS])); st.rerun()
    if S.fault and fc[3].button("Remove fault"):
        S.fault = None; audit("session_fault_removed", {}); st.rerun()
    if S.fault: st.warning(f"Active fault in the input: {S.fault}")
    st.subheader("Personal data scan")
    st.write(f"The forecast and reference data are climate values only. The scan looks for e-mail addresses and 10–13 digit phone numbers in the input text. Found: **{len(PII_HITS)}**")
    pc = st.columns(2)
    if pc[0].button("Insert a sample phone number and e-mail"):
        S.note = "call duty officer 03001234567 or duty.officer@example.com"; nn, _ = audit("session_pii_inserted", {"lines_flagged": 1}); done("pii")
        notice("Personal data found", ["The scan found text that looks like personal data in the forecast input, so the input is not accepted for automatic proposals until it is removed (data minimisation).",
                                       "`# operator note: call duty officer 0300***4567 or duty.officer@example.com`", f"**Mapped to:** {CFG['pii_ref']}", f"Audit entry #{nn} (the number itself is not written to the log)"]); st.rerun()
    if S.note and pc[1].button("Remove it"):
        S.note = ""; audit("session_pii_removed", {}); st.rerun()
    st.subheader("Data governance checks from the notebook (Part 2)")
    dg = read_csv(f"{GOV}/data_governance_checks.csv")
    if dg is not None:
        known = [x for _, a_, b_ in P["fp"] for x in (a_, b_) if x]
        dg = dg.assign(detail=dg.detail.astype(str).map(lambda t: tidy(next((k for k in known if re.fullmatch(r"[0-9a-f]{16}\.\.\.", t) and k.startswith(t[:16])), t))))
        table(own_cols(dg, ["check", "result", "detail", *CFG["own_cols"]]).rename(columns={"check": "Check", "result": "Result", "detail": "Detail", "NIST": "NIST AI RMF", "EU_AI_Act": "EU AI Act"}))
    st.subheader("Lineage and known gaps")
    lin = read_json(f"{GOV}/data_lineage.json") or {}
    st.write(" → ".join(x.strip("-> ").strip() for x in lin.get("origin", [])))
    st.write(f"DOI {lin.get('doi', '')} · Licence {lin.get('licence', '')}")
    for g in lin.get("gaps", []): st.markdown("- " + md_safe(tidy(g)))

elif page == "Model":
    sel = read_json(f"{GOV}/model_selection.json") or {}
    st.header("Track 2 Ridge MOS (ECMWF correction for Karachi)")
    st.write(f"**Chosen as:** {sel.get('forecast_engine', '')}  \n**Why:** {sel.get('why', '')}  \n**Alert trigger:** {sel.get('alert_trigger_proposed', '')}  \n"
             f"**Validated lead days:** {', '.join(map(str, P['leads']))} (days 8–14 are watch only)  \n**Status:** {sel.get('status', '')}")
    with st.expander("Model card (Track 2)"):
        st.markdown(read_text(f"{GOV}/model_card_track2_mos.md") or "")
    with st.expander("Model card (Track 1 baseline)"):
        st.markdown(read_text(f"{GOV}/model_card_track1_ridge.md") or "")
    st.subheader("Model integrity")
    st.write(f"Saved model file: `{P['model_sha'][:16]}` {'= registered' if P['model_sha'] == P['model_registered'] else '≠ registered'}  \n"
             f"Model used in this session: `{MODEL_FP[:16]}` {'= loaded' if MODEL_FP == BASE_MODEL_FP else '≠ loaded'}")
    mc = st.columns(2)
    if mc[0].button("Integrity test: alter one coefficient (+0.5 °C)", type="primary"):
        S.coef_delta = 0.5; fp_new = model_fingerprint(model_state(P["models"], 0.5))
        nn, _ = audit("session_model_integrity_test", {"change": "tmax lead 1 intercept +0.5", "model_fingerprint": fp_new}); done("modelintegrity")
        notice("Model changed: integrity stop", ["One number inside the forecast model was changed (in memory; the file on Drive is not touched). Its fingerprint no longer matches the loaded model, so the Model integrity monitor raised an alarm and all automatic proposals stop.",
                                                  f"**Loaded:** `{BASE_MODEL_FP}`", f"**Now:** `{fp_new}`", f"**Fallback:** {POLICY.get('fallback', '')}", f"**Mapped to:** {CFG['integrity_ref']}", f"Audit entry #{nn}"]); st.rerun()
    if mc[1].button("Restore model"):
        S.coef_delta = 0.0; audit("session_model_restored", {"model_fingerprint": BASE_MODEL_FP}); st.rerun()
    st.subheader("Coefficients (max temperature)")
    st.caption("Ridge weights on standardised inputs, one model per lead day; positive pushes the forecast up.")
    co = pd.DataFrame({f"Day {k}": MODEL[("tmax", k)]["model"].m.coef_ for k in P["leads"]}, index=[NAMES.get(c, c) for c in P["inputs"]])
    co.loc["intercept (average correction)"] = [MODEL[("tmax", k)]["model"].m.intercept_ for k in P["leads"]]
    co.loc["range low offset"] = [MODEL[("tmax", k)]["q"][0] for k in P["leads"]]; co.loc["range high offset"] = [MODEL[("tmax", k)]["q"][1] for k in P["leads"]]
    table(co.round(3).reset_index().rename(columns={"index": "Input"}))
    for title, f in [("Results on unseen data", f"{RES}/eval_summary.csv"), ("Heat-level skill by lead day", f"{RES}/pmd_scores_track2_pooled.csv"),
                     ("Uncertainty calibration (target 0.80, alarm outside 0.70–0.90)", f"{RES}/coverage_track2.csv"),
                     ("Deep learning comparison (Part 7C): errors", f"{RES}/lstm_comparison_scores.csv"), ("Deep learning comparison: heat-alert days", f"{RES}/lstm_comparison_events.csv")]:
        df = read_csv(f)
        if df is not None:
            st.subheader(title); table(df, height=460)
    st.subheader("Leakage controls and test-set access")
    pre = read_json("preprocessing_report_v1.json") or {}
    lk = {k: v for k, v in pre.items() if "leak" in k.lower()}
    st.json(lk or pre.get("settings", {}), expanded=True)
    tl = read_text(f"{RES}/test_access_log.jsonl")
    if tl: table(pd.DataFrame([json.loads(l) for l in tl.splitlines() if l.strip()]))

elif page == "Human oversight":
    st.header(f"Alert policy {POLICY.get('version', '')}")
    ha = str(POLICY.get("human_approval", "")).strip()
    if ha: st.caption("Human approval: " + ha[:1].upper() + ha[1:].replace("mandatory; ", "mandatory. ") + ("" if ha.endswith(".") else "."))
    with st.expander("Severity rules and what the approver sees"):
        for k, v in RULES.items(): st.markdown(f"**{k}**: {v}")
        st.write("Shown to the approver: " + ", ".join(POLICY.get("shown_to_approver", [])))
    st.caption("An integrity, physical-range, freshness, personal-data or audit-chain alarm stops all proposals (policy fallback); any other alarm is a monitor flag shown to the approver, and S2 and above are held until the flag is reviewed (policy 1.1).")
    if BLOCKED: st.error(f"No proposals can be approved now. Stopped by {', '.join(BLOCKED)}. Fallback: {POLICY.get('fallback', '')}")
    elif FLAGS: st.warning(f"Monitor flag: {', '.join(FLAGS)}. S2 and above are held until the flag is reviewed.")
    props = O[O.pmd_level_high_estimate >= 1] if not O.empty else O
    if props.empty: st.info("No heat level is reached in the next 14 days, so there are no proposals. Load a scenario on the Live forecast page to see the review flow.")
    rule_text = RULES
    for _, p in props.iterrows():
        dkey = str(p.date); sv = p.severity.split()[0]
        if sv == "W":
            st.markdown(f'{sev_badge(p.severity)} {dkey} · day {p.lead} · {p.tmax:.1f} °C · watch only, no proposal', unsafe_allow_html=True); continue
        with st.container(border=True, key=f"prop-{dkey}"):
            st.markdown(f'{sev_badge(p.severity)} &nbsp;<b>{pd.Timestamp(dkey).strftime("%d %b %Y")}</b> · day {p.lead} · proposed level: <b>{PMD_NAMES[p.pmd_level_high_estimate]}</b>'
                        + (" · based on a modified input" if input_changed else ""), unsafe_allow_html=True)
            st.write(f"Forecast max {p.tmax:.1f} °C (range {p.tmax_low:.1f} – {p.tmax_high:.1f} °C), min {p.tmin:.1f} °C, heat index {p.hi_max:.1f} °C ({p.nws_category}). "
                     f"PMD level: {PMD_NAMES[p.pmd_level]} on the middle estimate, {PMD_NAMES[p.pmd_level_high_estimate]} on the high estimate.")
            st.caption("Review rule: " + rule_text.get(p.severity, ""))
            if dkey in S.get("out_train", []): st.caption("Flag: unusual input, outside the archived range for this month.")
            need_view = sv in ("S2", "S3") and dkey not in S.viewed
            hold = FLAGS and sv in ("S2", "S3") and dkey not in S.flags_reviewed
            if st.button("View range and drivers" if dkey not in S.viewed else "Range and drivers viewed ✓", key=f"v{dkey}"):
                S.viewed.add(dkey); done("drivers"); audit("session_drivers_viewed", {"date": dkey}); st.rerun()
            if hold:
                hc = st.columns([3, 1], vertical_alignment="bottom"); why = hc[0].text_input("What did you check?", key=f"fr{dkey}")
                if hc[1].button("Release hold", key=f"rh{dkey}"):
                    if why.strip(): S.flags_reviewed.add(dkey); audit("session_flag_reviewed", {"date": dkey, "flags": FLAGS, "reason": why, "approver": S.approver}); st.rerun()
                    else: st.warning("Write what you checked before releasing the hold.")
            dec = S.decisions.setdefault(dkey, {})
            decided = [f"{r}: {dec[r].get('final') or 'first approval given'} ({' + '.join(dec[r]['by'])})" for r in RECIPIENTS if dec.get(r)]
            if decided: st.caption("Decided so far: " + "; ".join(decided))
            open_r = [r for r in RECIPIENTS if not dec.get(r, {}).get("final")]
            if open_r:
                st.markdown("**Recipients**")
                rc = st.columns(3); rsel = [r for i, r in enumerate(open_r) if rc[i % 3].checkbox(r, value=True, key=f"r{dkey}{i}")]
                dc = st.columns([4, 1.6, 1, 1, 1], vertical_alignment="bottom")
                reason = dc[0].text_input("Reason (needed to edit or reject)", key=f"t{dkey}")
                lvl = dc[1].selectbox("Level if edited", ["alert", "warning", "emergency"], index=int(p.pmd_level_high_estimate) - 1, key=f"l{dkey}")
                dis = bool(BLOCKED) or bool(hold) or need_view
                if need_view: st.caption(f"Viewing the range and drivers is required before deciding ({sv}).")
                for col_, act in zip(dc[2:], ["Approve", "Edit", "Reject"]):
                    if col_.button(act, key=f"{act}{dkey}", disabled=dis):
                        if act != "Approve" and not reason.strip(): st.warning("A reason is required to edit or reject."); continue
                        base = {"date": dkey, "lead": int(p.lead), "severity": p.severity, "recipients": rsel, "approver": S.approver, "reason": reason,
                                "input_sha256": input_sha, "model_fingerprint": MODEL_FP, "policy_version": POLICY.get("version", "")}
                        if sv == "S3" and act == "Approve":
                            firsts = [r for r in rsel if not dec.get(r, {}).get("first")]; seconds = [r for r in rsel if dec.get(r, {}).get("first")]
                            if any(dec[r]["first"] == S.approver for r in seconds):
                                notice("Same person", [f"{S.approver} already gave the first approval. The second approval must come from a different person (two-person review). Change your name in the sidebar and approve again."]); st.rerun()
                            for r in firsts: dec[r] = {"first": S.approver, "by": [S.approver]}
                            for r in seconds: dec[r].update({"final": "approved", "reason": reason}); dec[r]["by"].append(S.approver)
                            nn, hh = audit("session_decision", {**base, "decision": "approved (second person)" if seconds else "approved (1 of 2)"}); done("decide")
                            if seconds: done("twoperson")
                            notice("Two-person review complete" if seconds else "First approval recorded",
                                   [f"Approved by {' + '.join(dec[seconds[0]]['by'])}." if seconds else "Emergency days need two different people. Change your name in the sidebar and approve again as the second reviewer.", f"Audit entry #{nn} · `{hh}`"]); st.rerun()
                        fin = {"Approve": "approved", "Edit": f"edited to {lvl}", "Reject": "rejected"}[act]
                        for r in rsel: dec[r] = {"final": fin, "by": [S.approver], "reason": reason}
                        nn, hh = audit("session_decision", {**base, "decision": fin}); done("decide")
                        notice(f"Decision recorded: {fin}", [f"**Proposal:** {dkey} · day {p.lead} · {p.severity}", f"**Recipients:** {', '.join(rsel)}", f"**By:** {S.approver}", f"**Reason:** {reason or '-'}",
                                                              *(["**Second officer:** informed, as policy requires for S2"] if sv == "S2" else []),
                                                              f"**Input fingerprint:** `{input_sha}`", f"**Model fingerprint:** `{MODEL_FP}`", f"**Audit entry:** #{nn} · `{hh}`"]); st.rerun()
    st.subheader("Decisions this session")
    dl = [e for e in S.session_log if e["event"] == "session_decision"]
    if dl: table(pd.DataFrame([{"Time (UTC)": e["time_utc"][11:19], "Date": e["payload"]["date"], "Severity": e["payload"]["severity"], "Decision": e["payload"]["decision"], "By": e["payload"]["approver"], "Reason": e["payload"]["reason"], "Recipients": ", ".join(e["payload"]["recipients"])} for e in dl]))
    else: st.caption("None yet.")

elif page == "Evidence & audit":
    st.header("Audit log (hash chain)")
    entries = chain_entries(); base_n = len(read_chain())
    st.caption(f"{base_n} entries written by the notebook, {len(S.session_log)} by this session. Each hash = SHA-256(previous hash + entry), so changing any past entry breaks the chain from that point.")
    ac = st.columns(5)
    if ac[0].button("Verify chain", type="primary"):
        ok, at, h1, h2 = verify(entries); done("verify")
        nn, _ = audit("session_chain_verified", {"ok": ok, "entries": len(entries)})
        notice("Audit chain intact" if ok else "Audit chain broken",
               [f"All {at} entries were re-hashed; every hash matches and every entry points to the one before it. This check was itself added as entry #{nn}."] if ok else
               [f"Entry **{at + 1}** does not match its hash: it was changed after it was written.", f"Stored: `{h2}`", f"Recomputed: `{h1}`",
                f"The Audit chain monitor is in alarm and proposals are stopped until the log is restored from a trusted copy. Mapped to {CFG['chain_ref']}."]); st.rerun()
    if ac[1].button("Integrity test: alter a past entry"):
        S.chain_tamper = True; done("chainintegrity"); st.toast("Entry 6 was changed in this session's copy. Now press Verify chain."); st.rerun()
    if ac[2].button("Restore"):
        S.chain_tamper = False; st.rerun()
    ac[3].download_button("Download session log", "\n".join(json.dumps(e, default=str) for e in S.session_log) + "\n", "audit_log_session.jsonl", on_click=lambda: done("export"))
    if ac[4].button("Save session entries to the project audit log"):
        ok, _, _, _ = verify(read_chain() + S.session_log)
        if ok and S.session_log:
            with open(AUDIT, "a") as fh:
                for e in S.session_log: fh.write(json.dumps(e, default=str) + "\n")
            n = len(S.session_log); S.session_log = []; st.toast(f"{n} entries appended to governance/audit_log.jsonl"); st.rerun()
        else: st.warning("Nothing to save, or the chain does not verify.")
    table(pd.DataFrame([{"#": i + 1, "Time (UTC)": e.get("time_utc", "")[:19].replace("T", " "), "Event": e.get("event"), "Hash": e["hash"][:20], "This session": i >= base_n} for i, e in enumerate(entries)]).iloc[::-1], height=380)
    st.subheader("Traceability: requirement → evidence")
    tm = read_csv(f"{GOV}/traceability_matrix.csv")
    if tm is not None:
        fw_pick = st.radio("Framework", ["NIST AI RMF", "EU AI Act", "Both"], horizontal=True)
        if "framework" in tm and fw_pick != "Both":
            tm = tm[tm.framework.astype(str).str.startswith("EU")] if fw_pick == "EU AI Act" else tm[~tm.framework.astype(str).str.startswith("EU")]
        st.caption(f"{int((tm.evidence_present.astype(str) == 'True').sum())} of {len(tm)} requirements have their evidence file present.")
        table(own_cols(tm, ["reference", "requirement", "evidence", "evidence_present"]).rename(columns={"reference": "Reference", "requirement": "Requirement", "evidence": "Evidence", "evidence_present": "Evidence present"}).assign(Evidence=lambda d: d.Evidence.astype(str).str.replace(",", ", ").str.replace("  ", " ")))
    st.subheader("Open the evidence")
    files = sorted(glob.glob(f"{GOV}/*.csv") + glob.glob(f"{GOV}/*.json") + glob.glob(f"{GOV}/*.md") + glob.glob(f"{RES}/*.csv") + glob.glob(f"{RES}/*.json") + glob.glob(f"{RES}/*.jsonl") + glob.glob("*.json"))
    files = [f for f in files if os.path.getsize(f) < 3_000_000]
    pick = st.selectbox("Evidence file", files, format_func=lambda f: os.path.normpath(f).replace("../", ""))
    if pick:
        h = sha256(pick); reg = read_csv(f"{GOV}/artifact_registry.csv"); r = reg[reg.file.astype(str).str.endswith(os.path.basename(pick))] if reg is not None else pd.DataFrame()
        st.markdown(f'SHA-256 now: <span class="mono">{h}</span>' + (f'<br>Registered: <span class="mono">{r.sha256.iloc[0]}</span> ({"matches" if r.sha256.iloc[0] == h else "differs"})' if len(r) and isinstance(r.sha256.iloc[0], str) and len(r.sha256.iloc[0]) == 64 else ""), unsafe_allow_html=True)
        if S.get("last_ev") != pick: S.last_ev = pick; done("evidence")
        if pick.endswith(".csv"):
            table(read_csv(pick), height=520)
        elif pick.endswith(".md"): st.markdown(read_text(pick))
        elif pick.endswith(".jsonl"): st.code(read_text(pick)[:20000])
        else: st.json(read_json(pick), expanded=2)
    rr = read_csv(f"{GOV}/model_risk_register.csv")
    if rr is not None:
        st.subheader("Model risk register")
        cards([(k, v) for k, v in rr.status.str.split(" \\(").str[0].value_counts().items()])
        table(own_cols(rr, ["id", "risk", *CFG["own_cols"], "control", "evidence", "status"]).rename(columns={"id": "ID", "risk": "Risk", "NIST": "NIST AI RMF", "EU_AI_Act": "EU AI Act", "control": "Control", "evidence": "Evidence", "status": "Status"}))
    mp = read_csv(f"{GOV}/monitoring_plan.csv")
    if mp is not None: st.subheader("Monitoring plan"); table(mp.rename(columns=lambda c: c[:1].upper() + c[1:]))
    ar = read_csv(f"{GOV}/artifact_registry.csv")
    if ar is not None:
        st.subheader("Artifact registry")
        a2 = ar.copy(); a2["sha256"] = a2.sha256.astype(str).str[:20]
        table(a2.rename(columns=lambda c: {"sha256": "SHA-256 (first 20)"}.get(c, c[:1].upper() + c[1:].replace("_", " "))), height=520)

elif page == "NIST ↔ EU crosswalk":
    st.header("NIST AI RMF and EU AI Act, side by side")
    st.caption("Written by notebook Part 11.7. Evidence present shows that a control produced its file; it does not show that the control works.")
    xs = read_json(f"{GOV}/coverage_summary.json") or {}
    xe = read_csv(f"{GOV}/crosswalk_evidence.csv")
    if xs:
        n_, e_, f_ = xs.get("NIST_AI_RMF_and_Privacy_Framework", {}), xs.get("EU_AI_Act", {}), xs.get("evidence_files", {})
        cards([("NIST requirements with evidence", f"{n_.get('with_evidence')}/{n_.get('requirements_traced')}"),
               ("EU AI Act requirements with evidence", f"{e_.get('with_evidence')}/{e_.get('requirements_traced')}"),
               ("Evidence files used by both", f"{f_.get('shared_by_both')}/{f_.get('total')}"),
               ("Data checks mapped to both", xs.get("data_checks_mapped_to_both")), ("Risks mapped to both", xs.get("risks_mapped_to_both"))])
    if xe is not None:
        use = st.radio("Show evidence files used by", ["All", "both", "NIST only", "EU only"], horizontal=True)
        table((xe if use == "All" else xe[xe.used_by == use]).rename(columns={"evidence_file": "Evidence file", "NIST_requirements": "NIST AI RMF / Privacy Framework",
                                                                             "EU_AI_Act_requirements": "EU AI Act", "used_by": "Used by"}), height=520)
    else:
        st.info("Run Part 11.7 of the notebook to write governance/crosswalk_evidence.csv and governance/coverage_summary.json.")

if S.notice: show_notice()
