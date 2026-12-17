"""
Paper tables from the offline / online estimation output (estimate.py, collect_estimate.py).

The tables of panda_phypush2/make_result_tables.py, rebuilt for the estimates CSVs that
online_estimation.OnlineEstimator writes:

READS   data_estimate_offline/estimates/gripper_<closed|opened|both>/<pair>/estimates_<session>.csv
        (one row per push and estimator: variant, backend, m_est, mu_est, m_gt, mu_gt,
        gripper_closed, trial, timestamp, push_angle_deg, obj_surface_pair, ...)
WRITES  data_estimate_offline/tables/gripper_<closed|opened>/
            table_est_full<tag>.tex / .csv          Top-N Est +/- Est STD (Raw Error)
            table_nrmse_full<tag>.tex / .csv        NRMSE +/- STD
            table_est_full_joint<tag>.tex / .csv    the same, Top-N ranked jointly
            table_nrmse_full_joint<tag>.tex / .csv
            table_trials<tag>.tex / .csv            raw per-push estimates, m and mu stacked
            table_wins<tag>.txt                     bold-count summary
            trial_figs/trials_<pair><tag>.png       estimates / |error| / NRMSE per push
            sessions<tag>.txt                       which estimate session fed each pair

<tag> = "_top<TOP_NUM>" + "_excl_m93.9_p63.2" when angles are excluded + TABLE_TAG.
One table set per gripper state: a push is tabulated under the state it was pushed with
(the estimates of a gripper_both session are split by their gripper_closed column).

Differences from the panda_phypush2 version: no collection roots, calibration,
displacement correction, velocity-smoothing or inertia-scale runs (none exist for these
models), and no estimate smoothing (each push is one estimate). A method is
'<variant>_transformer' (PhyPush) or '<variant>_diffusion' (ProPPush).

USAGE  (from ~/fr3_ws)
    python -m active_proppush.make_result_tables
    TOP_NUM=5 python -m active_proppush.make_result_tables
    GRIPPERS=closed METHODS="vel_only_transformer vel_only_diffusion" TABLE_TAG=velonly \\
        python -m active_proppush.make_result_tables
    EXCLUDE_ANGLES="-126 126" python -m active_proppush.make_result_tables
    SESSIONS=all python -m active_proppush.make_result_tables        # every session pooled
    SESSIONS="offline-20261217-115749" python -m active_proppush.make_result_tables
    EST_ROOT=active_proppush/data_estimate_contact/estimates python -m active_proppush.make_result_tables

ENV
    TOP_NUM (1)          best pushes per (pair, method) the estimate table averages
    NRMSE_MODE (range)   range: |err| / REAL_*_RANGE (consts);  gt: |err| / ground truth
    NRMSE_TOP_ONLY (1)   NRMSE over the same Top-N (1) or over every push (0)
    JOINT_TABLES (1)     also the jointly ranked pair of tables
    EXCLUDE_ANGLES       push angles to drop (deg, matched within ANGLE_TOL = 0.05)
    METHODS              columns to keep (method tags), in that order
    ONLY_LABELLED_METHODS (1)  only methods in METHOD_LABEL
    GRIPPERS ("closed opened")  which gripper states get a table set
    SESSIONS (latest)    latest: per pair, the newest estimates file; all: every file;
                         or a list of session names
    EST_ROOT, OUT_ROOT   input and output roots
    TABLE_TAG            a word appended to every file name (selects nothing)
    TRIAL_FONT, TRIAL_SHORT_LABELS, TRIAL_GROUP_DOMAIN, TRIAL_FIGS (1)
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .consts import G, REAL_M_RANGE, REAL_MU_RANGE, REAL_FRIC_RANGE

HERE = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# CONFIGURATION
# ==========================================
EST_ROOT = os.path.expanduser(os.environ.get(
    "EST_ROOT", os.path.join(HERE, "data_estimate_offline", "estimates")))
OUT_ROOT = os.path.expanduser(os.environ.get(
    "OUT_ROOT", os.path.join(HERE, "data_estimate_offline", "tables")))
TOP_NUM = int(os.environ.get("TOP_NUM", 1))
NRMSE_MODE = os.environ.get("NRMSE_MODE", "range")
if NRMSE_MODE not in ("range", "gt"):
    raise SystemExit(f"NRMSE_MODE must be range|gt, got {NRMSE_MODE!r}")
NRMSE_TOP_ONLY = bool(int(os.environ.get("NRMSE_TOP_ONLY", 1)))
JOINT_TABLES = bool(int(os.environ.get("JOINT_TABLES", 1)))
ONLY_LABELLED_METHODS = bool(int(os.environ.get("ONLY_LABELLED_METHODS", 1)))
GRIPPERS = os.environ.get("GRIPPERS", "closed opened").split()
SESSIONS = os.environ.get("SESSIONS", "latest").split()
TRIAL_FONT = os.environ.get("TRIAL_FONT", r"\footnotesize")
TRIAL_SHORT_LABELS = bool(int(os.environ.get("TRIAL_SHORT_LABELS", 1)))
TRIAL_GROUP_DOMAIN = bool(int(os.environ.get("TRIAL_GROUP_DOMAIN", 1)))
TRIAL_FIGS = bool(int(os.environ.get("TRIAL_FIGS", 1)))
TABLE_TAG = os.environ.get("TABLE_TAG", "").strip()
if TABLE_TAG and not TABLE_TAG.startswith("_"):
    TABLE_TAG = "_" + TABLE_TAG

for _k in ("EXCLUDE_ANGLE", "EXCLUDED_ANGLES", "EXCLUDE_ANGELS"):
    if _k in os.environ and "EXCLUDE_ANGLES" not in os.environ:
        print(f"[WARNING] {_k} is set but ignored; did you mean EXCLUDE_ANGLES?")
_env_excl = os.environ.get("EXCLUDE_ANGLES")
EXCLUDE_ANGLES = ([float(x) for x in _env_excl.replace(",", " ").split()] or None
                  if _env_excl is not None else None)
ANGLE_TOL = float(os.environ.get("ANGLE_TOL", 0.05))
FILTER_NOTES = {}

OBJECT_DISPLAY = {"cube": "Plastic cube", "tincan": "Tin can", "placon": "Plastic container",
                  "container": "Plastic container", "woodenbox": "Wooden box"}
SURFACE_DISPLAY = {"rubber": "Rubber", "woodrough": "Wood rough", "woodsmooth": "Wood smooth"}
DOMAIN_DISPLAY = {}
DOMAIN_RE = re.compile(r"^(?P<obj>[A-Za-z]+)(?P<m>[\d.]*)[-_](?P<surf>[A-Za-z]+)"
                       r"(?:_(?P<mu>[\d.]+))?$")
# Objects the estimator was trained on (the simulation pushes a 0.15 m cube only).
SEEN_OBJECTS = {"Plastic cube"}

METHOD_LABEL = {
    "vel_only_transformer":          r"PhyPush (vel only)",
    "vel_manip_cond_transformer":    r"PhyPush ($w$ cond)",
    "vel_dirmanip_cond_transformer": r"PhyPush ($w_{dir}$ cond)",
    "vel_manip_seq_transformer":     r"PhyPush ($w$ seq)",
    "vel_dirmanip_seq_transformer":  r"PhyPush ($w_{dir}$ seq)",
    "vel_osim_seq_transformer":      r"PhyPush ($\Lambda$ seq)",
    "vel_eff_seq_transformer":       r"PhyPush ($m_{eff}$ seq)",
    "vel_only_diffusion":            r"ProPPush (vel only)",
    "vel_manip_cond_diffusion":      r"ProPPush ($w$ cond)",
    "vel_dirmanip_cond_diffusion":   r"ProPPush ($w_{dir}$ cond)",
    "vel_manip_seq_diffusion":       r"ProPPush ($w$ seq)",
    "vel_dirmanip_seq_diffusion":    r"ProPPush ($w_{dir}$ seq)",
    "vel_osim_seq_diffusion":        r"ProPPush ($\Lambda$ seq)",
    "vel_eff_seq_diffusion":         r"ProPPush ($m_{eff}$ seq)",
}
METHOD_SHORT = {
    "vel_only_transformer":          r"T vel",
    "vel_manip_cond_transformer":    r"T $w$ c",
    "vel_dirmanip_cond_transformer": r"T $w_{d}$ c",
    "vel_manip_seq_transformer":     r"T $w$ s",
    "vel_dirmanip_seq_transformer":  r"T $w_{d}$ s",
    "vel_osim_seq_transformer":      r"T $\Lambda$ s",
    "vel_eff_seq_transformer":       r"T $m_{e}$ s",
    "vel_only_diffusion":            r"D vel",
    "vel_manip_cond_diffusion":      r"D $w$ c",
    "vel_dirmanip_cond_diffusion":   r"D $w_{d}$ c",
    "vel_manip_seq_diffusion":       r"D $w$ s",
    "vel_dirmanip_seq_diffusion":    r"D $w_{d}$ s",
    "vel_osim_seq_diffusion":        r"D $\Lambda$ s",
    "vel_eff_seq_diffusion":         r"D $m_{e}$ s",
}
METHOD_ORDER = list(METHOD_LABEL)
SHORT_LABEL_LEGEND = (r"Columns: T = PhyPush (transformer), D = ProPPush (diffusion); "
                      r"c = conditioning token, s = input channel; $w$ manipulability, "
                      r"$w_{d}$ directional, $\Lambda$ operational-space inertia, "
                      r"$m_{e}$ effective mass.")

METRICS = [
    ("m",      "m_est",      "m_gt",      "abs_mass_err",   REAL_M_RANGE),
    ("mu",     "mu_est",     "mu_gt",     "abs_mu_err",     REAL_MU_RANGE),
    ("fric_f", "fric_f_est", "fric_f_gt", "abs_fric_f_err", REAL_FRIC_RANGE),
]
TRIAL_QUANTITIES = (("m", "m_gt", "m_est", r"$m$ [kg]", 3),
                    ("mu", "mu_gt", "mu_est", r"$\mu$", 4))
TRIAL_RANGES = {"m": REAL_M_RANGE, "mu": REAL_MU_RANGE}
TRIAL_FIG_METRICS = (("m", "Mass", "kg", REAL_M_RANGE), ("mu", r"$\mu$", "", REAL_MU_RANGE))


# ==========================================
# NAMES
# ==========================================
def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def method_label(tag):
    return METHOD_LABEL.get(tag, tex_escape(tag))


def method_label_short(tag):
    return METHOD_SHORT.get(tag, method_label(tag)) if TRIAL_SHORT_LABELS else method_label(tag)


def display_domain(domain):
    if domain in DOMAIN_DISPLAY:
        return DOMAIN_DISPLAY[domain]
    m = DOMAIN_RE.match(domain)
    if m:
        return (OBJECT_DISPLAY.get(m.group("obj").lower(), m.group("obj").title()),
                SURFACE_DISPLAY.get(m.group("surf").lower(), m.group("surf").title()))
    return domain, ""


def _sorted_exclusions():
    return sorted(EXCLUDE_ANGLES) if EXCLUDE_ANGLES else []


def exclusion_suffix():
    angs = _sorted_exclusions()
    return ("_excl_" + "_".join(f"{'m' if a < 0 else 'p'}{abs(a):.1f}" for a in angs)
            if angs else "")


def exclusion_text():
    return ";".join(f"{a:+.1f}" for a in _sorted_exclusions())


def settings_suffix():
    return f"_top{TOP_NUM}{exclusion_suffix()}{TABLE_TAG}"


def settings_title_inner(gripper):
    s = f"gripper {gripper}, one estimate per push"
    angs = _sorted_exclusions()
    if angs:
        s += ", excluding " + ", ".join(f"${a:+.1f}^\\circ$" for a in angs)
    return s


def exclusion_caption():
    if not EXCLUDE_ANGLES:
        return ""
    n_drop = sum(v.get("n_dropped", 0) for v in FILTER_NOTES.values())
    n_tot = sum(v.get("n_before", 0) for v in FILTER_NOTES.values())
    return (f". The excluded push angles remove {n_drop} of {n_tot} pushes "
            f"({100.0 * n_drop / max(n_tot, 1):.1f}\\%).")


# ==========================================
# LOAD
# ==========================================
def method_tag(variant, backend):
    """'<variant>_transformer' or '<variant>_diffusion'."""
    v = str(variant)
    if v.endswith("_diffusion") or str(backend) == "diffusion":
        return (v[: -len("_diffusion")] if v.endswith("_diffusion") else v) + "_diffusion"
    return v + "_transformer"


def find_files():
    """[(path, gripper_dir, pair, session)], with SESSIONS applied per pair."""
    files = []
    for p in glob.glob(os.path.join(EST_ROOT, "gripper_*", "*", "estimates_*.csv")):
        m = re.match(r"estimates_(.+)\.csv$", os.path.basename(p))
        if not m:
            continue
        pair_dir = os.path.dirname(p)
        files.append((p, os.path.basename(os.path.dirname(pair_dir)),
                      os.path.basename(pair_dir), m.group(1)))
    if SESSIONS == ["all"]:
        return files
    if SESSIONS == ["latest"]:
        newest = {}
        for f in files:
            key = (f[1], f[2])
            if key not in newest or os.path.getmtime(f[0]) > os.path.getmtime(newest[key][0]):
                newest[key] = f
        return sorted(newest.values())
    return sorted(f for f in files if f[3] in SESSIONS)


def load_all():
    files = find_files()
    if not files:
        raise SystemExit(f"No estimates_*.csv under {EST_ROOT} (SESSIONS={SESSIONS}).")
    parts = []
    for path, gdir, pair, session in files:
        df = pd.read_csv(path)
        df["session_file"] = session
        df["gripper_dir"] = gdir
        df["pair_folder"] = pair
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    ok = df["m_est"].notna() & df["mu_est"].notna()
    if "error" in df:
        ok &= df["error"].isna() | (df["error"].astype(str).str.strip() == "")
    n_bad = int((~ok).sum())
    if n_bad:
        print(f"  [note] {n_bad} row(s) with an estimation error left out")
    df = df[ok].copy()
    df["method"] = [method_tag(v, b) for v, b in zip(df["variant"], df.get("backend", ""))]
    df["domain"] = df["obj_surface_pair"].astype(str)
    df["run"] = [f"trial{int(t)}_{ts}" for t, ts in zip(df["trial"], df["timestamp"])]
    # one estimate per (pair, push, method): a push estimated in two pooled sessions
    # (SESSIONS=all) would otherwise count twice
    dup = df.duplicated(["domain", "run", "gripper_closed", "method"], keep="last")
    if dup.any():
        print(f"  [note] {int(dup.sum())} duplicate (push, method) row(s) from repeated "
              f"sessions; the newest file's row kept")
        df = df[~dup]
    return df, files


def filter_angles(df, tag):
    if not EXCLUDE_ANGLES:
        return df, {"n_before": len(df), "n_after": len(df), "n_dropped": 0}
    ang = df["push_angle_deg"].values
    mask = np.zeros(len(df), bool)
    per = {}
    for a in EXCLUDE_ANGLES:
        hit = np.abs(ang - a) <= ANGLE_TOL
        per[a] = int(hit.sum())
        mask |= hit
    kept = df[~mask].copy()
    return kept, {"n_before": len(df), "n_after": len(kept), "n_dropped": len(df) - len(kept),
                  "per_angle": per}


def method_frames(df):
    """{method: DataFrame} for one gripper state, columns as the old detail files."""
    tags = list(dict.fromkeys(df["method"]))
    if ONLY_LABELLED_METHODS:
        skipped = [t for t in tags if t not in METHOD_LABEL]
        if skipped:
            print(f"  [note] not in METHOD_LABEL, skipped: {skipped}")
        tags = [t for t in tags if t in METHOD_LABEL]
    want = os.environ.get("METHODS")
    if want:
        missing = [w for w in want.split() if w not in tags]
        if missing:
            print(f"  [warn] requested but not found: {missing}")
        tags = [w for w in want.split() if w in tags]
    else:
        tags.sort(key=lambda t: (METHOD_ORDER.index(t) if t in METHOD_ORDER else 99, t))
    data = {}
    FILTER_NOTES.clear()
    for t in tags:
        sub = df[df["method"] == t][["domain", "run", "trial", "push_angle_deg", "m_gt",
                                     "mu_gt", "m_est", "mu_est", "session_file"]].copy()
        sub, FILTER_NOTES[t] = filter_angles(sub, t)
        sub["fric_f_gt"] = sub["m_gt"] * sub["mu_gt"] * G
        sub["fric_f_est"] = sub["m_est"] * sub["mu_est"] * G
        for a, b, out in (("m_est", "m_gt", "abs_mass_err"), ("mu_est", "mu_gt", "abs_mu_err"),
                          ("fric_f_est", "fric_f_gt", "abs_fric_f_err")):
            sub[out] = (sub[a] - sub[b]).abs()
        data[t] = sub.reset_index(drop=True)
    return tags, data


# ==========================================
# CELLS
# ==========================================
def joint_err(sub):
    return 0.5 * (sub["abs_mass_err"].astype(float) / REAL_M_RANGE
                  + sub["abs_mu_err"].astype(float) / REAL_MU_RANGE)


def top_subset(sub, err_c, joint=False):
    n = min(TOP_NUM, len(sub))
    if n == 0:
        return sub
    return sub.loc[joint_err(sub).nsmallest(n).index] if joint else sub.nsmallest(n, err_c)


def est_cell(sub, est_c, gt_c, err_c, joint=False):
    if len(sub) == 0:
        return None
    top = top_subset(sub, err_c, joint)
    est = top[est_c].values.astype(float)
    gt = float(top[gt_c].iloc[0])
    mean = float(np.mean(est))
    return {"mean": mean, "std": float(np.std(est)), "raw": mean - gt,
            "abs_raw": abs(mean - gt), "n": len(top)}


def nrmse_cell(sub, est_c, gt_c, err_c, rng, joint=False):
    if len(sub) == 0:
        return None
    use = top_subset(sub, err_c, joint) if NRMSE_TOP_ONLY else sub
    est = use[est_c].values.astype(float)
    gt = use[gt_c].values.astype(float)
    denom = rng if NRMSE_MODE == "range" else np.maximum(np.abs(gt), 1e-9)
    n = np.abs(est - gt) / denom
    return {"mean": float(np.mean(n)), "std": float(np.std(n)), "abs_raw": float(np.mean(n)),
            "n": len(use)}


def build_rows(methods, data, joint=False):
    domains = sorted({d for m in methods for d in data[m]["domain"].unique()})
    rows = []
    for dom in domains:
        obj, surf = display_domain(dom)
        ref = next((data[m][data[m]["domain"] == dom] for m in methods
                    if (data[m]["domain"] == dom).any()), None)
        if ref is None:
            continue
        m_gt, mu_gt = float(ref["m_gt"].iloc[0]), float(ref["mu_gt"].iloc[0])
        row = {"domain": dom, "object": obj, "surface": surf, "m_gt": m_gt, "mu_gt": mu_gt,
               "fric_gt": m_gt * mu_gt * G, "seen": obj in SEEN_OBJECTS, "est": {},
               "nrmse": {}}
        for m in methods:
            sub = data[m][data[m]["domain"] == dom]
            row["est"][m] = {k: est_cell(sub, e, g, err, joint) for k, e, g, err, _ in METRICS}
            row["nrmse"][m] = {k: nrmse_cell(sub, e, g, err, rng, joint)
                               for k, e, g, err, rng in METRICS}
        rows.append(row)
    return rows


def best_method(row, table, metric, methods):
    vals = {m: row[table][m][metric] for m in methods if row[table][m][metric] is not None}
    return min(vals, key=lambda m: vals[m]["abs_raw"]) if vals else None


# ==========================================
# LATEX / CSV
# ==========================================
def fmt_est(c, bold):
    if c is None:
        return "--"
    s = f"{c['mean']:.3f}$\\pm${c['std']:.3f}({c['raw']:+.3f})"
    return f"\\textbf{{{s}}}" if bold else s


def fmt_nrmse(c, bold):
    if c is None:
        return "--"
    s = f"{c['mean']:.3f}$\\pm${c['std']:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


def write_latex(rows, methods, table, path, caption, label):
    caption = caption + exclusion_caption()
    n_m = len(methods)
    fmt = fmt_est if table == "est" else fmt_nrmse
    L = [r"\begin{table*}[t]", r"    \centering", f"    \\caption{{{caption}}}",
         f"    \\label{{{label}}}", r"    \vspace{2mm}", r"    \resizebox{\textwidth}{!}{",
         f"    \\begin{{tabular}}{{{'l l c ' + ' '.join(['c c c'] * n_m)}}}", r"        \toprule"]
    head = (r"        \multirow{2}{*}{\textbf{Object}} & \multirow{2}{*}{\textbf{Surface}} & "
            r"\multirow{2}{*}{\textbf{GT ($m$ / $\mu$ / $F_{\text{fric}}$)}}")
    for m in methods:
        head += f" & \\multicolumn{{3}}{{c}}{{\\textbf{{{method_label(m)}}}}}"
    L.append(head + r" \\")
    L.append("        " + " ".join(f"\\cmidrule(lr){{{4 + 3 * i}-{6 + 3 * i}}}"
                                   for i in range(n_m)))
    L.append("        & & " + "".join(r" & \textbf{$m$} & \textbf{$\mu$} & "
                                      r"\textbf{$F_{\text{fric}}$}" for _ in methods) + r" \\")
    L.append(r"        \midrule")
    for seen, heading in ((True, "Seen Object"), (False, "Unseen Objects")):
        group = [r for r in rows if r["seen"] == seen]
        if not group:
            continue
        L.append(f"        \\multicolumn{{{3 + 3 * n_m}}}{{l}}{{\\textbf{{{heading}}}}} \\\\")
        L.append(r"        \midrule")
        for r in group:
            cells = [tex_escape(r["object"]), tex_escape(r["surface"]),
                     f"{r['m_gt']:.3f} / {r['mu_gt']:.4f} / {r['fric_gt']:.2f}"]
            for m in methods:
                for key, *_ in METRICS:
                    cells.append(fmt(r[table][m][key],
                                     bold=(best_method(r, table, key, methods) == m)))
            L.append("        " + " & ".join(cells) + r" \\")
        L.append(r"        \midrule")
    if L[-1] == r"        \midrule":
        L.pop()
    L += [r"        \bottomrule", r"    \end{tabular}", r"    }", r"\end{table*}"]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"  {path}")


def write_csv(rows, methods, table, path, sessions, joint=False):
    recs = []
    for r in rows:
        rec = {"object": r["object"], "surface": r["surface"], "domain": r["domain"],
               "seen": r["seen"], "m_gt": r["m_gt"], "mu_gt": r["mu_gt"],
               "fric_gt": round(r["fric_gt"], 4)}
        for m in methods:
            for key, *_ in METRICS:
                c = r[table][m][key]
                pre = f"{m}__{key}"
                if c is None:
                    rec[f"{pre}__mean"] = rec[f"{pre}__std"] = np.nan
                    if table == "est":
                        rec[f"{pre}__raw_err"] = np.nan
                    rec[f"{pre}__n"] = 0
                else:
                    rec[f"{pre}__mean"] = round(c["mean"], 5)
                    rec[f"{pre}__std"] = round(c["std"], 5)
                    if table == "est":
                        rec[f"{pre}__raw_err"] = round(c["raw"], 5)
                    rec[f"{pre}__n"] = c["n"]
                    rec[f"{pre}__best"] = int(best_method(r, table, key, methods) == m)
        rec["sessions"] = ";".join(sessions.get(r["domain"], []))
        recs.append(rec)
    out = pd.DataFrame(recs)
    out["excluded_angles"] = exclusion_text()
    out["top_num"] = TOP_NUM
    out["rank_mode"] = "joint_mean" if joint else "per_quantity"
    out["nrmse_mode"] = NRMSE_MODE
    out.to_csv(path, index=False)
    print(f"  {path}")


# ==========================================
# PER-TRIAL TABLE AND FIGURES
# ==========================================
def trial_nrmse_pct(row, value):
    gt = row["gt"]
    if not (np.isfinite(value) and np.isfinite(gt)):
        return np.nan
    denom = TRIAL_RANGES.get(row["quantity"], np.nan) if NRMSE_MODE == "range" else max(abs(gt), 1e-9)
    return 100.0 * abs(value - gt) / denom if np.isfinite(denom) and denom > 0 else np.nan


def build_trial_rows(methods, data):
    index = {}
    for m in methods:
        for _, r in data[m].iterrows():
            key = (r["domain"], r["run"])
            e = index.setdefault(key, {"domain": r["domain"], "run": r["run"],
                                       "trial": int(r["trial"]),
                                       "angle": float(r["push_angle_deg"]), "gt": {}, "est": {}})
            for q, gt_c, est_c, _, _ in TRIAL_QUANTITIES:
                e["gt"][q] = float(r[gt_c])
                e["est"].setdefault(q, {})[m] = float(r[est_c])
    rows = []
    for key in sorted(index, key=lambda k: (k[0], index[k]["trial"], k[1])):
        e = index[key]
        for q, _, _, label, dec in TRIAL_QUANTITIES:
            rows.append({"domain": e["domain"], "run": e["run"], "trial": e["trial"],
                         "angle": e["angle"], "quantity": q, "label": label, "decimals": dec,
                         "gt": e["gt"].get(q, np.nan), "est": e["est"].get(q, {})})
    return rows


def best_in_trial_row(row, methods):
    vals = {m: row["est"].get(m, np.nan) for m in methods}
    vals = {m: v for m, v in vals.items() if np.isfinite(v)}
    if not vals or not np.isfinite(row["gt"]):
        return None
    return min(vals, key=lambda m: abs(vals[m] - row["gt"]))


def write_trial_latex(rows, methods, path, caption, label):
    n_m = len(methods)
    lead = "" if TRIAL_GROUP_DOMAIN else r"\textbf{Object / Surface} & "
    head = ("    " + lead + r"\textbf{Trial} & \textbf{Angle} & \textbf{Qty} & \textbf{GT}"
            + "".join(f" & \\textbf{{{method_label_short(m)}}}" for m in methods) + r" \\")
    L = [r"% requires \usepackage{longtable} and \usepackage{booktabs}",
         (TRIAL_FONT + "%") if TRIAL_FONT else "",
         r"\begin{longtable}{" + ("" if TRIAL_GROUP_DOMAIN else "l ") + "r r l r "
         + " ".join(["r"] * n_m) + "}",
         f"    \\caption{{{caption}}} \\label{{{label}}} \\\\",
         r"    \toprule", head, r"    \midrule", r"    \endfirsthead",
         r"    \toprule", head, r"    \midrule", r"    \endhead",
         r"    \bottomrule", r"    \endfoot"]
    n_cols = (4 if TRIAL_GROUP_DOMAIN else 5) + n_m
    last = None
    for r in rows:
        obj, surf = display_domain(r["domain"])
        if r["domain"] != last:
            if last is not None:
                L.append(r"    \midrule")
            if TRIAL_GROUP_DOMAIN:
                L.append(f"    \\multicolumn{{{n_cols}}}{{l}}{{\\textbf{{"
                         f"{tex_escape(obj + ' / ' + surf)}}}}} \\\\")
        last = r["domain"]
        dec = r["decimals"]
        best = best_in_trial_row(r, methods)
        cells = ([] if TRIAL_GROUP_DOMAIN else [tex_escape(f"{obj} / {surf}")]) + [
            f"{r['trial']}", f"{r['angle']:+.1f}", r["label"], f"{r['gt']:.{dec}f}"]
        for m in methods:
            v = r["est"].get(m, np.nan)
            if not np.isfinite(v):
                cells.append("--")
                continue
            txt = f"{v:.{dec}f} ({abs(v - r['gt']):.{dec}f}, {trial_nrmse_pct(r, v):.1f}\\%)"
            cells.append(f"\\textbf{{{txt}}}" if m == best else txt)
        L.append("    " + " & ".join(cells) + r" \\")
    L.append(r"\end{longtable}")
    if TRIAL_FONT:
        L.append(r"\normalsize")
    with open(path, "w") as f:
        f.write("\n".join(l for l in L if l != "") + "\n")
    print(f"  {path}")


def write_trial_csv(rows, methods, path):
    recs = []
    for r in rows:
        obj, surf = display_domain(r["domain"])
        rec = {"domain": r["domain"], "object": obj, "surface": surf, "run": r["run"],
               "trial": r["trial"], "push_angle_deg": round(r["angle"], 2),
               "quantity": r["quantity"], "gt": round(r["gt"], 6)}
        best = best_in_trial_row(r, methods)
        for m in methods:
            v = r["est"].get(m, np.nan)
            rec[f"{m}__est"] = round(v, 6) if np.isfinite(v) else ""
            rec[f"{m}__abs_err"] = round(abs(v - r["gt"]), 6) if np.isfinite(v) else ""
            nr = trial_nrmse_pct(r, v)
            rec[f"{m}__nrmse_pct"] = round(nr, 4) if np.isfinite(nr) else ""
            rec[f"{m}__best"] = int(m == best)
        recs.append(rec)
    out = pd.DataFrame(recs)
    out["excluded_angles"] = exclusion_text()
    out["nrmse_mode"] = NRMSE_MODE
    out.to_csv(path, index=False)
    print(f"  {path}")


def _mark_min(ax, x, y, color):
    ok = np.isfinite(y)
    if not ok.any():
        return None
    i = int(np.nanargmin(np.where(ok, y, np.inf)))
    ax.plot(x[i], y[i], marker="o", markersize=13, markerfacecolor="none",
            markeredgecolor=color, markeredgewidth=2.0, linestyle="none", zorder=5)
    return i


def plot_trial_figures(trial_rows, methods, out_dir, gripper):
    os.makedirs(out_dir, exist_ok=True)
    by_dom = {}
    for r in trial_rows:
        by_dom.setdefault(r["domain"], []).append(r)
    for dom, rows in sorted(by_dom.items()):
        obj, surf = display_domain(dom)
        fig, axes = plt.subplots(3, 2, figsize=(15, 11), squeeze=False)
        for c, (q, qname, unit, rng) in enumerate(TRIAL_FIG_METRICS):
            sub = sorted([r for r in rows if r["quantity"] == q], key=lambda r: r["trial"])
            x = np.arange(len(sub))
            labels = [f"{r['trial']}\n({r['angle']:+.0f}$\\degree$)" for r in sub]
            gt = np.array([r["gt"] for r in sub], float)
            denom = rng if NRMSE_MODE == "range" else max(abs(float(gt[0])), 1e-9)
            axes[0][c].plot(x, gt, "k--", lw=2, label="ground truth")
            for m in methods:
                v = np.array([r["est"].get(m, np.nan) for r in sub], float)
                axes[0][c].plot(x, v, marker="o", ms=4, lw=1.5, alpha=0.85,
                                label=method_label_short(m))
                ln, = axes[1][c].plot(x, np.abs(v - gt), marker="o", ms=4, lw=1.5, alpha=0.85,
                                      label=method_label_short(m))
                _mark_min(axes[1][c], x, np.abs(v - gt), ln.get_color())
                ln, = axes[2][c].plot(x, 100 * np.abs(v - gt) / denom, marker="o", ms=4,
                                      lw=1.5, alpha=0.85, label=method_label_short(m))
                _mark_min(axes[2][c], x, 100 * np.abs(v - gt) / denom, ln.get_color())
            axes[0][c].set_title(f"{qname}: estimates")
            axes[1][c].set_title(f"{qname}: absolute error (ring = each method's best trial)")
            axes[2][c].set_title(f"{qname}: NRMSE per push")
            axes[0][c].set_ylabel(f"Estimate [{unit}]" if unit else "Estimate")
            axes[1][c].set_ylabel(f"|error| [{unit}]" if unit else "|error|")
            axes[2][c].set_ylabel("NRMSE [%]")
            for a in axes[:, c]:
                a.set_xticks(x)
                a.set_xticklabels(labels, fontsize=7)
                a.set_xlabel("Trial (push angle)")
                a.grid(True, alpha=0.3)
            axes[0][c].legend(fontsize=7, ncol=2)
        fig.suptitle(f"{obj} / {surf}, gripper {gripper}  (GT: m = {rows[0]['gt']:.3f} kg)"
                     f"   [{settings_suffix().lstrip('_')}]", fontsize=14, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        path = os.path.join(out_dir, f"trials_{dom}{settings_suffix()}.png")
        plt.savefig(path, dpi=140)
        plt.close(fig)
        print(f"  {path}")


# ==========================================
# MAIN
# ==========================================
def tables_for(df, gripper, sessions):
    out_dir = os.path.join(OUT_ROOT, f"gripper_{gripper}")
    methods, data = method_frames(df)
    if not methods:
        print(f"  [skip] gripper {gripper}: no methods")
        return
    print(f"\n--- gripper {gripper}: {len(methods)} method(s) -> {out_dir}")
    for m in methods:
        n = FILTER_NOTES.get(m, {})
        extra = f"  (-{n['n_dropped']} excluded)" if n.get("n_dropped") else ""
        print(f"  {m:<32} {method_label(m):<30} {len(data[m]):4d} pushes, "
              f"{data[m]['domain'].nunique()} pair(s){extra}")
    counts = {m: len(data[m]) for m in methods}
    if len(set(counts.values())) > 1:
        print(f"  [WARNING] methods have different push counts: {counts}")
    os.makedirs(out_dir, exist_ok=True)
    path = lambda stem, ext: os.path.join(out_dir, f"{stem}{settings_suffix()}.{ext}")
    inner = settings_title_inner(gripper)
    lab = settings_suffix().replace("_", "-") + f"-{gripper}"

    rows = build_rows(methods, data)
    write_latex(rows, methods, "est", path("table_est_full", "tex"),
                f"Real-World Performance Comparison (Top-{TOP_NUM} Est $\\pm$ Est STD (Raw "
                f"Error)) by Object ({inner})", "tab:real_est" + lab)
    write_csv(rows, methods, "est", path("table_est_full", "csv"), sessions)
    scope = f"Top-{TOP_NUM} pushes" if NRMSE_TOP_ONLY else "all pushes"
    write_latex(rows, methods, "nrmse", path("table_nrmse_full", "tex"),
                r"Real-World Performance Comparison (NRMSE $\pm$ STD) by Object"
                + f" ({scope}; {inner})", "tab:real_nrmse" + lab)
    write_csv(rows, methods, "nrmse", path("table_nrmse_full", "csv"), sessions)
    if JOINT_TABLES:
        jrows = build_rows(methods, data, joint=True)
        rule = (f"the Top-{TOP_NUM} pushes chosen ONCE per cell by the mean of the two "
                f"normalized errors ($\\frac{{1}}{{2}}(|\\Delta m|/{REAL_M_RANGE:.3g} + "
                f"|\\Delta\\mu|/{REAL_MU_RANGE:.3g})$)")
        write_latex(jrows, methods, "est", path("table_est_full_joint", "tex"),
                    f"Real-World Performance Comparison (Top-{TOP_NUM} Est $\\pm$ Est STD (Raw "
                    f"Error)) by Object, jointly ranked -- {rule} ({inner})",
                    "tab:real_est_joint" + lab)
        write_csv(jrows, methods, "est", path("table_est_full_joint", "csv"), sessions, True)
        write_latex(jrows, methods, "nrmse", path("table_nrmse_full_joint", "tex"),
                    r"Real-World Performance Comparison (NRMSE $\pm$ STD) by Object, jointly "
                    r"ranked -- " + rule + f" ({scope}; {inner})", "tab:real_nrmse_joint" + lab)
        write_csv(jrows, methods, "nrmse", path("table_nrmse_full_joint", "csv"), sessions, True)

    trial_rows = build_trial_rows(methods, data)
    write_trial_latex(
        trial_rows, methods, path("table_trials", "tex"),
        f"Raw per-push estimates by object, trial and push angle ({inner}). Mass and $\\mu$ "
        f"are stacked: each push contributes one row per quantity. Each method cell gives the "
        f"estimate, its absolute error and its NRMSE in brackets. Bold marks the estimate "
        f"closest to the ground truth in that row."
        + (" " + SHORT_LABEL_LEGEND if TRIAL_SHORT_LABELS else "") + exclusion_caption(),
        "tab:real_trials" + lab)
    write_trial_csv(trial_rows, methods, path("table_trials", "csv"))
    if TRIAL_FIGS:
        plot_trial_figures(trial_rows, methods, os.path.join(out_dir, "trial_figs"), gripper)

    lines = ["=" * 74, f" WINS (bolded cells) out of {len(rows)} rows, gripper {gripper}",
             f" excluded angles: {exclusion_text() or 'none'}   TOP_NUM: {TOP_NUM}   "
             f"NRMSE_MODE: {NRMSE_MODE}", "=" * 74]
    w = max(34, max(len(m) for m in methods) + 1)
    for table in ("est", "nrmse"):
        lines += [f"\n  {table}:", f"    {'method':<{w}} {'m':>5} {'mu':>5} {'F_fric':>7} {'total':>7}"]
        for m in methods:
            c = [sum(1 for r in rows if best_method(r, table, k, methods) == m) for k, *_ in METRICS]
            lines.append(f"    {m:<{w}} {c[0]:>5} {c[1]:>5} {c[2]:>7} {sum(c):>7}")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(path("table_wins", "txt"), "w") as f:
        f.write(summary + "\n")
    with open(path("sessions", "txt"), "w") as f:
        for dom in sorted(sessions):
            f.write(f"{dom}: {', '.join(sessions[dom])}\n")
    print(f"  {path('table_wins', 'txt')}\n  {path('sessions', 'txt')}")


def main():
    df, files = load_all()
    print("=" * 74 + "\n RESULT TABLES (estimates CSVs)\n" + "=" * 74)
    print(f"  estimates : {EST_ROOT}")
    print(f"  output    : {OUT_ROOT}")
    print(f"  sessions  : {' '.join(SESSIONS)}")
    for path, gdir, pair, session in files:
        print(f"     {gdir}/{pair}: {session}")
    print(f"  TOP_NUM {TOP_NUM}, NRMSE_MODE {NRMSE_MODE}, NRMSE over "
          f"{'Top-N' if NRMSE_TOP_ONLY else 'all pushes'}, excluded angles: "
          f"{exclusion_text() or 'none'}, file suffix {settings_suffix()}")
    sessions = {}
    for _, r in df[["domain", "session_file"]].drop_duplicates().iterrows():
        sessions.setdefault(r["domain"], []).append(r["session_file"])
    for g in GRIPPERS:
        sub = df[df["gripper_closed"].astype(int) == (1 if g == "closed" else 0)]
        if sub.empty:
            print(f"\n  [skip] no {g}-gripper pushes")
            continue
        tables_for(sub, g, sessions)


if __name__ == "__main__":
    main()
