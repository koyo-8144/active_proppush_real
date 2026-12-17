"""
Offline PhyPush / ProPPush estimation of saved real pushes.

The estimation part of collect_estimate.py, without the robot: every push that
collect_multi_angle_data.py saved is read back from disk and handed to the same
OnlineEstimator (online_estimation.py) that collect_estimate.py calls after each push.
So the estimates CSV, the push-by-push figure, the polar charts, the ProPPush samples
(.npz) and the intersection figures are the same files, made by the same code.

What is read for one push (written by collect_multi_angle_data.py):
  <data>/<gripper_closed|gripper_opened>/<pair>/csv/trial<N>_<stamp>_100steps.csv
      the 60 rows with is_inference_region = 1 -> the inference window (the 6 channels
      collect_multi_angle_data.py hands over: v_local_z, a_local_z, manipulability,
      dir_manipulability, eff_mass, osim_lam)
  <data>/<gripper_...>/<pair>/trial<N>_<stamp>_metadata.csv
      RUN_ID, TIMESTAMP, GRIPPER_CLOSED, ACTION_0, PUSH_ANGLE_DEG, START_MODE
  <data>/<gripper_...>/<pair>/ground_truth.csv
      M_GT, MU_GT of that pair (NOT consts.M_GT / MU_GT, which name today's object)

Models: by default the runs trained on the simulation computer and pulled with git
(~/active_proppush_mujoco, the sysid-w1 FR3 v2 contact sets). They are passed to
estimators.py / diffusion_estimators.py through the PHYPUSH_CKPT_ROOT[_OPENED] and
PROPPUSH_CKPT_ROOT[_OPENED] variables, so consts.py is not changed;
--use_consts_models keeps consts.PHYPUSH_REPO / MODEL_TAG instead.

One estimation session per object pair (each pair has its own ground truth); a pair
pushed with both gripper states goes to estimates/gripper_both/<pair>/ with every push
estimated by the models of its own gripper state, as collect_estimate.py does for
GRIPPER_MODE = "both".

Run from ~/fr3_ws:
    python -m active_proppush.estimate                         # every pair, both grippers
    python -m active_proppush.estimate --dry_run               # list the pushes only
    python -m active_proppush.estimate --pairs tincan0.346-woodsmooth_0.2724 --grippers closed
    python -m active_proppush.estimate --variants vel_only vel_eff_seq --backends both
    POLAR=off INTERSECTION=end python -m active_proppush.estimate   # fewer figures

Output: <out>/estimates/gripper_<closed|opened|both>/<pair>/  (default
<this folder>/data_estimate_offline/), session name offline-<date>-<time>.
The environment variables of collect_estimate.py work the same here: POLAR,
INTERSECTION, INTERSECTION_HDR, INTERSECTION_ALPHA, SAVE_EACH_LINE, LIVE_PLOT
(default off here), LIVE_PLOT_HOLD, ESTIMATOR_VARIANTS, ESTIMATOR_BACKENDS.
"""

import argparse
import csv
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data", "manual_multi_angle_contact")
DEFAULT_OUT = os.path.join(HERE, "data_estimate_offline")
DEFAULT_MODELS_REPO = "~/active_proppush_mujoco"
DEFAULT_TAG = ("data_cube_{g}_gripper_multi_angle_warp_fr3v2_imp10_pads_contact_line_com_eqT"
               "_ikpanda_jpsysidw1")
WINDOW_KEYS = ("v_local_z", "a_local_z", "manipulability", "dir_manipulability",
               "eff_mass", "osim_lam")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA,
                    help="folder holding gripper_closed/ and gripper_opened/")
    ap.add_argument("--pairs", nargs="*", default=None, help="object pairs (default: all)")
    ap.add_argument("--grippers", nargs="+", default=["closed", "opened"],
                    choices=["closed", "opened"])
    ap.add_argument("--models_repo", default=DEFAULT_MODELS_REPO,
                    help="repo with phypush/results/checkpoints and proppush/results/diffusion")
    ap.add_argument("--tag_closed", default=DEFAULT_TAG.format(g="closed"))
    ap.add_argument("--tag_opened", default=DEFAULT_TAG.format(g="opened"))
    ap.add_argument("--use_consts_models", action="store_true",
                    help="use consts.PHYPUSH_REPO / MODEL_TAG (and any *_CKPT_ROOT already set)")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="default: ESTIMATOR_VARIANTS env, else consts.ESTIMATOR_VARIANTS")
    ap.add_argument("--backends", default=None, choices=["both", "phypush", "proppush"],
                    help="default: ESTIMATOR_BACKENDS env, else consts.ESTIMATOR_BACKENDS")
    ap.add_argument("--out", default=DEFAULT_OUT, help="data root of the estimates")
    ap.add_argument("--session", default=None, help="default offline-<date>-<time>")
    ap.add_argument("--dry_run", action="store_true", help="list the pushes, estimate nothing")
    return ap.parse_args(argv)


# =============================================================================
# models: point estimators.py / diffusion_estimators.py at the pulled runs
# (must happen before they are imported: they read the variables at import time)
# =============================================================================
def set_model_env(a):
    if a.variants:
        os.environ["ESTIMATOR_VARIANTS"] = " ".join(a.variants)
    if a.backends:
        os.environ["ESTIMATOR_BACKENDS"] = a.backends
    if a.use_consts_models:
        return []
    repo = os.path.expanduser(a.models_repo)
    lines = []
    for g, tag in (("closed", a.tag_closed), ("opened", a.tag_opened)):
        suf = "" if g == "closed" else "_OPENED"
        tf = os.path.join(repo, "phypush", "results", "checkpoints", tag)
        df = os.path.join(repo, "proppush", "results", "diffusion", tag)
        os.environ["PHYPUSH_CKPT_ROOT" + suf] = tf
        os.environ["PROPPUSH_CKPT_ROOT" + suf] = df
        for p in (tf, df):
            lines.append(f"  {g:<7}{'ok     ' if os.path.isdir(p) else 'MISSING'} {p}")
    return lines


# =============================================================================
# saved pushes
# =============================================================================
def read_kv(path):
    """Parameter,Value CSV (metadata, ground truth) -> dict of strings."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return {r[0]: r[1] for r in rows[1:] if len(r) >= 2}


def window_from_csv(path):
    """The 60 inference-window rows of a *_100steps.csv: the channels that
    collect_multi_angle_data.py hands to the estimator after a push."""
    import numpy as np
    import pandas as pd
    tab = pd.read_csv(path)
    tab = tab[tab["is_inference_region"] > 0.5]
    return {k: tab[k].to_numpy(float) for k in WINDOW_KEYS}


def find_pushes(a):
    """{pair: [push dict, ...]} sorted by time; each push has the result-dict fields."""
    pairs = {}
    for g in a.grippers:
        gdir = os.path.join(os.path.expanduser(a.data), f"gripper_{g}")
        if not os.path.isdir(gdir):
            print(f"[data] no {gdir}")
            continue
        for pair_dir in sorted(glob.glob(os.path.join(gdir, "*"))):
            pair = os.path.basename(pair_dir)
            if not os.path.isdir(pair_dir) or (a.pairs and pair not in a.pairs):
                continue
            gt_path = os.path.join(pair_dir, "ground_truth.csv")
            if not os.path.exists(gt_path):
                print(f"[data] skip {pair_dir}: no ground_truth.csv")
                continue
            gt = read_kv(gt_path)
            for csv100 in sorted(glob.glob(os.path.join(pair_dir, "csv", "*_100steps.csv"))):
                base = os.path.basename(csv100)[:-len("_100steps.csv")]
                meta_path = os.path.join(pair_dir, f"{base}_metadata.csv")
                if not os.path.exists(meta_path):
                    print(f"[data] skip {base}: no {meta_path}")
                    continue
                meta = read_kv(meta_path)
                pairs.setdefault(pair, []).append(dict(
                    run_id=int(meta["RUN_ID"]), timestamp=meta["TIMESTAMP"], base=base,
                    pair_dir=pair_dir, csv_dir=os.path.dirname(csv100), data_csv=csv100,
                    vis_dir=os.path.join(pair_dir, "vis"),
                    gripper_closed=bool(int(meta["GRIPPER_CLOSED"])),
                    start_mode=meta.get("START_MODE", "?"),
                    action_0=float(meta["ACTION_0"]), action_1=float(meta.get("ACTION_1", 0)),
                    push_angle_deg=float(meta["PUSH_ANGLE_DEG"]),
                    m_gt=float(gt["M_GT"]), mu_gt=float(gt["MU_GT"]),
                    obj_surface_pair=meta.get("OBJ_SURFACE_PAIR", pair)))
    for p in pairs.values():
        p.sort(key=lambda r: (r["timestamp"], r["run_id"]))
    return pairs


# =============================================================================
# main
# =============================================================================
def main(argv=None):
    a = parse_args(argv)
    model_lines = set_model_env(a)
    session = a.session or time.strftime("offline-%Y%m%d-%H%M%S")
    pushes = find_pushes(a)

    print("=" * 78)
    print(f" Offline estimation, session {session}")
    print(f"   data   : {a.data}")
    print(f"   output : {a.out}")
    print("   models :" + (" consts.PHYPUSH_REPO / MODEL_TAG" if a.use_consts_models else ""))
    for s in model_lines:
        print(s)
    for pair, ps in pushes.items():
        n_c = sum(p["gripper_closed"] for p in ps)
        print(f"   {pair:<36} {len(ps):>3} pushes ({n_c} closed, {len(ps) - n_c} opened)")
    print("=" * 78)
    if not pushes:
        raise SystemExit("no saved pushes found")
    if a.dry_run:
        for pair, ps in pushes.items():
            for p in ps:
                print(f"  {pair:<36} trial {p['run_id']:>3} {p['timestamp']} "
                      f"{'closed' if p['gripper_closed'] else 'opened'} "
                      f"{p['push_angle_deg']:+7.1f} deg  {p['start_mode']}")
        return

    # imported only now: they read the model variables at import time
    from .consts import START_MODE
    from .estimators import load_estimators, loaded_folders, DEFAULT_WEIGHTS
    from .online_estimation import OnlineEstimator

    env = os.environ.get
    live = env("LIVE_PLOT", "off").lower()
    hold = env("LIVE_PLOT_HOLD", "on").lower() != "off"
    polar = env("POLAR", "end").lower()
    inter = env("INTERSECTION", "push").lower()
    hdr = float(env("INTERSECTION_HDR", 0.90))
    alpha = float(env("INTERSECTION_ALPHA", 1.0))
    try:
        from .consts import SAVE_EACH_LINE as _sel
    except ImportError:
        _sel = False
    save_each = env("SAVE_EACH_LINE", str(_sel)).strip().lower() in ("1", "true", "on", "yes")

    need = sorted({"closed" if p["gripper_closed"] else "opened"
                   for ps in pushes.values() for p in ps})
    banks = {}
    for g in need:
        banks[g] = load_estimators(weights=DEFAULT_WEIGHTS, gripper=g)
        if not banks[g]:
            raise SystemExit(f"No {g}-gripper estimator could be loaded; check the model "
                             f"folders above (or --use_consts_models).")
    banks = {g: banks.get(g) for g in ("closed", "opened")}

    for pair, ps in pushes.items():
        wrong = [p for p in ps if p["start_mode"] != START_MODE]
        if wrong:
            print(f"[skip] {len(wrong)} {pair} push(es) were collected with start mode "
                  f"{wrong[0]['start_mode']!r}, the models with consts.START_MODE="
                  f"{START_MODE!r}")
            ps = [p for p in ps if p["start_mode"] == START_MODE]
        if not ps:
            continue
        states = {p["gripper_closed"] for p in ps}
        gdir = ("gripper_both" if len(states) == 2 else
                "gripper_closed" if True in states else "gripper_opened")
        m_gt, mu_gt = ps[0]["m_gt"], ps[0]["mu_gt"]
        online = OnlineEstimator(None, a.out, pair, m_gt, mu_gt, start_mode=START_MODE,
                                 gripper_dir=gdir, session=session, source="real", live=live,
                                 polar=polar, intersection=inter, hdr=hdr, alpha=alpha,
                                 vel_note="raw: no noise added", banks=banks,
                                 save_each_line=save_each)
        os.makedirs(online.out_dir, exist_ok=True)
        with open(os.path.join(online.out_dir, f"models_{session}.txt"), "w") as f:
            for g, b in banks.items():
                if b:
                    f.write(loaded_folders(b, g) + "\n")
        print(f"\n######## {pair}: {len(ps)} pushes, m {m_gt:g} kg, mu {mu_gt:g} "
              f"-> {online.out_dir}")
        for p in ps:
            result = dict(p, window=window_from_csv(p["data_csv"]))
            try:
                online(result)
            except Exception as exc:                        # noqa: BLE001
                print(f"[estimation] push {result.get('run_id')} failed: "
                      f"{type(exc).__name__}: {exc}")
        online.finish(hold=hold)
    print(f"\nDone. Estimates under {os.path.join(a.out, 'estimates')}")


if __name__ == "__main__":
    sys.exit(main())
