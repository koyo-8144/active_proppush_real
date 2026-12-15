"""
plot_push_geometry.py  --  does each real push angle match the simulated push it
is compared with?

One figure, one top-down panel per push angle (the ten in MANUAL_A0), drawn in
the Franka BASE frame (base at the origin, x forward, y left), with both sides
in the same panel:

  REAL (orange)
    commanded   the push-start pose collect_multi_angle_data.get_pose_from_actions
                computes for that angle (x), the object at OBJ_POS, and the push
                travel V_PUSH_SPEED * PUSH_VELOCITY_DURATION as an arrow
    recorded    for every saved push at that angle: the arm (joint positions from
                forward kinematics of q at the start of the inference window,
                q*_at_inf_start in the metadata), the end-effector, and its push
                direction (local z) as an arrow
  SIM (blue)
    the rows of a collect.py CSV (consts.SIM_CSV; 10 pushes are enough) whose
    push_angle_deg falls in the matching bin,
        sim_angle = SIM_ANGLE_SIGN * real_angle + SIM_ANGLE_OFFSET_DEG  (consts.py)
    drawn the same way from their arm_q0..6 columns: arm, end-effector, local z.
    collect.py records arm_q at the first step of the inference window, the same
    moment as the real q*_at_inf_start, so the two arms are directly comparable.

Both sides go through the SAME forward kinematics from joint angles, so they land
in the same frame whatever world frame either collector used. If the angle
mapping is right, the orange and blue arms and arrows overlap; a wrong sign or
offset shows up as arms on opposite sides. Each panel prints the difference in
push direction and in end-effector position.

FORWARD KINEMATICS
    Franka's published modified-DH parameters, flange 0.107 m, and the Franka Hand
    end-effector (0.1034 m along z, -45 deg about z), i.e. libfranka's default
    kEndEffector. Checked against the standard ready pose
    q = [0, -pi/4, 0, -3pi/4, 0, pi/2, pi/4]  ->  EE at (0.3069, 0, 0.4869).

USAGE  (from ~/panda-py; no robot needed)
    python -m active_proppush.plot_push_geometry
    SIM_ROWS_PER_ANGLE=50 python -m active_proppush.plot_push_geometry
    REAL_DIRS="active_proppush/data active_proppush/data_estimate" ...

OUTPUT
    active_proppush/push_geometry/push_geometry_<OBJ_SURFACE_PAIR>.png
    active_proppush/push_geometry/push_geometry_<OBJ_SURFACE_PAIR>.csv   per angle
"""

import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .consts import (OBJ, OBJ_SIZE, OBJ_SURFACE_PAIR, FIXED_Z, SIM_CSV,
                     SIM_ANGLE_SIGN, SIM_ANGLE_OFFSET_DEG, GRIPPER_MODE)

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# CONFIG
# =============================================================================
# Real data roots to search for saved pushes of OBJ_SURFACE_PAIR (both are the
# collectors' save roots: data/ from collect_multi_angle_data.py, data_estimate/
# from collect_estimate.py).
REAL_DIRS = os.environ.get("REAL_DIRS", "").split() or [
    os.path.join(HERE, "data"), os.path.join(HERE, "data_estimate")]
SIM_CSV_PATH = os.path.expanduser(os.environ.get("SIM_CSV", SIM_CSV))
SIM_ROWS_PER_ANGLE = int(os.environ.get("SIM_ROWS_PER_ANGLE", 30))   # stop reading once every bin has this many
SIM_ARMS_DRAWN = int(os.environ.get("SIM_ARMS_DRAWN", 5))            # arms drawn per panel (all EEs are drawn)
SIM_CHUNK = 20000
ANGLE_TOL_DEG = 8.0          # half-width of an angle bin, as in compare_sim_real_channels
ARROW = 0.10                 # m, length of the push-direction arrows
OUT_DIR = os.path.join(HERE, "push_geometry")

REAL_C, SIM_C, BASE_C = "#eb6834", "#2a78d6", "#52514e"

# =============================================================================
# FORWARD KINEMATICS
# =============================================================================
_DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2),
       (0.0825, 0.0, np.pi / 2), (-0.0825, 0.384, -np.pi / 2),
       (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1.0]])


def fk_chain(q):
    """(points (9,3): base, joints 1..7, EE;  T_EE (4,4)) in the base frame."""
    M = np.eye(4)
    pts = [M[:3, 3].copy()]
    for (a, d, al), th in zip(_DH, q):
        M = M @ _mdh(a, d, al, th)
        pts.append(M[:3, 3].copy())
    M = M @ _mdh(0, 0.107, 0, 0) @ _mdh(0, 0.1034, 0, -np.pi / 4)
    pts.append(M[:3, 3].copy())
    return np.array(pts), M


def fk_flange(q):
    """Flange position (= MuJoCo Menagerie's "hand" body origin, which
    collect.py writes as arm_ee_pos_x/y/z) in the base frame."""
    M = np.eye(4)
    for (a, d, al), th in zip(_DH, q):
        M = M @ _mdh(a, d, al, th)
    return (M @ _mdh(0, 0.107, 0, 0))[:3, 3]


def _check_fk():
    pts, M = fk_chain([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])
    assert np.allclose(M[:3, 3], [0.3069, 0.0, 0.4869], atol=2e-3), M[:3, 3]


_check_fk()


# =============================================================================
# DATA
# =============================================================================
def wrap180(a):
    a = np.asarray(a, float)
    return -((-a + 180.0) % 360.0 - 180.0) + 0.0


def real_angles():
    from .collect_multi_angle_data import MANUAL_A0
    return sorted(round(a * 180.0, 6) for a in MANUAL_A0)


def commanded(angle_deg):
    """Push start, push direction (unit, xy) and travel from the collector's own
    pose generator -- the exact code the robot runs."""
    from .collect_multi_angle_data import (get_pose_from_actions, V_PUSH_SPEED,
                                           PUSH_VELOCITY_DURATION)
    pose = get_pose_from_actions(angle_deg / 180.0, 0.0, -1)
    return pose[:3, 3], pose[:3, 2], V_PUSH_SPEED * PUSH_VELOCITY_DURATION


def load_real():
    """[(angle_deg, gripper_closed, q (7,), file)] from the saved metadata."""
    out = []
    pattern = os.path.join("{root}", "*_multi_angle*", "gripper_*", OBJ_SURFACE_PAIR,
                           "*_metadata.csv")
    for root in REAL_DIRS:
        for p in sorted(glob.glob(pattern.format(root=root))):
            m = pd.read_csv(p)
            d = dict(zip(m["Parameter"], m["Value"]))
            try:
                q = np.array([float(d[f"q{j}_at_inf_start"]) for j in range(7)])
                out.append((float(d["PUSH_ANGLE_DEG"]), int(float(d["GRIPPER_CLOSED"])),
                            q, p))
            except (KeyError, ValueError):
                continue
    return out


def load_sim(targets):
    """{sim target angle: DataFrame} -- rows within ANGLE_TOL_DEG of each target.

    The training CSV is large and has thousands of columns, so only the needed
    ones are read, in chunks, and reading stops once every bin is full.
    Also returns the nearest sim angle to each target, for empty bins.
    """
    if not os.path.exists(SIM_CSV_PATH):
        raise SystemExit(
            f"sim CSV not found: {SIM_CSV_PATH}\n"
            f"  Extract one on the simulation computer (command in README.md,\n"
            f"  'Sim-vs-real push geometry') and save it as this file.\n"
            f"  or point SIM_CSV in consts.py (or the SIM_CSV env var) at any collect.py CSV.")
    header = pd.read_csv(SIM_CSV_PATH, nrows=0).columns
    qcols = [f"arm_q{j}" for j in range(7)]
    miss = [c for c in ["push_angle_deg"] + qcols if c not in header]
    if miss:
        raise SystemExit(f"{os.path.basename(SIM_CSV_PATH)} has no {miss}; "
                         f"this check needs the arm joint angles")
    extra = [c for c in ("push_dir_b_x", "push_dir_b_y", "push_start_reached_flag",
                         "gt_mass", "gt_mu", "arm_ee_pos_x", "arm_ee_pos_y",
                         "arm_ee_pos_z") if c in header]
    targets = np.asarray(targets, float)
    bins = {float(t): [] for t in targets}
    nearest = {float(t): np.inf for t in targets}
    n_read = 0
    for ch in pd.read_csv(SIM_CSV_PATH, usecols=["push_angle_deg"] + qcols + extra,
                          chunksize=SIM_CHUNK):
        n_read += len(ch)
        if "push_start_reached_flag" in ch:
            ch = ch[ch["push_start_reached_flag"] > 0.5]
        ch = ch[np.isfinite(ch[qcols].to_numpy()).all(axis=1)]
        ang = wrap180(ch["push_angle_deg"].to_numpy(float))
        for t in bins:
            d = np.abs(wrap180(ang - t))
            if d.size:
                nearest[t] = min(nearest[t], float(d.min()))
            have = sum(len(x) for x in bins[t])
            if have < SIM_ROWS_PER_ANGLE:
                bins[t].append(ch[d <= ANGLE_TOL_DEG].head(SIM_ROWS_PER_ANGLE - have))
        if all(sum(len(x) for x in v) >= SIM_ROWS_PER_ANGLE for v in bins.values()):
            break
    return ({t: (pd.concat(v, ignore_index=True) if v else pd.DataFrame())
             for t, v in bins.items()}, nearest, n_read)


# =============================================================================
# DRAWING
# =============================================================================
def xy(p):
    """Base-frame (x, y) -> plot (horizontal, vertical) = (y, x): the robot sits
    at the bottom looking up the page, +y to the LEFT (the axis is inverted)."""
    p = np.asarray(p, float)
    return p[..., 1], p[..., 0]


def draw_arm(ax, pts, color, alpha, lw, z=3, ms=2.5):
    h, v = xy(pts)
    ax.plot(h, v, "-", color=color, alpha=alpha, lw=lw, solid_capstyle="round", zorder=z)
    ax.plot(h[1:-1], v[1:-1], "o", color=color, alpha=alpha, ms=ms, zorder=z)


def draw_arrow(ax, start, direction, length, color, ls="-", lw=1.8, alpha=1.0, z=5):
    d = np.asarray(direction[:2], float)
    n = np.linalg.norm(d)
    if n < 1e-9:
        return
    d = d / n * length
    (h0, v0), (dh, dv) = xy(start), (d[1], d[0])
    ax.annotate("", xy=(h0 + dh, v0 + dv), xytext=(h0, v0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                alpha=alpha, shrinkA=0, shrinkB=0), zorder=z)


def xy_angle(v):
    return float(np.degrees(np.arctan2(v[1], v[0])))


def panel(ax, angle, real_pushes, sim_rows, sim_target, nearest):
    """One push angle; returns a summary dict."""
    from matplotlib.patches import Rectangle, Circle
    qcols = [f"arm_q{j}" for j in range(7)]
    rec = {"real_angle_deg": angle, "sim_angle_deg": sim_target}

    # base and object
    ax.plot(0, 0, marker="s", ms=11, color=BASE_C, zorder=6)
    ax.annotate("base", (0, 0), xytext=(0, -12), textcoords="offset points",
                ha="center", fontsize=7, color=BASE_C)
    obj_h, obj_v = xy([0.3, 0.0])
    if OBJ == "tincan":
        ax.add_patch(Circle((obj_h, obj_v), OBJ_SIZE / 2, fc="0.85", ec="0.5", zorder=1))
    else:
        ax.add_patch(Rectangle((obj_h - OBJ_SIZE / 2, obj_v - OBJ_SIZE / 2),
                               OBJ_SIZE, OBJ_SIZE, fc="0.85", ec="0.5", zorder=1))

    # real, commanded
    p0, z0, travel = commanded(angle)
    h, v = xy(p0)
    ax.plot(h, v, "x", color=REAL_C, ms=9, mew=2.2, zorder=6)
    draw_arrow(ax, p0, z0, travel, REAL_C, ls="--", lw=1.2, alpha=0.8)
    rec.update(cmd_ee_x=p0[0], cmd_ee_y=p0[1], cmd_dir_deg=xy_angle(z0))

    # real, recorded
    r_ee, r_dir = [], []
    for _a, _g, q, _p in real_pushes:
        pts, T = fk_chain(q)
        draw_arm(ax, pts, REAL_C, 0.45, 6.0, z=2, ms=7)
        r_ee.append(pts[-1]); r_dir.append(T[:3, 2])
    if r_ee:
        draw_arrow(ax, np.mean(r_ee, 0), np.mean(r_dir, 0), ARROW, REAL_C, lw=5.0,
                   alpha=0.6, z=4)
        rec.update(real_n=len(r_ee), real_ee_x=np.mean(r_ee, 0)[0],
                   real_ee_y=np.mean(r_ee, 0)[1],
                   real_dir_deg=xy_angle(np.mean(r_dir, 0)))
    else:
        rec["real_n"] = 0

    # sim
    s_ee, s_dir = [], []
    if len(sim_rows):
        for k, (_i, row) in enumerate(sim_rows.iterrows()):
            pts, T = fk_chain(row[qcols].to_numpy(float))
            if k < SIM_ARMS_DRAWN:
                draw_arm(ax, pts, SIM_C, 0.55, 1.0)
            s_ee.append(pts[-1]); s_dir.append(T[:3, 2])
        s_ee, s_dir = np.array(s_ee), np.array(s_dir)
        h, v = xy(s_ee)
        ax.plot(h, v, ".", color=SIM_C, ms=4, alpha=0.6, zorder=4)
        draw_arrow(ax, s_ee.mean(0), s_dir.mean(0), ARROW, SIM_C, lw=2.2)
        rec.update(sim_n=len(s_ee), sim_ee_x=s_ee.mean(0)[0], sim_ee_y=s_ee.mean(0)[1],
                   sim_dir_deg=xy_angle(s_dir.mean(0)))
        if "push_dir_b_x" in sim_rows:
            rec["sim_push_dir_b_deg"] = float(np.degrees(np.arctan2(
                sim_rows["push_dir_b_y"].mean(), sim_rows["push_dir_b_x"].mean())))
    else:
        rec["sim_n"] = 0

    # the numbers that answer the question
    ref = "real" if r_ee else "cmd"
    lines = [f"real {angle:+.0f}°  ↔  sim {sim_target:+.0f}°"]
    if rec["sim_n"]:
        d_ang = wrap180(rec["sim_dir_deg"] - rec[f"{ref}_dir_deg"])
        d = np.array([rec["sim_ee_x"] - rec[f"{ref}_ee_x"], rec["sim_ee_y"] - rec[f"{ref}_ee_y"]])
        # Split the EE offset along the push and across it. ALONG is expected
        # against the commanded start: sim arm_q is at the inference-window
        # start, after the hand has already travelled to the object. ACROSS
        # would mean the two push along different lines.
        u = np.radians(rec[f"{ref}_dir_deg"])
        along = float(d @ [np.cos(u), np.sin(u)])
        across = float(d @ [-np.sin(u), np.cos(u)])
        rec.update(d_dir_deg=float(d_ang), d_ee_m=float(np.hypot(*d)),
                   d_ee_along_m=along, d_ee_across_m=across, compared_to=ref)
        lines.append(f"Δ push dir {d_ang:+.1f}°   Δ EE along {100 * along:+.1f} / "
                     f"across {100 * across:+.1f} cm")
        lines.append(f"(sim vs {'recorded' if ref == 'real' else 'commanded'} real)")
        # Distinct arm postures among the sim rows: the 7-joint arm reaches one
        # start pose in several ways, and w / w_dir / m_eff differ between them.
        qs = sim_rows[qcols].to_numpy(float)
        reps = []
        for q in qs:
            if not any(np.max(np.abs(q - r)) < 0.3 for r in reps):
                reps.append(q)
        rec["sim_postures"] = len(reps)
        if len(reps) > 1:
            lines.append(f"sim: {len(reps)} DIFFERENT arm postures")
    else:
        lines.append(f"NO sim push within ±{ANGLE_TOL_DEG:g}°")
        lines.append(f"(nearest sim angle {nearest:.1f}° away)")
    lines.append(f"real n={rec['real_n']}   sim n={rec['sim_n']}")
    ax.set_title("\n".join(lines), fontsize=8, loc="left")
    return rec


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    angles = real_angles()
    targets = [float(wrap180(SIM_ANGLE_SIGN * a + SIM_ANGLE_OFFSET_DEG)) for a in angles]
    print("=" * 78)
    print(" PUSH GEOMETRY: real vs simulation, per push angle")
    print("=" * 78)
    print(f"  object   : {OBJ_SURFACE_PAIR}")
    print(f"  mapping  : sim = {SIM_ANGLE_SIGN:+g} * real {SIM_ANGLE_OFFSET_DEG:+g} deg   "
          f"(consts.SIM_ANGLE_SIGN / SIM_ANGLE_OFFSET_DEG)")
    print(f"  sim csv  : {SIM_CSV_PATH}")

    real = load_real()
    if GRIPPER_MODE in ("closed", "opened"):
        real = [r for r in real if r[1] == int(GRIPPER_MODE == "closed")]
    print(f"  real     : {len(real)} saved push(es) under {REAL_DIRS} "
          f"(gripper: {GRIPPER_MODE})")
    if not real:
        print("             none yet -- only the commanded poses are drawn on the real side")

    sim, nearest, n_read = load_sim(targets)
    print(f"  sim rows : {n_read} read, "
          f"{sum(len(v) for v in sim.values())} kept across {len(targets)} bin(s)")

    # Our FK against MuJoCo's own hand position. Agreement means (a) the DH
    # model is right for the Menagerie arm and (b) the sim world origin IS the
    # robot base, so sim and real really are drawn in the same frame.
    allsim = pd.concat([v for v in sim.values() if len(v)], ignore_index=True) \
        if any(len(v) for v in sim.values()) else pd.DataFrame()
    if len(allsim) and "arm_ee_pos_x" in allsim:
        qs = allsim[[f"arm_q{j}" for j in range(7)]].to_numpy(float)
        mj = allsim[["arm_ee_pos_x", "arm_ee_pos_y", "arm_ee_pos_z"]].to_numpy(float)
        err = np.linalg.norm(np.array([fk_flange(q) for q in qs]) - mj, axis=1)
        print(f"  FK check : flange FK vs MuJoCo arm_ee_pos over {len(err)} sim row(s): "
              f"median {1000 * np.median(err):.2f} mm, max {1000 * err.max():.2f} mm")
        if np.median(err) > 0.005:
            print("  [WARNING] above 5 mm: the sim world origin is not the robot base, or "
                  "the arm model differs. The sim arms below are NOT in the real frame.")

    ncol = 5
    nrow = int(np.ceil(len(angles) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 4.5 * nrow), squeeze=False)
    rows = []
    for ax, a, t in zip(axes.ravel(), angles, targets):
        mine = [r for r in real if abs(wrap180(r[0] - a)) <= ANGLE_TOL_DEG]
        rows.append(panel(ax, a, mine, sim[t], t, nearest[t]))
    for ax in axes.ravel()[len(angles):]:
        ax.set_visible(False)

    # One shared, equal-aspect frame so panels compare by eye.
    for k, ax in enumerate(axes.ravel()[:len(angles)]):
        ax.set_aspect("equal")
        ax.set_xlim(0.75, -0.75)          # inverted: +y on the LEFT
        ax.set_ylim(-0.25, 0.75)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
        if k >= len(angles) - ncol:                  # bottom row only
            ax.set_xlabel("y [m]  (left +)", fontsize=7)
        ax.set_ylabel("x [m]  (forward)", fontsize=7)

    handles = [
        Line2D([], [], marker="s", color=BASE_C, ls="none", ms=8, label="Franka base (origin)"),
        Line2D([], [], marker="x", color=REAL_C, ls="none", ms=8, mew=2,
               label="real, commanded push start (get_pose_from_actions)"),
        Line2D([], [], color=REAL_C, ls="--", lw=1.2, label="real, commanded push travel"),
        Line2D([], [], color=REAL_C, lw=6, alpha=0.45, marker="o", ms=6,
               label="real, recorded arm (FK of q at window start), wide band"),
        Line2D([], [], color=SIM_C, lw=1.0, marker="o", ms=3,
               label=f"sim arm (FK of arm_q, up to {SIM_ARMS_DRAWN} per angle), thin line on top"),
        Line2D([], [], color="k", lw=2.2, label="thick arrows: mean push direction (EE local z)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"Push geometry per angle, real vs simulation, top view in the Franka base "
                 f"frame  --  {OBJ_SURFACE_PAIR}\n"
                 f"sim angle = {SIM_ANGLE_SIGN:+g} x real {SIM_ANGLE_OFFSET_DEG:+g}°   ·   "
                 f"overlapping orange and blue = the angles match   ·   "
                 f"sim: {os.path.basename(SIM_CSV_PATH)}", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    png = os.path.join(OUT_DIR, f"push_geometry_{OBJ_SURFACE_PAIR}.png")
    fig.savefig(png, dpi=130)
    plt.close(fig)

    df = pd.DataFrame(rows)
    csv = os.path.join(OUT_DIR, f"push_geometry_{OBJ_SURFACE_PAIR}.csv")
    df.to_csv(csv, index=False)

    print(f"\n  {'real':>6}{'sim':>7}{'n_r':>5}{'n_s':>6}{'Δdir [deg]':>12}"
          f"{'ΔEE along':>11}{'across [cm]':>13}{'sim postures':>14}{'sim push_dir_b':>16}")
    for r in rows:
        dd = f"{r['d_dir_deg']:+.1f}" if "d_dir_deg" in r else "--"
        da = f"{100 * r['d_ee_along_m']:+.1f}" if "d_ee_along_m" in r else "--"
        dc = f"{100 * r['d_ee_across_m']:+.1f}" if "d_ee_across_m" in r else "--"
        pb = f"{r['sim_push_dir_b_deg']:+.1f}" if "sim_push_dir_b_deg" in r else "--"
        print(f"  {r['real_angle_deg']:>+6.0f}{r['sim_angle_deg']:>+7.0f}{r['real_n']:>5}"
              f"{r['sim_n']:>6}{dd:>12}{da:>11}{dc:>13}{r.get('sim_postures', 0):>14}{pb:>16}")
    if not real:
        print("\n  Real side = COMMANDED push start, sim side = window start (after contact):")
        print("  a large ALONG offset is expected; ACROSS and Δdir are the real test.")
    multi = [r for r in rows if r.get("sim_postures", 1) > 1]
    if multi:
        print(f"\n  [NOTE] {len(multi)} angle(s) with more than one sim arm posture: "
              f"{[int(r['real_angle_deg']) for r in multi]}. The arm-dependent channels "
              f"(w, w_dir, m_eff, Lambda) differ between postures at the same angle.")
    big = [r for r in rows if abs(r.get("d_dir_deg", 0)) > 10]
    if big:
        print(f"\n  [WARNING] {len(big)} angle(s) differ in push direction by more than 10 deg. "
              f"Check SIM_ANGLE_SIGN / SIM_ANGLE_OFFSET_DEG in consts.py.")
    print(f"\n  {png}\n  {csv}")


if __name__ == "__main__":
    main()