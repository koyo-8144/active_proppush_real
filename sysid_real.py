"""Real-arm measurements for the sim-vs-real comparison (FR3 / Panda, panda-py).

Run from the folder that contains active_proppush/:
    python -m active_proppush.sysid_real                       # all three tests
    python -m active_proppush.sysid_real --test static         # one test only
    python -m active_proppush.sysid_real --test sweep --joints 1 2 4 --speeds 0.1 0.2
    python -m active_proppush.sysid_real --gripper closed      # close the fingers first

Three tests, each saved as one .npz in active_proppush/data/sysid/<stamp>/:

  static  The arm stops at 7 postures. At each it records libfranka's own model
          (mass matrix M(q), gravity g(q), flange Jacobian) and the measured torques
          (tau_J, tau_ext_hat_filtered). Also the end-effector settings from Desk
          (m_ee, F_x_Cee, I_ee, m_load). Compares later with MuJoCo's M(q), g(q).
  sweep   One joint at a time moves at constant speed, both ways, under the same
          IntegratedVelocity gains as the pushes (consts.CTRL_STIFFNESS / DAMPING).
          At constant speed the controller torque tau = K (q_d - q) - D dq only fights
          the joint's own resistance: dry friction F_c sign(dq) + viscous b dq.
  excite  All joints follow small smooth sine waves together (20 s). The sim replays
          the same joint target, so any difference in the response shows the combined
          effect of inertia, friction and damping.

The arm commands are the joint TARGET q_d (as the line-plan push): every tick sends
(q_plan[k] - q_d) / DT, so the sim can replay q_plan exactly.

Then, on the sim computer (data_collection folder):
    python sysid_sim.py --real <stamp folder> --robot fr3 --gripper closed
    python sysid_compare.py --real <stamp folder>

SAFETY: tests start from Franka's "ready" pose, well above the table. The sweep moves
one joint by +-SWEEP_AMPL/2 rad (default +-0.15 rad); the hand moves up to ~15 cm.
Keep the space around the arm clear and keep the user stop in your hand. The static
test also visits the push start pose consts.PUSHSET_Q: the table there must be empty.
"""
import argparse
import os
import time

import numpy as np

from .collect_multi_angle_data import (DT, NUM_ARM_JOINTS, CTRL_STIFFNESS, CTRL_DAMPING,
                                       DATA_DIR, make_controller, mass_matrix,
                                       set_gripper, gripper_open_width)
from .consts import HOSTNAME, PUSHSET_Q
import panda_py
from panda_py import libfranka

# Franka "ready" pose: hand about 0.48 m above the base, pointing down.
READY_Q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])

# FR3 joint limits (rad) from Franka's FR3 datasheet as I know it: CHECK against your
# robot's documentation. Used only to refuse a motion that comes closer than LIMIT_MARGIN.
Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
LIMIT_MARGIN = 0.15

SWEEP_SPEEDS = [0.05, 0.1, 0.2, 0.4]       # rad/s
SWEEP_AMPL = 0.3                           # rad, length of each measured stroke
SWEEP_RAMP = 0.25                          # s, smooth speed-up / slow-down per stroke
EXCITE_T = 20.0                            # s
EXCITE_A = 0.05                            # rad per joint (main sine)
EXCITE_F1 = [0.20, 0.27, 0.33, 0.40, 0.47, 0.53, 0.60]   # Hz, a different one per joint
EXCITE_F2_RATIO = 2.5                      # second sine: 2.5 x f1, half the amplitude
MOVE_SPEED = 0.1                           # speed_factor for move_to_joint_position

STATIC_POSTURES = {
    "ready": READY_Q,
    "j2+0.3": READY_Q + [0, 0.3, 0, 0, 0, 0, 0],
    "j2-0.3_j4+0.4": READY_Q + [0, -0.3, 0, 0.4, 0, 0, 0],
    "j1+0.6": READY_Q + [0.6, 0, 0, 0, 0, 0, 0],
    "j3+0.5_j5-0.5": READY_Q + [0, 0, 0.5, 0, -0.5, 0, 0],
    "j6+0.5_j7-0.6": READY_Q + [0, 0, 0, 0, 0, 0.5, -0.6],
    "pushset": np.asarray(PUSHSET_Q, float),
}

STATE_FIELDS = ("q", "dq", "tau_J", "tau_J_d", "tau_ext_hat_filtered")
HAND_FIELDS = ("m_ee", "F_x_Cee", "I_ee", "m_load", "F_x_Cload", "I_load",
               "m_total", "F_x_Ctotal", "I_total")


def field(state, name):
    """A RobotState field as a float array, or None if this panda-py build lacks it."""
    v = getattr(state, name, None)
    return None if v is None else np.asarray(v, dtype=float).ravel()


def check_limits(q, what):
    q = np.asarray(q, float)
    bad = np.where((q < Q_MIN + LIMIT_MARGIN) | (q > Q_MAX - LIMIT_MARGIN))[0]
    if bad.size:
        raise SystemExit(f"{what}: joint(s) {[int(b) + 1 for b in bad]} within {LIMIT_MARGIN} "
                         f"rad of the limit (q = {np.round(q, 3).tolist()}); not moving")


def move(panda, q, what):
    check_limits(q, what)
    if not panda.move_to_joint_position(np.asarray(q, float), speed_factor=MOVE_SPEED):
        raise SystemExit(f"move to {what} failed")
    time.sleep(0.5)


def gravity_vector(model, state):
    """libfranka g(q) if panda-py exposes Model.gravity, else None (reported)."""
    fn = getattr(model, "gravity", None)
    if fn is None:
        return None
    try:
        return np.asarray(fn(state), float).ravel()[:NUM_ARM_JOINTS]
    except TypeError:
        return None


def flange_jacobian(model, state):
    return np.array(model.zero_jacobian(libfranka.Frame.kFlange, state)).reshape(
        (6, 7), order="F")


def run_plan(panda, q_plan):
    """Track q_plan (n x 7, one row per DT tick) with IntegratedVelocity. Logs per tick
    t, q, dq, q_d (controller target, read before the command) and the torque fields."""
    ctrl = make_controller()
    log = {k: [] for k in ("t", "qd") + STATE_FIELDS}
    panda.start_controller(ctrl)
    try:
        with panda.create_context(frequency=1 / DT) as ctx:
            t0 = time.monotonic()
            k = 0
            while ctx.ok() and k < len(q_plan):
                state = panda.get_state()
                qd = np.asarray(ctrl.get_qd(), dtype=float).ravel()
                ctrl.set_control((q_plan[k] - qd) / DT)
                log["t"].append(time.monotonic() - t0)
                log["qd"].append(qd)
                for f in STATE_FIELDS:
                    v = field(state, f)
                    log[f].append(np.full(7, np.nan) if v is None else v[:7])
                k += 1
    finally:
        panda.stop_controller()
    if len(log["t"]) < len(q_plan):
        print(f"  [WARNING] stopped after {len(log['t'])}/{len(q_plan)} ticks")
    return {k: np.asarray(v, float) for k, v in log.items()}


def smooth_stroke(q_from, q_to, speed):
    """Joint path from q_from to q_to at constant speed with cosine ramps, sampled at DT."""
    d = np.asarray(q_to, float) - np.asarray(q_from, float)
    L = float(np.max(np.abs(d)))
    if L == 0:
        return np.asarray(q_from, float)[None]
    T = L / speed + SWEEP_RAMP                   # area under the ramped speed profile = L
    n = int(np.ceil(T / DT))
    t = np.arange(1, n + 1) * DT
    v = np.ones_like(t)
    up = t < SWEEP_RAMP
    v[up] = 0.5 * (1 - np.cos(np.pi * t[up] / SWEEP_RAMP))
    dn = t > T - SWEEP_RAMP
    v[dn] = 0.5 * (1 - np.cos(np.pi * (T - t[dn]) / SWEEP_RAMP))
    s = np.cumsum(v)
    s /= s[-1]
    return np.asarray(q_from, float) + s[:, None] * d


def hold(q, seconds):
    return np.repeat(np.asarray(q, float)[None], int(round(seconds / DT)), axis=0)


def hand_info(state):
    out = {}
    for f in HAND_FIELDS:
        v = field(state, f)
        if v is not None:
            out[f] = v
    return out


def test_static(panda, model, out):
    rec = {k: [] for k in ("q", "M", "g", "J_flange", "O_T_EE", "tau_J", "tau_ext")}
    names = []
    g_missing = False
    for name, q in STATIC_POSTURES.items():
        print(f"[static] {name}")
        move(panda, READY_Q, "ready")             # every posture is reached from ready
        move(panda, q, f"static posture {name}")
        time.sleep(1.0)
        samples = []
        for _ in range(50):                       # 0.5 s of states, averaged
            samples.append(panda.get_state())
            time.sleep(0.01)
        st = samples[-1]
        g = gravity_vector(model, st)
        g_missing |= g is None
        rec["q"].append(np.mean([field(s, "q")[:7] for s in samples], axis=0))
        rec["M"].append(mass_matrix(model, st))
        rec["g"].append(np.full(7, np.nan) if g is None else g)
        rec["J_flange"].append(flange_jacobian(model, st))
        rec["O_T_EE"].append(np.asarray(st.O_T_EE, float).reshape(4, 4, order="F"))
        for key, f in (("tau_J", "tau_J"), ("tau_ext", "tau_ext_hat_filtered")):
            vals = [field(s, f) for s in samples]
            rec[key].append(np.full(7, np.nan) if vals[0] is None
                            else np.mean([v[:7] for v in vals], axis=0))
        names.append(name)
    if g_missing:
        print("[static] panda-py's Model has no usable gravity(state): g(q) not compared")
    path = os.path.join(out, "static.npz")
    np.savez(path, names=np.array(names), **{k: np.asarray(v) for k, v in rec.items()},
             **{f"hand_{k}": v for k, v in hand_info(panda.get_state()).items()})
    print(f"[static] -> {path}")
    move(panda, READY_Q, "ready")


def test_sweep(panda, out, joints, speeds):
    runs = []
    for j in joints:
        i = j - 1
        for v in speeds:
            q0 = READY_Q.copy()
            a, b = q0.copy(), q0.copy()
            a[i] += SWEEP_AMPL / 2
            b[i] -= SWEEP_AMPL / 2
            check_limits(a, f"sweep joint {j}")
            check_limits(b, f"sweep joint {j}")
            plan = np.vstack([hold(q0, 1.0), smooth_stroke(q0, a, v), hold(a, 0.5),
                              smooth_stroke(a, b, v), hold(b, 0.5),       # measured: -
                              smooth_stroke(b, a, v), hold(a, 0.5),       # measured: +
                              smooth_stroke(a, q0, v), hold(q0, 0.5)])
            print(f"[sweep] joint {j}  {v:.2f} rad/s  ({len(plan) * DT:.1f} s)")
            move(panda, q0, "ready")
            log = run_plan(panda, plan)
            log["q_plan"] = plan
            runs.append((j, v, log))
    path = os.path.join(out, "sweep.npz")
    data = {"joints": np.array([r[0] for r in runs]), "speeds": np.array([r[1] for r in runs])}
    for n, (_, _, log) in enumerate(runs):
        for k, val in log.items():
            data[f"r{n}_{k}"] = val
    np.savez(path, **data)
    print(f"[sweep] -> {path}")


def excite_plan():
    t = np.arange(int(round(EXCITE_T / DT))) * DT
    env = np.clip(np.minimum(t, EXCITE_T - t) / 2.0, 0, 1)       # 2 s fade in / out
    env = 0.5 * (1 - np.cos(np.pi * env))
    f1 = np.asarray(EXCITE_F1)
    s = (np.sin(2 * np.pi * t[:, None] * f1)
         + 0.5 * np.sin(2 * np.pi * t[:, None] * f1 * EXCITE_F2_RATIO))
    return READY_Q + EXCITE_A * env[:, None] * s


def test_excite(panda, out):
    plan = np.vstack([hold(READY_Q, 1.0), excite_plan(), hold(READY_Q, 1.0)])
    for q in plan[::50]:
        check_limits(q, "excite")
    qv = np.abs(np.diff(plan, axis=0)).max(axis=0) / DT
    print(f"[excite] {len(plan) * DT:.0f} s, peak joint speed {qv.max():.2f} rad/s")
    move(panda, READY_Q, "ready")
    log = run_plan(panda, plan)
    log["q_plan"] = plan
    path = os.path.join(out, "excite.npz")
    np.savez(path, **log)
    print(f"[excite] -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", choices=("all", "static", "sweep", "excite"), default="all")
    ap.add_argument("--joints", type=int, nargs="+", default=list(range(1, 8)))
    ap.add_argument("--speeds", type=float, nargs="+", default=SWEEP_SPEEDS)
    ap.add_argument("--gripper", choices=("keep", "closed", "opened"), default="keep",
                    help="set the fingers first (the sim run must use the same state)")
    ap.add_argument("--out", default=None, help="default data/sysid/<date_time>")
    ap.add_argument("--yes", action="store_true", help="skip the 'workspace clear?' prompt")
    a = ap.parse_args()
    if max(a.speeds) > 0.5:
        raise SystemExit("--speeds above 0.5 rad/s are not allowed in this test")

    out = a.out or os.path.join(DATA_DIR, "sysid", time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(out, exist_ok=True)
    panda = panda_py.Panda(HOSTNAME)
    model = panda.get_model()
    gripper = libfranka.Gripper(HOSTNAME)
    if a.gripper != "keep":
        set_gripper(gripper, a.gripper == "closed",
                    None if a.gripper == "closed" else gripper_open_width(gripper))
    width = float(gripper.read_once().width)

    st = panda.get_state()
    meta = dict(hostname=HOSTNAME, dt=DT, kp=CTRL_STIFFNESS, kd=CTRL_DAMPING,
                ready_q=READY_Q, gripper_width=width, gripper_mode=a.gripper,
                stamp=os.path.basename(out.rstrip("/")),
                missing_fields=np.array([f for f in STATE_FIELDS + HAND_FIELDS
                                         if field(st, f) is None]))
    np.savez(os.path.join(out, "meta.npz"), **meta,
             **{f"hand_{k}": v for k, v in hand_info(st).items()})
    print(f"gains Kp {CTRL_STIFFNESS.tolist()}  Kd {CTRL_DAMPING.tolist()}")
    print(f"gripper width {width:.4f} m; Desk end-effector m_ee = {field(st, 'm_ee')} kg")
    if len(meta["missing_fields"]):
        print(f"RobotState fields not in this panda-py: {meta['missing_fields'].tolist()}")
    if not a.yes:
        input("Arm goes to the ready pose and moves up to ~15 cm around it. "
              "Workspace and table clear, user stop in hand? Enter to start, Ctrl-C to stop. ")

    move(panda, READY_Q, "ready")
    if a.test in ("all", "static"):
        test_static(panda, model, out)
    if a.test in ("all", "sweep"):
        test_sweep(panda, out, a.joints, a.speeds)
    if a.test in ("all", "excite"):
        test_excite(panda, out)
    move(panda, READY_Q, "ready")
    print(f"\ndone -> {out}\ncopy this folder to the sim computer for sysid_sim.py")


if __name__ == "__main__":
    main()
