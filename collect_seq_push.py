"""Real-robot data: several pushes of one object, for SeqPhyPush and for active pushing (later).

    cd ~/fr3_ws/active_proppush
    python collect_seq_push.py                               # asks for mass and surface
    python collect_seq_push.py --mass 1.011 --surface woodrough
    python collect_seq_push.py --mass 1.011 --surface woodrough --dry_run      # plans, never pushes

Settings: consts_seq_push.py. The motions, the planning, the camera and table checks and the FoundationPose
tracking are those of test/test_face_push.py (one tested version of the code that moves the robot).

Keys in the image window
    p plan the next push:   y push it   0-3 choose another face   other key: cancel
    e end the episode (before you move the object, or to start a new one)
    r new first image (also ends the episode)     g open / close the gripper (ends the episode)     q quit

EPISODE   pushes of one object, one after another, without moving it by hand. It ends when the object has left
          the area (terminal), after N_MAX pushes, when the object was moved by hand (found by itself),
          or with e, r, g, q.

FILES     data_seq/
            pushes.csv                              one row per push of all sessions: the table to start from
            <object><mass>-<surface>_<mu>/
              ep_<date>_<time>/
                episode.json                        object, true mass and friction, settings, calibration, end
                push_01/
                  push.json     state before, all candidate faces (possible or why not), the choice and its
                                probability, the push, state after
                  push.csv      every 10 ms of the push: velocity along the push, hand position, joints
                                (columns as in face_push_out), manipulability, effective mass
                  signals.npz   every 10 ms of creep, rest, push and retreat: joints, torques, external force
                                estimate, hand pose, controller target, Jacobian, mass matrix
                  push.png, before_color.png, before_depth.png, after_color.png, after_depth.png

A transition for learning a policy: state = the pushes so far and the object pose before; action = theta and lateral
offset; valid actions = candidates with possible = true; behaviour probability = propensity; next state = the object
pose after; terminal = the object left the area. A reward is not stored: it depends on the estimator and can be
computed later from the same files.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import io
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(HERE, "test")]
from active_proppush import consts_seq_push as S  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):     # collect_multi_angle_data.py prints its own (other) settings
    import test_face_push as X  # noqa: E402
import cv2  # noqa: E402
import panda_py  # noqa: E402
from panda_py import libfranka  # noqa: E402

C, EP, FP, aruco = X.C, X.EP, X.FP, X.aruco
FORMAT = 1
GRIPPERS = ("closed", "opened")
POLICIES = ("sim", "random", "least_pushed", "ask")
WINDOW_KEYS = "p: plan a push   e: end the episode   r: new first image   g: gripper   q: quit"


# =============================================================================
# 1. SETTINGS
# =============================================================================
def apply_settings():
    """consts_seq_push.py also sets the values that test_face_push.py uses."""
    X.FIXED_Z, X.SPEED, X.PUSH_TIME = S.FIXED_Z, S.PUSH_SPEED, S.PUSH_TIME
    X.BOX = EP.Box(*S.AREA)
    X.CAMERA_EXTRA, X.CLEAR_TABLE, X.CLEAR_OBJECT = S.CAMERA_EXTRA, S.CLEAR_TABLE, S.CLEAR_OBJECT
    if S.PUSH_TARGET_PATH != "line":
        raise SystemExit("consts.PUSH_TARGET_PATH must be 'line', as in the simulation")
    if S.GRIPPER not in GRIPPERS:
        raise SystemExit(f"consts_seq_push.GRIPPER must be one of {', '.join(GRIPPERS)}")
    if S.POLICY not in POLICIES:
        raise SystemExit(f"consts_seq_push.POLICY must be one of {', '.join(POLICIES)}")


def ask_truth(a):
    """(object dict, mass [kg], surface, mu or None): from the command line, consts_seq_push.py, or a question."""
    if a.object not in S.OBJECTS:
        raise SystemExit(f"unknown object {a.object!r}; consts_seq_push.OBJECTS has {', '.join(S.OBJECTS)}")
    obj = S.OBJECTS[a.object]
    mass, surface = a.mass, a.surface
    while mass is None:
        try:
            mass = float(input(f"Mass of the {a.object} with everything inside [kg]: "))
        except ValueError:
            print("A number in kg, for example 1.011")
    if not 0.02 < mass < 10:
        raise SystemExit(f"mass {mass} kg: not in kg?")
    while surface not in obj["mu"]:
        if surface is not None:
            print(f"Unknown surface {surface!r}.")
        surface = input(f"Surface ({', '.join(obj['mu'])}): ").strip()
    mu = obj["mu"][surface]
    print(f"\n{a.object}, {mass:g} kg, on {surface}, mu {'not measured' if mu is None else mu}")
    return obj, float(mass), surface, mu


def plain(v):
    """v as something that json can write."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


def write_json(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(plain(d), f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def git_state():
    """Commit of the code, or None."""
    try:
        r = subprocess.run(["git", "-C", HERE, "describe", "--always", "--dirty"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# =============================================================================
# 1b. GRIPPER: COMMAND, THEN CHECK THE WIDTH
# =============================================================================
CLOSED_WIDTH = 0.003             # m, at most this between the fingers counts as closed
gripper_offset = [0.0]           # m, width that is shown when the fingers touch (you confirmed it), normally 0


def gripper_ok(gripper, opened):
    """(True if the fingers are where they must be, measured width [m])."""
    s = gripper.read_once()
    w = float(s.width)
    return (w > float(s.max_width) - 0.005 and w > 0.06) if opened else w <= gripper_offset[0] + CLOSED_WIDTH, w


def set_gripper(gripper, opened):
    """Open or close the gripper and make sure that it did. Raises RuntimeError if it did not.
    Only move(), never grasp(): on 23 December grasp(0) opened the fingers when they were already closed."""
    want = "open" if opened else "closed"

    def command():
        if opened:
            return gripper.move(float(gripper.read_once().max_width), 0.1)
        return gripper.move(0.0, 0.1)

    def home():                                  # the gripper finds its limits again: opens and closes fully
        print("Gripper: homing (the fingers open and close fully) ...")
        gripper.homing()
        return command()

    for what, step in (("move", command), ("stop, then move", lambda: (gripper.stop(), command())), ("homing", home)):
        try:
            step()
        except Exception as e:                                  # noqa: BLE001  (libfranka: command failed)
            print(f"Gripper: {what}: {e}")
        ok, w = gripper_ok(gripper, opened)
        if ok:
            break
        print(f"Gripper: after '{what}' the width is {1000 * w:.1f} mm, not {want}.")
    if not ok and not opened and w < 0.02 and input(
            f"The gripper reports {1000 * w:.1f} mm. LOOK: do the fingers touch each other? y = yes: ").strip().lower() == "y":
        gripper_offset[0] = w                    # for example thicker finger pads
        ok = True
    if not ok:
        raise RuntimeError(f"the gripper is not {want} (width {1000 * w:.1f} mm). Look in Desk: is the gripper on and without an "
                           "error, is something between the fingers?")
    time.sleep(0.5)
    ok, w = gripper_ok(gripper, opened)          # still there?
    if not ok:
        raise RuntimeError(f"the gripper did not stay {want} (width {1000 * w:.1f} mm)")
    print(f"Gripper {want}: width {1000 * w:.1f} mm")


# =============================================================================
# 2. SIGNALS: EVERY ROBOT STATE FROM THE CREEP TO THE RETREAT
# =============================================================================
class Signals:
    """log(phase) for test_face_push.execute(): keeps the robot states of every phase."""

    PHASES = ("creep", "rest", "push", "retreat")
    # libfranka RobotState field -> name in signals.npz
    FIELDS = dict(q="q", dq="dq", q_d="q_d", dq_d="dq_d", tau_J="tau_J", tau_J_d="tau_J_d", dtau_J="dtau_J",
                  tau_ext_hat_filtered="tau_ext", O_F_ext_hat_K="F_ext_base", K_F_ext_hat_K="F_ext_ee", O_T_EE="T_ee")
    ONCE = ("F_T_EE", "EE_T_K", "m_ee", "m_load", "m_total", "F_x_Cee", "F_x_Cload")

    def __init__(self, model):
        self.model, self.rows, self.phase, self.ctrl, self.once, self.missing = model, [], [], None, {}, set()

    def __call__(self, phase):
        number = self.PHASES.index(phase)
        owner = self
        owner.ctrl = None

        class Step:
            ctrl = None

            def __call__(self, state, J):
                owner.add(number, state, J, self.ctrl)
        return Step()

    def get(self, thing, name, *args):
        try:
            v = getattr(thing, name)
            return np.array(v(*args) if args else v, float).ravel()
        except (AttributeError, TypeError):
            self.missing.add(name)
            return None

    def add(self, number, state, J, ctrl):
        row = {out: self.get(state, name) for name, out in self.FIELDS.items()}
        row["J"] = np.array(J, float).ravel()
        row["M"], row["coriolis"], row["gravity"] = (self.get(self.model, n, state) for n in ("mass", "coriolis", "gravity"))
        row["q_target"] = np.full(7, np.nan) if ctrl is None else np.array(ctrl.get_qd(), float).ravel()
        t = getattr(state, "time", None)
        row["t_robot"] = np.array([t.to_sec() if hasattr(t, "to_sec") else np.nan])
        row["t_host"] = np.array([time.perf_counter()])
        if not self.once:
            self.once = {n: self.get(state, n) for n in self.ONCE}
        self.phase.append(number)
        self.rows.append(row)

    def save(self, path):
        """signals.npz. Arrays (n, ...): T_ee (4x4), J (6x7: linear, angular; end effector), M (7x7) as matrices."""
        n, out = len(self.rows), dict(phase=np.array(self.phase, np.int8), phase_names=np.array(self.PHASES), dt=C.DT)
        for k in self.rows[0]:
            v = [r[k] for r in self.rows]
            if any(x is None for x in v):
                continue
            v = np.array(v)
            if k in ("T_ee", "M"):                     # libfranka: column by column
                s = 4 if k == "T_ee" else 7
                v = v.reshape(n, s, s).transpose(0, 2, 1)
            elif k == "J":
                v = v.reshape(n, 6, 7)
            out[k] = v[:, 0] if v.shape[1:] == (1,) else v
        out["t_host"] = out["t_host"] - out["t_host"][0]
        out.update({k: v for k, v in self.once.items() if v is not None})
        np.savez_compressed(path, **out)
        return n


# =============================================================================
# 3. ONE EPISODE ON DISK
# =============================================================================
INDEX = ["session", "episode", "push", "folder", "object", "mass", "mu", "surface", "size_x", "size_y", "size_z", "gripper",
         "alpha_deg", "face", "lateral_m", "p_x", "p_y", "p_z", "height_above_table_m", "poke_m",
         "obj_x", "obj_y", "obj_yaw_deg", "next_x", "next_y", "next_yaw_deg", "moved_along_m", "moved_side_m", "turned_deg",
         "policy", "human_choice", "n_possible", "propensity", "terminal", "complete"]


class Episode:
    def __init__(self, session):
        self.s, self.t0 = session, datetime.datetime.now()
        self.name = "ep_" + self.t0.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(session["pair_dir"], self.name)
        self.n, self.counts, self.last, self.events, self.end, self.gripper = 0, [0] * 4, None, [], None, None

    def write(self):
        """episode.json; written again after every change, so that it is right even after a crash."""
        if not os.path.isdir(self.dir):          # nothing pushed yet
            return
        write_json(os.path.join(self.dir, "episode.json"), dict(
            format=FORMAT, episode=self.name, started=self.t0.isoformat(timespec="seconds"), n_pushes=self.n, gripper=self.gripper,
            end=self.end or "running", terminal=self.end == "left_area", events=self.events, **self.s["info"]))

    def close(self, why):
        if self.end is None:
            self.end = why
            self.write()
            if self.n:
                print(f"--- episode {self.name} ends: {why}, {self.n} pushes")

    def moved_by_hand(self, m):
        """True if the object is not where the last push left it."""
        if self.last is None:
            return False
        d = np.hypot(*(m["position"][:2] - self.last[0]))
        turn = abs((m["yaw_deg"] - self.last[1] + 45) % 90 - 45)
        if d > S.HAND_MOVE_TOL or turn > S.HAND_TURN_TOL:
            print(f"The object has moved {1000 * d:.0f} mm and turned {turn:.0f} deg since the last push (by hand).")
            return True
        return False


def measured(m, tracker):
    """The measurement of test_face_push.measure() for push.json."""
    r = m["last"]
    return dict(position=m["position"], yaw_deg=m["yaw_deg"], tilt_deg=m["tilt_deg"], position_std_mm=m["std_mm"],
                yaw_std_deg=m["yaw_std_deg"], source=m["source"], z_error_m=m["z_error_m"], depth_image_xy=m["depth_xy"],
                T_obj2base=r["T_obj2base"], T_cam2base=r["T_cam2base"], table_z=tracker.table, table_slope=m["table_slope"],
                in_area=X.BOX.contains(m["position"][:2]))


def save_images(folder, name, res):
    if S.SAVE_IMAGES:
        for what, im in (("color", res["bgr"]), ("depth", res["depth"])):
            if not cv2.imwrite(os.path.join(folder, f"{name}_{what}.png"), im):
                print(f"  WARNING: {name}_{what}.png not written")


def save_push_csv(folder, rec):
    """push.csv: the columns of test_face_push.py plus the arm channels of collect_multi_angle_data.py."""
    v, a = np.array(rec.vel), np.array(rec.acc)[:, C.PUSH_AXIS_IDX]
    T, s0 = np.array(rec.T), C.CONTACT_WINDOW_OFFSET
    with open(os.path.join(folder, "push.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "t_s", "in_window", "v_local_z", "a_local_z", "ee_x", "ee_y", "ee_z", *[f"q{j}" for j in range(7)],
                    *[f"qd{j}" for j in range(7)], "v_local_x", "v_local_y", "w_local_x", "w_local_y", "w_local_z",
                    "manipulability", "dir_manipulability", "eff_mass", "osim_lam"])
        for i in range(len(v)):
            w.writerow([i, f"{i * C.DT:.2f}", int(s0 <= i < s0 + X.WINDOW), f"{v[i, 2]:.6f}", f"{a[i]:.5f}",
                        *(f"{x:.6f}" for x in (*T[i, :3, 3], *rec.q[i], *rec.qd[i], v[i, 0], v[i, 1], *v[i, 3:6],
                                               rec.w[i], rec.w_dir[i], rec.meff[i], rec.lam[i]))])
    v = v[:, C.PUSH_AXIS_IDX]
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    ax.axvspan(s0, s0 + X.WINDOW, color="0.9", label="60 steps for the model")
    ax.plot(v, "C0", label="EE velocity along the push")
    ax.axhline(X.SPEED, color="k", ls=":", lw=1, label="command")
    ax.set(xlabel="step (10 ms)", ylabel="m/s")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(folder, "push.png"), dpi=120)
    plt.close(fig)
    if len(v) < s0 + X.WINDOW:
        print(f"  WARNING: only {len(v)} steps recorded, fewer than the {X.WINDOW} of the model")
    print(f"  mean velocity in the 60 steps {v[s0:s0 + X.WINDOW].mean():.4f} m/s, last {v[-1]:.4f} m/s")


def add_to_index(row):
    path = os.path.join(S.DATA_SEQ_DIR, "pushes.csv")
    new = not os.path.exists(path)
    if not new:
        with open(path, newline="") as f:
            if next(csv.reader(f), None) != INDEX:
                raise RuntimeError(f"{path} has other columns: rename it")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, INDEX)
        if new:
            w.writeheader()
        w.writerow({k: "" if v is None else f"{v:.6g}" if isinstance(v, float) else v for k, v in plain(row).items()})


# =============================================================================
# 4. PLAN, CHOOSE, PUSH
# =============================================================================
def choose(cands, counts, rng):
    """(proposed candidate or None, propensity or None) of the behaviour policy among the possible faces."""
    ok = [k for k in cands if k["possible"]]
    if S.POLICY == "sim":                        # the first possible one in the simulator's order: no chance left
        return (min(ok, key=lambda k: k["sim_rank"]), 1.0) if ok else (None, None)
    pool = [k for k in ok if not k["leaves"]] or ok
    if not pool or S.POLICY == "ask":
        return None, None
    if S.POLICY == "least_pushed":
        fewest = min(counts[k["face"]] for k in pool)
        pool = [k for k in pool if counts[k["face"]] == fewest]
    return pool[int(rng.integers(len(pool)))], 1.0 / len(pool)


def recover_and_return(panda, plan, scene, q_home):
    """After a lost connection: clear the error, lift the hand straight up from where it is and go back to
    the capture pose. Asks first. Returns how far the fingertip went past the measured face [m] (< 0: not
    touched). Raises RuntimeError if anything is not clear."""
    print("\nThe connection between this computer and the robot was too slow for a moment. This is not a collision.")
    if input("LOOK at the robot. If the hand can go straight up: Enter = clear the error, lift, go back to the capture pose; "
             "n = stop here: ").strip().lower().startswith("n"):
        raise RuntimeError("stopped by you after the lost connection")
    panda.recover()
    time.sleep(1.0)
    q, T = np.asarray(panda.get_state().q, float), np.asarray(panda.get_pose())
    along = -plan["u"]
    past = float((T[:3, 3] - plan["touch"]) @ along)
    after = scene.moved(max(past, 0.0) * along[:2])
    if T[2, 3] < plan["z_safe"] - 0.005:
        up = X.way_up(q, T, plan, after)
        X.go_through(panda, up, X.DOWN_SPEED, "lift")
        q = up[-1]
    way, why = X.way_between(after, q, q_home)
    if way is None:
        raise RuntimeError(f"way back to the capture pose is not clear ({why}); the arm stays above the object")
    X.go(panda, way, X.MOVE_SPEED, "way back")
    time.sleep(0.5)
    return past


def next_push(tracker, panda, model, rng, session, ep, gripper, opened, dry_run):
    """Key 'p'. Returns (tracker result or None: mark the object again, episode)."""
    if not gripper_ok(gripper, opened)[0]:
        print("The gripper is not in the selected state any more; setting it again.")
        set_gripper(gripper, opened)
    width = gripper_ok(gripper, opened)[1]
    print("\n=== measuring the object ...")
    m = X.measure(tracker)
    res, c, yaw = m["last"], m["position"], m["yaw_deg"]
    size = tracker.bounds[1] - tracker.bounds[0]
    if m["std_mm"].max() > 1000 * FP.MAX_SPREAD or m["tilt_deg"] > FP.MAX_TILT or not np.isfinite(tracker.table):
        print(f"No push: the pose is not good enough (spread {m['std_mm'].max():.1f} mm, tilt {m['tilt_deg']:.1f} deg). "
              "Press 'r' and mark the object again.")
        return res, ep
    seen = X.seen_height(tracker, res, c[:2])
    if seen is not None and abs(seen - size[2]) > 0.02 and not session.get("size_ok"):
        print(f"WRONG SIZE? The depth image shows an object about {seen:.3f} m high, consts_seq_push.py says {size[2]:.3f} m.\n"
              "Measure the object, correct OBJECTS, and start again. A wrong height makes FoundationPose wrong.")
        if input("Go on with this size anyway? y = yes, Enter = no: ").strip().lower() != "y":
            return res, ep
        session["size_ok"] = True
    if ep.end is None and ep.moved_by_hand(m):
        ep.close("moved_by_hand")
    if ep.end is not None:
        ep = Episode(session)
    k = ep.n + 1
    print(f"{ep.name}, push {k}: object X {c[0]:.4f}, Y {c[1]:.4f} m, yaw {yaw:.1f} deg; pushing {S.FIXED_Z - tracker.table:.3f} m "
          "above the table (simulation 0.098-0.122 m)")
    if not X.BOX.contains(c[:2]):
        print("No push: the object centre is outside the area. Move the object by hand.")
        X.show_plan(tracker, res, c, yaw, {i: "area" for i in range(4)}, None,
                    ["NO PUSH: the object centre is outside the yellow area. Move it by hand.", "any key: go on"])
        cv2.waitKey(0)
        return res, ep

    # all four faces: possible, or the reason why not
    cfg = EP.PlanConfig(box=X.BOX, box_for="object_start", obj_half=(size[0] / 2, size[1] / 2), travel=X.SPEED * X.PUSH_TIME,
                        lateral_range=tuple(S.LATERAL_RANGE))
    cands, _ = EP.plan_candidates(c[:2], yaw, cfg, rng, ep.counts, dz=0.0, poke=X.OVERTRAVEL)
    for rank, cand in enumerate(cands):          # the order in which the simulation tries them
        cand["sim_rank"] = rank
    cands.sort(key=lambda q: q["face"])
    scene = X.Scene(c[:2], yaw, size, tracker.table, tracker.T_cam2ee, opened, m["table_slope"])
    q_home, plans = np.asarray(panda.get_state().q, float), {}
    for cand in cands:
        plan, why = X.plan_push(cand, scene, q_home)
        cand.update(possible=plan is not None, reason=why)
        text = f"  face {cand['face']}, alpha {cand['theta']:7.1f} deg: "
        if plan is None:
            print(text + f"not possible, {why}")
            continue
        plans[cand["face"]] = plan
        cand.update(contact=plan["touch"], end=plan["end"], q_contact=plan["q_touch"], q_end=plan["q_end"],
                    gap_table_m=plan["gap"][0], gap_part=plan["gap"][1])
        print(text + f"possible, lateral {1000 * cand['lateral']:+.1f} mm, {plan['gap'][1]} {1000 * plan['gap'][0]:.0f} mm above the table"
              + (", moves the object out of the area (ends the episode)" if cand["leaves"] else ""))
    status = {q["face"]: "arm" if not q["possible"] else "area" if q["leaves"] else "ok" for q in cands}
    if not plans:
        print("No push possible from here. Move or turn the object by hand.")
        X.show_plan(tracker, res, c, yaw, status, None, ["NO PUSH POSSIBLE. Reasons: see the terminal.", "any key: go on"])
        cv2.waitKey(0)
        ep.events.append(dict(after_push=ep.n, event="no_push_possible", object=measured(m, tracker), candidates=cands))
        ep.close("no_push_possible")
        return res, ep

    proposed, prob = choose(cands, ep.counts, rng)
    pick = proposed
    while True:
        name = "choose a face" if pick is None else f"face {pick['face']}, alpha {pick['theta']:.1f} deg"
        X.show_plan(tracker, res, c, yaw, status, None if pick is None else plans[pick["face"]],
                    [f"{'DRY RUN  ' if dry_run else ''}PUSH {k}: {name}   ({S.POLICY}), gripper {'OPEN' if opened else 'closed'}",
                     f"{'' if pick is None else 'y: push   '}{'/'.join(str(f) for f in sorted(plans))}: choose the face   other key: cancel"])
        if not dry_run and pick is not None:
            print(f">>> {name}: y = THE ROBOT MOVES AND PUSHES, or another face number; other key = cancel")
        key = cv2.waitKey(0) & 0xFF
        if chr(key) in "0123" and int(chr(key)) not in plans:
            print(f"Face {chr(key)} is not possible (reason above).")
            continue
        if chr(key) in "0123":
            pick = next(q for q in cands if q["face"] == int(chr(key)))
            continue
        break
    if key != ord("y") or pick is None or dry_run:
        print("Cancelled." if not dry_run else "Dry run: no push.")
        return res, ep
    human = pick is not proposed
    plan, d = plans[pick["face"]], -plans[pick["face"]]["u"]

    folder = os.path.join(ep.dir, f"push_{k:02d}")
    os.makedirs(folder)
    ep.gripper = "opened" if opened else "closed"
    save_images(folder, "before", res)
    info = dict(format=FORMAT, episode=ep.name, push=k, complete=False, time=datetime.datetime.now().isoformat(timespec="seconds"),
                gripper="opened" if opened else "closed", gripper_width_m=width, before=measured(m, tracker), candidates=cands,
                decision=dict(policy=S.POLICY, proposed_face=None if proposed is None else proposed["face"], face=pick["face"],
                              human_choice=human, propensity=None if human else prob, n_possible=len(plans),
                              times_pushed_before=list(ep.counts), lateral_range=S.LATERAL_RANGE),
                action=dict(alpha_deg=pick["theta"], face=pick["face"], lateral_m=pick["lateral"], leaves_area=pick["leaves"]))
    path = os.path.join(folder, "push.json")
    write_json(path, info)                       # the decision is kept even if the motion fails
    signals = Signals(model)

    def index_row():
        """The row of this push in pushes.csv, without the object pose after it."""
        row, a, inf = dict.fromkeys(INDEX), info["action"], session["info"]
        row.update(session=session["name"], episode=ep.name, push=k, folder=os.path.relpath(folder, S.DATA_SEQ_DIR), object=inf["object"],
                   mass=inf["mass"], mu=inf["mu"], surface=inf["surface"], size_x=size[0], size_y=size[1], size_z=size[2], gripper=info["gripper"],
                   alpha_deg=a["alpha_deg"], face=a["face"], lateral_m=a["lateral_m"], p_x=a["p"][0], p_y=a["p"][1], p_z=a["p"][2],
                   height_above_table_m=a["height_above_table_m"], obj_x=c[0], obj_y=c[1], obj_yaw_deg=yaw, policy=S.POLICY,
                   human_choice=int(human), n_possible=len(plans), propensity=info["decision"]["propensity"], terminal=0, complete=0)
        return row

    def on_recorded(rec, T0, T1):
        info["action"].update(p=T0[:3, 3], T_start=T0, T_end=T1, height_above_table_m=float(T0[2, 3] - scene.floor(T0[:2, 3])),
                              window=[C.CONTACT_WINDOW_OFFSET, C.CONTACT_WINDOW_OFFSET + X.WINDOW])
        save_push_csv(folder, rec)
        n = signals.save(os.path.join(folder, "signals.npz"))
        write_json(path, info)
        ep.n = k
        ep.counts[pick["face"]] += 1
        ep.last = None
        ep.write()
        print(f"  {n} robot states saved" + (f"; not offered by this libfranka: {', '.join(sorted(signals.missing))}"
                                              if signals.missing else ""))

    try:
        T1 = X.execute(panda, model, plan, scene, q_home, on_recorded, log=signals)
    except RuntimeError as e:
        if signals.rows and not os.path.exists(os.path.join(folder, "signals.npz")):
            signals.save(os.path.join(folder, "signals.npz"))        # what was recorded until the stop
        lost = C._is_connection_error(e)                              # pylint: disable=protected-access
        ep.events.append(dict(push=k, event="connection_lost" if lost else "robot_stopped", text=str(e), recorded=ep.n == k))
        ep.write()
        if ep.n == k:                            # the push itself is complete: keep it in the table, without the pose after
            add_to_index(index_row())
        if not lost:
            ep.close("robot_stopped")
            raise
        try:
            past = recover_and_return(panda, plan, scene, q_home)
        except RuntimeError:
            ep.close("robot_stopped")
            raise
        for _ in range(30):
            tracker.cam.pipeline.wait_for_frames()
        if ep.n != k:                            # not recorded: keep the files, but not as a push
            aborted = folder + "_aborted_" + datetime.datetime.now().strftime("%H%M%S")
            os.rename(folder, aborted)
            print(f"  this push is not in the data (files: {aborted})")
        if ep.n == k or past > -0.005:           # the object was, or may have been, pushed
            ep.close("connection_lost")
            tracker.last = tracker.last.copy()
            tracker.last[:3, 3] += max(past, 0.0) * d
            return tracker.register_again(), ep
        print("The object was not touched: the episode goes on. Press 'p'.")
        return tracker.register_again(), ep

    # where the object must be now: it moved with the fingertip
    shift = float((T1[:3, 3] - plan["touch"]) @ d)
    tracker.last = tracker.last.copy()
    tracker.last[:3, 3] += shift * d
    for _ in range(30):
        tracker.cam.pipeline.wait_for_frames()
    row, a = index_row(), info["action"]
    try:
        res = tracker.register_again()
    except FP.PoseError:
        add_to_index(row)
        raise
    if res is None:
        print("The object was not found again after the push. Mark it.")
        add_to_index(row)
        ep.close("object_lost")
        return None, ep
    m2 = X.measure(tracker)
    res, mv = m2["last"], (m2["position"] - c)[:2]
    save_images(folder, "after", res)
    side = np.array([-d[1], d[0]])
    turned = float((m2["yaw_deg"] - yaw + 45) % 90 - 45)
    hand = float((T1[:3, 3] - a["p"]) @ d)
    after = measured(m2, tracker)
    left = not after["in_area"]
    result = dict(moved_along_m=float(mv @ d[:2]), moved_side_m=float(mv @ side), turned_deg=turned,
                  poke_estimate_m=float(mv @ d[:2]) - hand, hand_farthest=T1[:3, 3], terminal=left)
    info.update(after=after, result=result, complete=True)
    write_json(path, info)
    row.update(poke_m=result["poke_estimate_m"], next_x=m2["position"][0], next_y=m2["position"][1], next_yaw_deg=m2["yaw_deg"],
               moved_along_m=result["moved_along_m"], moved_side_m=result["moved_side_m"], turned_deg=turned, terminal=int(left), complete=1)
    add_to_index(row)
    ep.last = (m2["position"][:2].copy(), m2["yaw_deg"])
    print(f"Object moved {1000 * mv @ d[:2]:.1f} mm along the push, {1000 * mv @ side:+.1f} mm sideways, turned {turned:+.1f} deg; "
          f"poke about {1000 * result['poke_estimate_m']:.1f} mm\n  -> {folder}")
    if left:
        ep.close("left_area")
    elif ep.n >= S.N_MAX:
        ep.close("n_max")
    return res, ep


# =============================================================================
# 5. MAIN LOOP
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default=S.OBJ)
    ap.add_argument("--mass", type=float, default=S.M_GT, help="kg")
    ap.add_argument("--surface", default=S.SURFACE)
    ap.add_argument("--policy", choices=POLICIES, default=S.POLICY)
    ap.add_argument("--gripper", choices=GRIPPERS, default=getattr(S, "GRIPPER", "closed"))
    ap.add_argument("--home_gripper", action="store_true",
                    help="the gripper finds its limits again first; use it if the printed width is wrong")
    ap.add_argument("--notes", default=S.NOTES)
    ap.add_argument("--seed", type=int, default=None, help="default: a new one every session; it is saved")
    ap.add_argument("--dry_run", action="store_true", help="goes to the capture pose, plans, never pushes")
    a = ap.parse_args(argv)
    S.POLICY, S.GRIPPER = a.policy, a.gripper
    apply_settings()
    obj, mass, surface, mu = ask_truth(a)
    fp = ["--box", *map(str, obj["size"]), "--url", S.FP_URL]
    if len(set(obj["size"])) == 1:
        fp = ["--cube", str(obj["size"][0]), "--url", S.FP_URL]
    if obj.get("open_top"):
        fp += ["--open_top", *map(str, obj["open_top"])]
    fa = FP.make_parser("").parse_args(fp)

    now = datetime.datetime.now()
    seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % 2 ** 32)
    T_cam2ee = aruco.load_calibration(aruco.LOADED_T_CAM2EE)
    pair = f"{a.object}{mass:g}-{surface}_{'unknown' if mu is None else mu}"
    session = dict(name=now.strftime("%Y%m%d_%H%M%S"), pair_dir=os.path.join(S.DATA_SEQ_DIR, pair))
    session["info"] = dict(
        session=session["name"], object=a.object, size=obj["size"], open_top=obj.get("open_top"), mass=mass, mu=mu, surface=surface,
        notes=a.notes, seed=seed, policy=S.POLICY, n_max=S.N_MAX, area=S.AREA, fixed_z=S.FIXED_Z, push_speed=S.PUSH_SPEED,
        push_time=S.PUSH_TIME, lateral_range=S.LATERAL_RANGE, creep_speed=X.CREEP_SPEED, overtravel=X.OVERTRAVEL, rest_s=X.SETTLE,
        retreat=[X.RETREAT, X.RETREAT_SPEED], dt=C.DT, window_offset=C.CONTACT_WINDOW_OFFSET, window_steps=X.WINDOW,
        stiffness=C.CTRL_STIFFNESS, damping=C.CTRL_DAMPING, camera_extra=S.CAMERA_EXTRA, clear_table=S.CLEAR_TABLE,
        clear_object=S.CLEAR_OBJECT, T_cam2ee=T_cam2ee, calibration=aruco.LOADED_T_CAM2EE, code=git_state())

    client = FP.connect_server(fa)
    print(f"Connecting to Robot ({aruco.HOSTNAME})...")
    panda = panda_py.Panda(aruco.HOSTNAME)
    input(f">>> THE ROBOT WILL MOVE home and to the capture pose, gripper "
          f"{S.GRIPPER.upper()}. Enter = go, Ctrl-C = stop: ")
    if not aruco.go_home(panda):
        return
    gripper, opened = libfranka.Gripper(aruco.HOSTNAME), S.GRIPPER == "opened"
    try:
        if a.home_gripper:
            print("Gripper: homing (the fingers open and close fully) ...")
            gripper.homing()
        set_gripper(gripper, opened)
    except RuntimeError as e:
        raise SystemExit(f"STOPPED: {e}")
    if not aruco.move_to_capture_pose(panda, aruco.X_OFFSET, aruco.Z_OFFSET):
        return
    X.time.sleep(0.5)
    model = panda.get_model()

    camera, tracker = FP.Camera(), None
    rng, ep = np.random.default_rng(seed), Episode(session)
    session["info"].update(K=camera.K, depth_scale=camera.depth_scale)
    try:
        tracker = FP.ObjectPose(fa, client, camera, panda, T_cam2ee)
        res = tracker.register()
        while res is not None:
            view = X.object_view(tracker, res)
            p, yaw, _ = FP.describe(res["T_obj2base"], tracker.bounds.mean(0))
            X.draw_faces(view, tracker, res, p, yaw)
            state = f"{ep.name}: {ep.n} pushes" if ep.end is None else f"episode ended ({ep.end}); p starts a new one"
            cv2.imshow(FP.WINDOW, X.with_text(view, [f"object X {p[0]:.3f}  Y {p[1]:.3f} m  yaw {yaw:.1f} deg   {state}   gripper: "
                                                     f"{'OPEN' if opened else 'closed'}", WINDOW_KEYS]))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                ep.close("quit")
                break
            try:
                if key == ord("e"):
                    ep.close("ended_by_key")
                    res = tracker.track()
                elif key == ord("r"):
                    ep.close("new_first_image")
                    res = tracker.register()
                elif key == ord("g"):
                    ep.close("gripper_changed")               # one gripper state per episode
                    opened = not opened
                    set_gripper(gripper, opened)
                    if opened:
                        print("The simulated data are with a closed gripper only.")
                    res = tracker.track()
                elif key == ord("p"):
                    res, ep = next_push(tracker, panda, model, rng, session, ep, gripper, opened, a.dry_run)
                    res = res or tracker.register()
                else:
                    res = tracker.track()
            except FP.PoseError as e:
                print(f"FoundationPose failed: {e}\nTake a new first image.")
                ep.close("tracking_failed")
                res = tracker.register()
    except KeyboardInterrupt:
        print("\nStopped. The arm stays where it is.")
    except RuntimeError as e:
        print(f"\nSTOPPED: {e}\nThe arm stays where it is. Move it away by hand (guiding mode) before you start again.")
    finally:
        ep.close("stopped")
        camera.stop()
        cv2.destroyAllWindows()
        if tracker is not None and tracker.info is not None:
            try:
                client.remove_object(FP.NAME)
            except FP.PoseError:
                pass


if __name__ == "__main__":
    main()
