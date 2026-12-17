"""
Real-Franka push data collection, multi-angle, gripper closed and opened.

START MODE (consts.START_MODE)
    approach  as before: push from the pushset, 12 cm off the object, through the
              impact; the window is anchored at the impact peak.
    contact   after the set phase the robot stays where it is; you place the object
              against the closed gripper by hand and press Enter (or it waits
              CONTACT_WAIT s), then after CONTACT_SETTLE it pushes from rest for
              CONTACT_PUSH_DURATION, then (after CONTACT_RETREAT_DELAY) backs off
              CONTACT_RETREAT along the push line at CONTACT_RETREAT_SPEED. The
              window is the first 60 steps of the push from CONTACT_WINDOW_OFFSET. Data go to <rand|manual>_multi_angle_contact/
              and the metadata carry START_MODE=contact, so the evaluation scripts
              keep the two modes apart.

For every trial (one push angle) the same push is executed twice, first with the
gripper closed and then with it opened, and each is saved under
    data/<rand|manual>_multi_angle/<gripper_closed|gripper_opened>/<OBJ_SURFACE_PAIR>/

Per control step it records, for the push:
    local velocity / acceleration along the push axis
    manipulability w and directional manipulability w_dir   (kEndEffector)
    effective mass m_eff and mean translational Lambda      (kFlange, see below)
    joint configuration q0..q6
"""

import csv
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import panda_py
from panda_py import libfranka, controllers

from .consts import HOSTNAME, USER_NAME, PASSWORD, NUM_ACTION
from .consts import IK_REF
from . import franka_ik
from .consts import (FIXED_Z, OBJ_SIZE, OBJ_SURFACE_PAIR, M_GT, MU_GT,
                               OBJ, USE_MANUAL_ACTIONS, GRIPPER_MODE, OBJ_POS, _MAG)
from .consts import (START_MODE, CONTACT_WAIT, CONTACT_SETTLE,
                     CONTACT_PUSH_DURATION, CONTACT_WINDOW_OFFSET)
try:
    from .consts import CONTACT_RETREAT, CONTACT_RETREAT_SPEED, CONTACT_RETREAT_DELAY
except ImportError:
    CONTACT_RETREAT, CONTACT_RETREAT_SPEED, CONTACT_RETREAT_DELAY = 0.0, 0.05, 0.0

try:
    from .consts import (PUSH_LEVEL, PUSH_HOLD_ORIENTATION, PUSH_HOLD_LINE, PUSH_K_ROT,
                         PUSH_W_MAX, PUSH_K_LINE, PUSH_V_CORR_MAX)
except ImportError:            # consts.py from before 2026-12-10: the push as before
    PUSH_LEVEL = PUSH_HOLD_ORIENTATION = PUSH_HOLD_LINE = False
    PUSH_K_ROT, PUSH_W_MAX, PUSH_K_LINE, PUSH_V_CORR_MAX = 5.0, 0.3, 5.0, 0.02

try:
    from .consts import PUSH_TARGET_PATH, CTRL_STIFFNESS, CTRL_DAMPING
except ImportError:            # consts.py from before 2026-12-14: the push as before
    PUSH_TARGET_PATH = "twist"
    CTRL_STIFFNESS = [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0]
    CTRL_DAMPING = [50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0]
if PUSH_TARGET_PATH not in ("line", "twist"):
    raise SystemExit(f"consts.PUSH_TARGET_PATH must be 'line' or 'twist', not {PUSH_TARGET_PATH!r}")
if PUSH_TARGET_PATH == "line" and (PUSH_HOLD_ORIENTATION or PUSH_HOLD_LINE):
    raise SystemExit("consts.PUSH_TARGET_PATH = 'line' plans the target on the line itself; "
                     "it does not combine with PUSH_HOLD_ORIENTATION / PUSH_HOLD_LINE")
CTRL_STIFFNESS = np.asarray(CTRL_STIFFNESS, dtype=float)
CTRL_DAMPING = np.asarray(CTRL_DAMPING, dtype=float)
CTRL_LAG_T = CTRL_DAMPING / CTRL_STIFFNESS      # s, steady joint lag = T_i * dq_i

log = logging.getLogger(__name__)

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
username = USER_NAME
password = PASSWORD

# Trials per session. None = adapt: len(MANUAL_A0) with USE_MANUAL_ACTIONS (one
# trial per listed angle), else NUM_RANDOM_TRIALS_DEFAULT. A number fixes it (with
# manual actions it may not exceed len(MANUAL_A0)).
NUM_RANDOM_TRIALS = None
NUM_RANDOM_TRIALS_DEFAULT = 10

# Output root: always <this script's folder>/data, whatever folder the script is
# launched from (e.g. `python -m active_proppush.collect_multi_angle_data` from ~/panda-py).
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Gripper states executed for every trial, in this order (True = closed,
# False = opened). Set by GRIPPER_MODE in consts.py: "closed", "opened" or "both".
_GRIPPER_STATES = {"closed": (True,), "opened": (False,), "both": (True, False)}
if GRIPPER_MODE not in _GRIPPER_STATES:
    raise ValueError(f"consts.GRIPPER_MODE must be one of {list(_GRIPPER_STATES)}, "
                     f"got {GRIPPER_MODE!r}")
GRIPPER_STATES = _GRIPPER_STATES[GRIPPER_MODE]
# Opening width in m. None = fully open, i.e. the gripper's own max_width as
# reported by libfranka (about 0.08 m for the Franka Hand).
GRIPPER_OPEN_WIDTH = None

# =============================================================================
# ACTION SOURCE
#
# False -> a0 sampled from +/-[0.3, 0.7], reproducible via RANDOM_SEED.
# True  -> a0 taken from MANUAL_A0 in order, so trial N is the SAME push angle in
#          every object-surface folder. That makes the per-angle comparison across
#          objects exact: the eval scripts group by PUSH_ANGLE_DEG, and with random
#          sampling two folders only share angles because they share a seed.
#
# The angle magnitudes _MAG are set in consts.py. With NUM_RANDOM_TRIALS = None the
# session runs one trial per MANUAL_A0 entry, so changing consts._MAG is all it takes
# to change the angle set.
# =============================================================================
MANUAL_A0 = [-m for m in _MAG] + _MAG          # 2*len(_MAG) values, negative side first

# a1 is only applied when NUM_ACTION == 2 (it sets the yaw offset in Phase 2); with
# NUM_ACTION == 1 it is recorded but unused. None keeps it random.
MANUAL_A1 = None

if NUM_RANDOM_TRIALS is None:
    NUM_RANDOM_TRIALS = len(MANUAL_A0) if USE_MANUAL_ACTIONS else NUM_RANDOM_TRIALS_DEFAULT

# Seed for the random action sampling (a0 / a1). Fixing this makes the whole
# sequence of trials in a session reproducible.
RANDOM_SEED = 42

# --- Geometry ---
# The object centre OBJ_POS is set in consts.py.


# --- Push & data collection ---
V_PUSH_SPEED = 0.08          # m/s
PUSH_AXIS_IDX = 2            # 0=X, 1=Y, 2=Z (we push along local Z)

SET_VELOCITY_DURATION = 1.5  # s
V_PUSHSET_SPEED = 0.1        # m/s
SETTLE_TIME = 3.0            # s, pause after the set phase

if START_MODE not in ("approach", "contact"):
    raise ValueError(f"consts.START_MODE must be 'approach' or 'contact', got {START_MODE!r}")
PUSH_VELOCITY_DURATION = 3.0 if START_MODE == "approach" else CONTACT_PUSH_DURATION  # s
DT = 0.01
SMOOTHING_WINDOW = 1

# =============================================================================
# OPERATIONAL-SPACE INERTIA CHANNELS  (vel_osim_seq / vel_eff_seq)
#
# Recorded per control step, mirroring task_space_all_continuous_actions_phypush.py:
#     Lambda   = (J M^-1 J^T)^-1                     6x6, J in [linear, angular] rows
#     eff_mass = 1 / (u^T Lambda^-1 u)               u = push direction, angular half 0
#     osim_lam = mean(diag(Lambda[0:3, 0:3]))        direction-free translational level
#
# REFERENCE FRAME MATTERS HERE, unlike for w and w_dir. det(J J^T) and w_dir are
# unchanged when the Jacobian's reference point moves, but J M^-1 J^T is not:
# moving the point by r changes the linear rows by -[r] times the angular rows.
#
# Simulation takes the Jacobian at the panda_hand BODY ORIGIN, which in the Franka
# URDF sits at the flange. libfranka's kEndEffector is the flange plus the
# Desk-configured F_T_EE (about 10 cm further out for the Franka Hand); kFlange is
# the matching point. The first push prints both so the difference is visible.
#
# M(q) comes from libfranka's dynamic model and includes the end-effector load
# configured in Desk; simulation's includes the URDF hand and finger links.
# =============================================================================
KIN_FRAME = libfranka.Frame.kEndEffector   # control, velocity, w, w_dir
INERTIA_FRAME = libfranka.Frame.kFlange    # m_eff, Lambda

# Joint configuration q (7 arm joints, rad), from the SAME state snapshot as the
# Jacobian and mass matrix. Matches simulation's arm_q{j}.
NUM_ARM_JOINTS = 7
JOINT_COLS = [f"q{j}" for j in range(NUM_ARM_JOINTS)]

# Impact / window layout (unchanged from the original collector).
T_BEFORE, T_AFTER = -3, 57
WINDOW_LEN = T_AFTER - T_BEFORE             # 60
CTX_LEN = 100
PAD_BEFORE_INF = 20
IMPACT_SKIP = 100                           # steps ignored at each end of the push
ACC_SEARCH_RADIUS = 20


# A lost robot connection: reconnect and repeat the trial this many times before
# giving up, after waiting CONNECTION_WAIT s.
CONNECTION_RETRIES = 2
CONNECTION_WAIT = 2.0


def _is_connection_error(exc):
    t = str(exc).lower()
    return "libfranka" in t and any(k in t for k in ("udp", "timeout", "network",
                                                      "connection", "tcp", "communication_constraints_violation"))


def _validate_config():
    if START_MODE == "contact" and NUM_ACTION == 2:
        raise ValueError("START_MODE='contact' pushes from where the set phase left the "
                         "hand; the Phase-2 yaw offset (NUM_ACTION == 2) is not supported.")
    if not USE_MANUAL_ACTIONS:
        return
    if NUM_RANDOM_TRIALS > len(MANUAL_A0):
        raise ValueError(
            f"NUM_RANDOM_TRIALS={NUM_RANDOM_TRIALS} exceeds len(MANUAL_A0)="
            f"{len(MANUAL_A0)}. Add entries, lower the trial count, or set "
            f"NUM_RANDOM_TRIALS = None to run one trial per MANUAL_A0 entry.")
    if MANUAL_A1 is not None and len(MANUAL_A1) != len(MANUAL_A0):
        raise ValueError("MANUAL_A1 must be the same length as MANUAL_A0.")
    bad = [a for a in MANUAL_A0 if not (0.25 <= abs(a) <= 0.75)]
    if bad:
        # Outside this band the push-set pose tends to be unreachable, which shows
        # up as skipped trials rather than an error.
        print(f"[WARNING] MANUAL_A0 entries outside +/-[0.25, 0.75]: {bad}")


def _print_action_plan():
    print(f"Start mode: {START_MODE}"
          + (f"  (object placed against the gripper by hand after the set phase, "
             f"push {PUSH_VELOCITY_DURATION:g} s, window from step {CONTACT_WINDOW_OFFSET}, "
             f"then back off {CONTACT_RETREAT * 1e3:.0f} mm)"
             if START_MODE == "contact" else ""))
    print(f"Push command: {PUSH_TARGET_PATH} ("
          + ("joint path planned on the straight line" if PUSH_TARGET_PATH == "line"
             else "pinv(J) v every tick") + "), IntegratedVelocity stiffness "
          + " ".join(f"{v:g}" for v in CTRL_STIFFNESS) + ", damping "
          + " ".join(f"{v:g}" for v in CTRL_DAMPING) + " (lag D/K "
          + " ".join(f"{v:.3f}" for v in CTRL_LAG_T) + " s)")
    print(f"Push height FIXED_Z {FIXED_Z:.4f} m (the sim pushes at the cube's centre-of-mass "
          f"height: make FIXED_Z the cube centre in the base frame)")
    print(f"Gripper state(s) per angle: {GRIPPER_MODE} "
          f"({', '.join('closed' if g else 'opened' for g in GRIPPER_STATES)})")
    if USE_MANUAL_ACTIONS:
        print(f"Manual action set: {NUM_RANDOM_TRIALS} of {len(MANUAL_A0)} entries")
        for i in range(NUM_RANDOM_TRIALS):
            a = MANUAL_A0[i]
            print(f"   trial {i+1:2d}  a0={a:+.4f}  ->  {np.degrees(a * np.pi):+7.2f} deg")
    else:
        print(f"Random action sampling, seeded with RANDOM_SEED={RANDOM_SEED}")


_validate_config()
_print_action_plan()


# =============================================================================
# 2. KINEMATICS / DYNAMICS HELPERS
# =============================================================================
def jacobian(model, state, frame=KIN_FRAME):
    """6x7 zero Jacobian, [linear; angular] rows. libfranka is column-major."""
    return np.array(model.zero_jacobian(frame, state)).reshape((6, 7), order='F')


def mass_matrix(model, state):
    """Joint-space inertia M(q), 7x7 (column-major from libfranka)."""
    return np.array(model.mass(state)).reshape((7, 7), order='F')


def manipulability(J, eps=1e-6):
    """Yoshikawa w = sqrt(det(J J^T)), regularized."""
    return float(np.sqrt(max(0.0, np.linalg.det(J @ J.T + eps * np.eye(6)))))


def directional_manipulability(J, u_spatial, eps=1e-6):
    """w_dir(u) = 1 / sqrt(u^T (J J^T)^-1 u), for unit u.

    Radius of the velocity manipulability ellipsoid along u. u is [linear; angular]
    with a zero angular half, which makes w_dir invariant to the Jacobian's
    reference point -- kEndEffector here and panda_hand in simulation agree.
    """
    JJt = J @ J.T + eps * np.eye(6)
    u = u_spatial / (np.linalg.norm(u_spatial) + 1e-12)
    try:
        y = np.linalg.solve(JJt, u)
    except np.linalg.LinAlgError:
        y = np.linalg.pinv(JJt) @ u
    return float(1.0 / np.sqrt(max(float(u @ y), eps)))


def operational_space_inertia(J, M, u_spatial=None, eps=1e-6):
    """Lambda^-1 = J M^-1 J^T (+eps I), and m_eff(u) = 1 / (u^T Lambda^-1 u).

    Mirrors _operational_space_inertia in the simulation task, including eps and
    the 0.0 sentinel for a failed m_eff.
    """
    lam_inv = J @ np.linalg.solve(M, J.T) + eps * np.eye(6)
    m_eff = None
    if u_spatial is not None:
        u = u_spatial / (np.linalg.norm(u_spatial) + 1e-12)
        m_eff = 1.0 / max(float(u @ lam_inv @ u), eps)
        if not np.isfinite(m_eff):
            m_eff = 0.0
    return lam_inv, m_eff


def inertia_channels(model, state, u_spatial, frame=INERTIA_FRAME):
    """(eff_mass, osim_lam) for one control step."""
    J = jacobian(model, state, frame)
    lam_inv, m_eff = operational_space_inertia(J, mass_matrix(model, state), u_spatial)
    try:
        lam_mean = float(np.mean(np.diag(np.linalg.inv(lam_inv))[0:3]))
    except np.linalg.LinAlgError:
        lam_mean = 0.0
    return m_eff, (lam_mean if np.isfinite(lam_mean) else 0.0)


def push_direction(R_pushset):
    """Push direction as a spatial [linear; angular] unit vector, angular half zero.

    The controller commands zero angular velocity, so a configuration that can
    only translate along the push axis by also rotating is genuinely bad for it,
    and w_dir / m_eff should report that.
    """
    u = np.zeros(6)
    u[0:3] = R_pushset @ np.array([0.0, 0.0, 1.0])
    u[0:3] /= np.linalg.norm(u[0:3]) + 1e-12
    return u


def local_twist_command(R, speed):
    """World-frame 6D twist for a pure translation along the local Z axis."""
    return np.concatenate([R @ np.array([0.0, 0.0, speed]), np.zeros(3)])


# =============================================================================
# 3. POSE GENERATION & IK
# =============================================================================
def get_pose_from_actions(action_0, action_1, x_dir):
    push_angle = action_0 * np.pi
    yaw_offset = action_1 * 0.5

    if OBJ == "cube":
        r = (OBJ_SIZE / 2.0) * 1.414 + 0.12
    else:
        r = (OBJ_SIZE / 2.0) + 0.14
    push_start = OBJ_POS + np.array([r * np.cos(push_angle), r * np.sin(push_angle), 0.0])
    push_start[2] = FIXED_Z

    approach = OBJ_POS - push_start
    yaw = np.arctan2(approach[1], approach[0]) + yaw_offset

    x_ee = np.array([0.0, 0.0, x_dir])
    z_ee = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y_ee = np.cross(z_ee, x_ee)

    pose = np.eye(4)
    pose[0:3, 0] = x_ee
    pose[0:3, 1] = y_ee
    pose[0:3, 2] = z_ee
    pose[0:3, 3] = push_start
    return pose


def solve_ik_robust(target_pose, curr_q, ref=None):
    """IK solution for target_pose (O_T_EE), as (7, 1), or None.

    ref "ready" (consts.IK_REF default since 2026-12-16): franka_ik.solve, the valid
        analytic solution closest to the FIXED ready pose, the same rule as the
        simulation (phypush_warp --ik_solver=panda); the posture no longer depends
        on where the arm was before.
    ref "current": the earlier rule, closest to curr_q (kept for the lift over the
        object, which must stay on the arm's current branch).
    """
    ref = IK_REF if ref is None else ref
    if ref == "ready":
        q = franka_ik.solve(target_pose, franka_ik.REF_Q)
        return None if q is None else q.reshape((7, 1))
    if ref != "current":
        raise ValueError(f"IK ref must be 'ready' or 'current', not {ref!r}")
    q0 = np.asarray(curr_q, dtype=np.float64)
    candidates = []

    q = panda_py.ik(target_pose, q_init=q0, q_7=float(q0[6]))
    if q is not None and not np.isnan(q).any():
        candidates.append(np.asarray(q).reshape(7))

    for q7 in np.linspace(-2.8, 2.8, num=20):
        for sol in panda_py.ik_full(target_pose, q_init=q0, q_7=q7):
            if not np.isnan(sol).any():
                candidates.append(np.asarray(sol).reshape(7))

    if not candidates:
        return None
    best = min(candidates, key=lambda s: np.linalg.norm(s - q0))
    return best.reshape((7, 1))


# =============================================================================
# 4. ROBOT MOTION PRIMITIVES
# =============================================================================
def move_to_ik(panda, pose, speed_factor, label, ref=None):
    """IK + joint move. Returns False (and does not move) if unreachable.
    ref: see solve_ik_robust (None = consts.IK_REF)."""
    q = solve_ik_robust(pose, panda.get_state().q, ref)
    if q is None:
        print(f"{label}: pose unreachable.")
        return False
    print(f"{label}: moving...")
    panda.move_to_joint_position(q, speed_factor=speed_factor)
    time.sleep(0.5)
    return True


def move_to_pushset(panda, a0, a1, x_dir):
    """Phase 1 (base pose) and, if NUM_ACTION == 2, Phase 2 (yaw offset)."""
    if not move_to_ik(panda, get_pose_from_actions(a0, 0.0, x_dir), 0.2,
                      "Phase 1 (base pushset)"):
        return False
    if NUM_ACTION == 2:
        print(f"Phase 2: yaw offset {a1 * 0.5:+.3f} rad")
        if not move_to_ik(panda, get_pose_from_actions(a0, a1, x_dir), 0.1,
                          "Phase 2 (yaw offset)"):
            return False
    return True


def gripper_open_width(gripper):
    """Target width for the opened state: GRIPPER_OPEN_WIDTH, or fully open."""
    if GRIPPER_OPEN_WIDTH is not None:
        return float(GRIPPER_OPEN_WIDTH)
    width = float(gripper.read_once().max_width)
    print(f"Gripper max width: {width:.4f} m (used for the opened state)")
    return width


def set_gripper(gripper, closed, open_width):
    """Close fully, or open to open_width.

    Closing with nothing between the fingers makes grasp() report a failed grasp,
    which is expected and ignored. Opening uses move(), which just goes to a width.
    """
    try:
        if closed:
            gripper.grasp(width=0.0, speed=0.1, force=20.0,
                          epsilon_inner=0.1, epsilon_outer=0.1)
        else:
            gripper.move(open_width, 0.1)
    except Exception as e:  # libfranka raises on "no object grasped"
        if _is_connection_error(e):
            raise           # a lost connection, not a failed grasp: reconnect and repeat
        print(f"Gripper {'close' if closed else 'open'}: ignoring libfranka warning: {e}")
    if not closed:
        width = float(gripper.read_once().width)
        if width < open_width - 0.005:
            print(f"  [WARNING] gripper only opened to {width:.4f} m "
                  f"(target {open_width:.4f} m)")


def make_controller():
    """controllers.IntegratedVelocity with consts.CTRL_STIFFNESS / CTRL_DAMPING
    (tau = K (q_d - q) - D dq; panda-py src/controllers/integrated_velocity.cpp)."""
    return controllers.IntegratedVelocity(stiffness=CTRL_STIFFNESS, damping=CTRL_DAMPING)


def run_plan_phase(panda, model, plan, duration, on_step=None):
    """The push along a planned joint path (PUSH_TARGET_PATH = "line"). Every tick k sends
    dq = (plan.q[k] - q_d) / DT, q_d = the controller's integrated target (get_qd), so q_d
    reaches plan.q[k] by the next tick and a late tick does not add up. The measured state
    is not used for the command (only logged). Returns the worst per-tick compute time."""
    ctrl = make_controller()
    panda.start_controller(ctrl)
    if on_step is not None and hasattr(on_step, "ctrl"):
        on_step.ctrl = ctrl
    worst = 0.0
    k = 0
    try:
        with panda.create_context(frequency=1 / DT) as ctx:
            t_start = time.monotonic()
            while ctx.ok() and time.monotonic() - t_start <= duration:
                t_tick = time.monotonic()
                state = panda.get_state()
                J = jacobian(model, state)
                qd = np.asarray(ctrl.get_qd(), dtype=float).ravel()
                ctrl.set_control((plan.q_at(k) - qd) / DT)
                if on_step is not None:
                    on_step(state, J)
                worst = max(worst, time.monotonic() - t_tick)
                k += 1
    finally:
        panda.stop_controller()
    return worst


def run_velocity_phase(panda, model, twist_world, duration, on_step=None, twist_fn=None):
    """Cartesian velocity control along a fixed world twist for `duration` s, or along
    twist_fn(state) (a 6-vector, recomputed every tick) when given.

    The command is sent FIRST each tick, then on_step(state, J) does any logging,
    so heavier per-step computation does not delay the command. The controller is
    always stopped, even if on_step raises.

    Returns the worst per-tick compute time in seconds.
    """
    ctrl = make_controller()
    panda.start_controller(ctrl)
    if on_step is not None and hasattr(on_step, "ctrl"):
        on_step.ctrl = ctrl                  # the logger reads the joint target q_d
    worst = 0.0
    try:
        with panda.create_context(frequency=1 / DT) as ctx:
            t_start = time.monotonic()
            while ctx.ok() and time.monotonic() - t_start <= duration:
                t_tick = time.monotonic()
                state = panda.get_state()
                J = jacobian(model, state)
                tw = twist_world if twist_fn is None else twist_fn(state)
                ctrl.set_control(np.linalg.pinv(J) @ tw)
                if on_step is not None:
                    on_step(state, J)
                worst = max(worst, time.monotonic() - t_tick)
    finally:
        panda.stop_controller()
    return worst


# =============================================================================
# 4b. CONTACT START: the object is placed against the gripper by hand
# =============================================================================
def wait_for_contact(trial, gripper_closed):
    """After the set phase the hand stays where it is. Wait while the object is set
    against the gripper by hand, then CONTACT_SETTLE s more. Returns the metadata."""
    tag = "closed" if gripper_closed else "opened"
    if str(CONTACT_WAIT).strip().lower() == "enter":
        input(f"\n>>> Trial {trial} ({tag}): place the object against the gripper, "
              f"take your hand away, then press Enter to push ...")
        waited = "enter"
    else:
        sec = float(CONTACT_WAIT)
        print(f"\n>>> Trial {trial} ({tag}): place the object against the gripper; "
              f"pushing in {sec:g} s ...")
        time.sleep(sec)
        waited = f"{sec:g}s"
    time.sleep(CONTACT_SETTLE)
    return {"CONTACT_SETUP": "manual", "CONTACT_WAIT": waited,
            "CONTACT_SETTLE_S": CONTACT_SETTLE, "CONTACT_RETREAT_M": CONTACT_RETREAT}


# =============================================================================
# 5. PUSH RECORDING
# =============================================================================
@dataclass
class PushRecord:
    """Per-step histories of one push. All lists are appended in the same tick."""
    vel: list = field(default_factory=list)      # (6,) local twist, smoothed
    acc: list = field(default_factory=list)      # (6,)
    w: list = field(default_factory=list)
    w_dir: list = field(default_factory=list)
    meff: list = field(default_factory=list)
    lam: list = field(default_factory=list)
    q: list = field(default_factory=list)        # (7,)
    T: list = field(default_factory=list)        # (4, 4) EE pose O_T_EE, base frame
    qd: list = field(default_factory=list)       # (7,) controller joint target q_d (get_qd)
    dq: list = field(default_factory=list)       # (7,) measured joint speed

    def __len__(self):
        return len(self.vel)

    def validate(self):
        lengths = {k: len(v) for k, v in vars(self).items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"PushRecord channels are not step-aligned: {lengths}")


def ee_pose(model, state):
    """Measured EE pose (4x4, base frame): libfranka's O_T_EE (column-major), or the
    model's forward kinematics at kEndEffector if the state has no O_T_EE."""
    T = getattr(state, "O_T_EE", None)
    if T is None:
        T = model.pose(KIN_FRAME, state)
    return np.array(T, dtype=float).reshape(4, 4, order='F')


class PushLogger:
    """on_step callback for run_velocity_phase that fills a PushRecord."""

    def __init__(self, model, R_pushset, u_push):
        self.model = model
        self.R = R_pushset
        self.u = u_push
        self.rec = PushRecord()
        self._buf = deque(maxlen=SMOOTHING_WINDOW)
        self._prev = None
        self.ctrl = None            # set by run_*_phase: the controller, for get_qd()

    def __call__(self, state, J):
        rec = self.rec
        rec.w.append(manipulability(J))
        rec.w_dir.append(directional_manipulability(J, self.u))
        m_eff, lam = inertia_channels(self.model, state, self.u)
        rec.meff.append(m_eff)
        rec.lam.append(lam)
        rec.q.append(np.array(state.q, dtype=float)[:NUM_ARM_JOINTS])
        rec.T.append(ee_pose(self.model, state))
        rec.qd.append(np.asarray(self.ctrl.get_qd(), dtype=float).ravel()[:NUM_ARM_JOINTS]
                      if self.ctrl is not None else np.full(NUM_ARM_JOINTS, np.nan))
        rec.dq.append(np.array(state.dq, dtype=float)[:NUM_ARM_JOINTS])

        twist = J @ np.asarray(state.dq)
        local = np.concatenate([self.R.T @ twist[0:3], self.R.T @ twist[3:6]])
        self._buf.append(local)
        vel = np.mean(self._buf, axis=0)
        # First sample has no predecessor: report zero rather than v/DT. The impact
        # search skips the first IMPACT_SKIP steps either way.
        acc = np.zeros(6) if self._prev is None else (vel - self._prev) / DT
        self._prev = vel.copy()
        rec.vel.append(vel)
        rec.acc.append(acc)


def level_frame(R):
    """R with its z axis (the push axis) made horizontal: z = horizontal part of R's z,
    x = R's x with its z-component removed, y = z cross x. Also returns the pitch of R's
    z axis in degrees (+ = pointing up)."""
    z = R[:, 2].copy()
    pitch = float(np.degrees(np.arcsin(np.clip(z[2], -1.0, 1.0))))
    z[2] = 0.0
    z /= np.linalg.norm(z) + 1e-12
    x = R[:, 0] - (R[:, 0] @ z) * z
    x /= np.linalg.norm(x) + 1e-12
    return np.column_stack([x, np.cross(z, x), z]), pitch


def rotvec(R):
    """Rotation vector (axis * angle, rad) of a rotation matrix."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return np.zeros(3)
    if ang > np.pi - 1e-6:
        return np.zeros(3)               # 180 deg: never reached here
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2.0 * np.sin(ang)) * ang


def _clip_norm(v, vmax):
    n = float(np.linalg.norm(v))
    return v if n <= vmax else v * (vmax / n)


class PushTwist:
    """The push command, recomputed every tick:
        linear  = speed * u                      (u: the push direction, fixed)
                  - K_LINE * (offset from the straight line through p0 along u,
                              sideways and vertical only)        if hold_line
        angular = K_ROT * rotation from the current to the start orientation
                                                                  if hold_rot
    Each correction is limited (V_CORR_MAX, W_MAX). The along-push speed is never
    corrected. Records the corrections it applied (for the log)."""

    def __init__(self, model, u, speed, p0, R0, hold_rot, hold_line):
        self.model, self.u, self.speed = model, np.asarray(u, float), float(speed)
        self.p0, self.R0 = np.asarray(p0, float), np.asarray(R0, float)
        self.hold_rot, self.hold_line = bool(hold_rot), bool(hold_line)
        self.max_v_corr = 0.0
        self.max_w = 0.0

    def __call__(self, state):
        lin = self.speed * self.u
        ang = np.zeros(3)
        if self.hold_rot or self.hold_line:
            T = ee_pose(self.model, state)
            if self.hold_line:
                d = T[0:3, 3] - self.p0
                perp = d - (d @ self.u) * self.u
                corr = _clip_norm(-PUSH_K_LINE * perp, PUSH_V_CORR_MAX)
                lin = lin + corr
                self.max_v_corr = max(self.max_v_corr, float(np.linalg.norm(corr)))
            if self.hold_rot:
                ang = _clip_norm(PUSH_K_ROT * rotvec(self.R0 @ T[0:3, 0:3].T), PUSH_W_MAX)
                self.max_w = max(self.max_w, float(np.linalg.norm(ang)))
        return np.concatenate([lin, ang])


class LinePlan:
    """Joint path for PUSH_TARGET_PATH = "line" (the sim's --target-path line,
    phypush_mujoco.PushSim.plan_line). Step k puts the EE point at
    p0 + along * speed * (k + 1) * DT with the start orientation R0, along = the levelled push
    direction; Newton steps q += pinv(J(q)) [position error; rotation error] from the previous
    solution, so the redundant joint moves as little as pinv allows.

    Kinematics: panda_py.fk(q) (pose in the base frame) times a constant tool transform C,
    C = fk(q0)^-1 O_T_EE(q0), so the planned point is libfranka's kEndEffector at q0 exactly.
    Safety check before any motion: the Jacobian of fk(q) C at q0 must match libfranka's
    zero_jacobian(kEndEffector) (it would not if fk's kinematic model differs from the robot).
    """

    JAC_TOL = 2e-3          # max |difference| allowed between the two Jacobians at q0
    H = 1e-6                # rad, finite-difference step

    def __init__(self, model, state, along, speed, n_steps, tol=1e-9, iters=30):
        if not hasattr(panda_py, "fk"):
            raise RuntimeError("panda_py.fk not available: set consts.PUSH_TARGET_PATH = 'twist'")
        q0 = np.array(state.q, dtype=float)[:NUM_ARM_JOINTS]
        T0 = ee_pose(model, state)
        self.C = np.linalg.inv(self._fk(q0)) @ T0
        self.p0, self.R0 = T0[0:3, 3].copy(), T0[0:3, 0:3].copy()
        al = np.array([along[0], along[1], 0.0])
        self.along = al / (np.linalg.norm(al) + 1e-12)
        J_fk = self.jac(q0)
        J_lf = jacobian(model, state)
        self.jac_err = float(np.abs(J_fk - J_lf).max())
        if self.jac_err > self.JAC_TOL:
            raise RuntimeError(
                f"line plan: panda_py.fk Jacobian differs from libfranka's by {self.jac_err:.2e} "
                f"(> {self.JAC_TOL:g}); fk's kinematics do not match this robot. "
                "Set consts.PUSH_TARGET_PATH = 'twist'.")
        q = q0.copy()
        self.q = np.zeros((n_steps, NUM_ARM_JOINTS))
        self.err = 0.0
        for k in range(n_steps):
            x_des = self.p0 + self.along * speed * (k + 1) * DT
            e_max = np.inf
            for _ in range(iters):
                T = self.pose(q)
                e = np.concatenate([x_des - T[0:3, 3], self._rv(self.R0 @ T[0:3, 0:3].T)])
                e_max = float(np.abs(e).max())
                if e_max < tol:
                    break
                q = q + np.linalg.pinv(self.jac(q)) @ e
            self.err = max(self.err, e_max)
            self.q[k] = q
        self.q0 = q0

    @staticmethod
    def _rv(R):
        """Rotation vector of R; atan2 form, accurate for tiny angles (arccos is not)."""
        w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        s_ = float(np.linalg.norm(w))
        if s_ < 1e-15:
            return np.zeros(3)
        ang = np.arctan2(s_, 0.5 * (np.trace(R) - 1.0))
        return w * (ang / s_)

    @staticmethod
    def _fk(q):
        return np.asarray(panda_py.fk(np.asarray(q, dtype=float)), dtype=float).reshape(4, 4)

    def pose(self, q):
        """EE pose (4x4, base frame) at joint angles q, the kEndEffector point."""
        return self._fk(q) @ self.C

    def jac(self, q):
        """6x7 [linear; angular] Jacobian of pose(q), base frame, by central differences."""
        J = np.zeros((6, NUM_ARM_JOINTS))
        for i in range(NUM_ARM_JOINTS):
            dq = np.zeros(NUM_ARM_JOINTS)
            dq[i] = self.H
            Tp, Tm = self.pose(q + dq), self.pose(q - dq)
            J[0:3, i] = (Tp[0:3, 3] - Tm[0:3, 3]) / (2 * self.H)
            J[3:6, i] = self._rv(Tp[0:3, 0:3] @ Tm[0:3, 0:3].T) / (2 * self.H)
        return J

    def q_at(self, k):
        return self.q[min(k, len(self.q) - 1)]


def print_initial_state(model, state, u_push, run_checks):
    J = jacobian(model, state)
    w, w_dir = manipulability(J), directional_manipulability(J, u_push)
    m_eff, lam = inertia_channels(model, state, u_push)
    print(f"Initial Manipulability      (w):     {w:.5f}")
    print(f"Initial Directional Manip   (w_dir): {w_dir:.5f}")
    print(f"Initial Effective Mass      (m_eff): {m_eff:.4f} kg")
    print(f"Initial Mean Lambda_ii      (lam):   {lam:.4f} kg")
    if not run_checks:
        return

    # M must be symmetric positive definite, as simulation asserts.
    M = mass_matrix(model, state)
    eig = np.linalg.eigvalsh(M)
    asym = float(np.max(np.abs(M - M.T)))
    print(f"  [check] M(q) asymmetry {asym:.2e}, eigenvalues "
          f"[{eig.min():.4f}, {eig.max():.4f}]")
    if asym > 1e-4 or eig.min() <= 0:
        raise RuntimeError("libfranka mass matrix is not symmetric positive definite; "
                           "the inertia channels would be garbage.")
    # How much the reference point matters, on this configuration.
    me_ee, lam_ee = inertia_channels(model, state, u_push, frame=KIN_FRAME)
    print(f"  [check] m_eff  {INERTIA_FRAME}: {m_eff:.4f}  {KIN_FRAME}: {me_ee:.4f} kg")
    print(f"  [check] Lambda {INERTIA_FRAME}: {lam:.4f}  {KIN_FRAME}: {lam_ee:.4f} kg")
    # sqrt(lam_min) <= w_dir <= sqrt(lam_max); outside means u's row order is wrong.
    ev = np.linalg.eigvalsh(J @ J.T)
    print(f"  [check] sqrt(lam_min)={np.sqrt(max(ev[0], 0)):.5f} <= "
          f"w_dir={w_dir:.5f} <= sqrt(lam_max)={np.sqrt(ev[-1]):.5f}")


UNREACHABLE, SAVED, NOT_SAVED = "unreachable", "saved", "not_saved"


def run_push_trial(panda, gripper, model, trial, a0, a1, x_dir, action_source,
                   gripper_closed, run_checks, open_width,
                   save_dir=DATA_DIR, on_saved=None):
    """One full push for one gripper state.

    Returns UNREACHABLE if a pose could not be reached (the robot did not push),
    otherwise SAVED or NOT_SAVED depending on whether the push produced data.

    save_dir  root the data folders are created under (default DATA_DIR).
    on_saved  optional callback(result) run after a push is saved, with the dict
              process_and_save_data returns (collect_estimate.py uses it to run
              the estimators). It runs while the robot is stationary, and an
              exception in it is reported but never stops data collection.
    """
    tag = "GRIPPER CLOSED" if gripper_closed else "GRIPPER OPENED"
    print(f"\n----- {tag} -----")

    # Where the hand is at each stage: pitch of its pointing axis (+ = up; the IK
    # target is level, 0) and height (target FIXED_Z). Printed and saved in the metadata.
    stages = {}

    def stage(name):
        T = panda.get_pose()
        pitch = level_frame(T[0:3, 0:3])[1]
        stages[name] = (pitch, float(T[2, 3]))
        print(f"  [pose] {name:<16} pitch {pitch:+.2f} deg, z {T[2, 3]:.4f} m "
              f"({1e3 * (T[2, 3] - FIXED_Z):+.1f} mm from FIXED_Z)")

    # Phase 1, gripper, then the set phase that nudges into the pushset.
    if not move_to_ik(panda, get_pose_from_actions(a0, 0.0, x_dir), 0.2,
                      "Phase 1 (base pushset)"):
        return UNREACHABLE
    stage("after Phase 1")
    set_gripper(gripper, gripper_closed, open_width)
    T_set = panda.get_pose()
    R_set = T_set[0:3, 0:3]
    if PUSH_LEVEL or PUSH_HOLD_ORIENTATION or PUSH_HOLD_LINE:
        # the set phase with the same corrections as the push: level, held, on its line
        R_setl = level_frame(R_set)[0] if PUSH_LEVEL else R_set
        run_velocity_phase(panda, model, local_twist_command(R_setl, V_PUSHSET_SPEED),
                           SET_VELOCITY_DURATION,
                           twist_fn=PushTwist(model, R_setl[:, 2], V_PUSHSET_SPEED,
                                              T_set[0:3, 3], R_set,
                                              PUSH_HOLD_ORIENTATION, PUSH_HOLD_LINE))
    else:
        run_velocity_phase(panda, model, local_twist_command(R_set, V_PUSHSET_SPEED),
                           SET_VELOCITY_DURATION)
    stage("after set phase")
    time.sleep(SETTLE_TIME)
    stage("after settling")

    touch = None
    if START_MODE == "contact":
        # Push from rest from where the set phase left the hand (no move back);
        # the object is placed against the gripper by hand meanwhile.
        touch = wait_for_contact(trial, gripper_closed)
        stage("object placed")
    # Back to the pushset (and the yaw offset, if used).
    elif not move_to_pushset(panda, a0, a1, x_dir):
        return UNREACHABLE

    # Phase 3: the recorded push, along the pushset frame captured once here.
    print("Phase 3: executing push...")
    T_start = panda.get_pose()
    R_hand = T_start[0:3, 0:3]
    R_level, pitch0 = level_frame(R_hand)
    # The push frame: levelled (PUSH_LEVEL) or the hand's own, as before. Its z axis is
    # the push direction, used for the command, v_local_z and the arm channels alike.
    R_pushset = R_level if PUSH_LEVEL else R_hand
    u_push = push_direction(R_pushset)
    print(f"  hand pitch at the push start {pitch0:+.2f} deg; push "
          + ("levelled" if PUSH_LEVEL else "along the hand's axis")
          + (", orientation held" if PUSH_HOLD_ORIENTATION else "")
          + (", line held" if PUSH_HOLD_LINE else ""))
    print_initial_state(model, panda.get_state(), u_push, run_checks)

    logger = PushLogger(model, R_pushset, u_push)
    twist = PushTwist(model, R_pushset[:, 2], V_PUSH_SPEED, T_start[0:3, 3], R_hand,
                      PUSH_HOLD_ORIENTATION, PUSH_HOLD_LINE)
    plan = None
    if PUSH_TARGET_PATH == "line":
        # planned before the controller starts; raises (no motion) if fk does not match
        n_plan = int(round(PUSH_VELOCITY_DURATION / DT)) + 10
        plan = LinePlan(model, panda.get_state(), u_push, V_PUSH_SPEED, n_plan)
        print(f"  line plan: {n_plan} steps, fk/libfranka Jacobian difference "
              f"{plan.jac_err:.1e}, plan error {plan.err:.1e}")
        worst_tick = run_plan_phase(panda, model, plan, PUSH_VELOCITY_DURATION, on_step=logger)
    else:
        worst_tick = run_velocity_phase(
            panda, model, local_twist_command(R_pushset, V_PUSH_SPEED),
            PUSH_VELOCITY_DURATION, on_step=logger,
            twist_fn=twist if (PUSH_HOLD_ORIENTATION or PUSH_HOLD_LINE) else None)
    if PUSH_HOLD_ORIENTATION or PUSH_HOLD_LINE:
        print(f"  corrections used: max sideways/vertical {1e3 * twist.max_v_corr:.1f} mm/s, "
              f"max angular {np.degrees(twist.max_w):.2f} deg/s")
    push_meta = {"PUSH_TARGET_PATH": PUSH_TARGET_PATH,
                 "CTRL_STIFFNESS": " ".join(f"{v:g}" for v in CTRL_STIFFNESS),
                 "CTRL_DAMPING": " ".join(f"{v:g}" for v in CTRL_DAMPING),
                 "PLAN_JAC_ERR": "" if plan is None else f"{plan.jac_err:.3e}",
                 "PLAN_ERR": "" if plan is None else f"{plan.err:.3e}",
                 "PUSH_LEVEL": int(PUSH_LEVEL),
                 "PUSH_HOLD_ORIENTATION": int(PUSH_HOLD_ORIENTATION),
                 "PUSH_HOLD_LINE": int(PUSH_HOLD_LINE),
                 "PUSH_K_ROT": PUSH_K_ROT, "PUSH_W_MAX": PUSH_W_MAX,
                 "PUSH_K_LINE": PUSH_K_LINE, "PUSH_V_CORR_MAX": PUSH_V_CORR_MAX,
                 "HAND_PITCH_AT_START_DEG": f"{pitch0:.4f}",
                 "MAX_LINE_CORRECTION_MM_S": f"{1e3 * twist.max_v_corr:.3f}",
                 "MAX_ANGULAR_CORRECTION_DEG_S": f"{np.degrees(twist.max_w):.4f}",
                 **{f"PITCH_DEG_{k.upper().replace(' ', '_')}": f"{v[0]:.4f}"
                    for k, v in stages.items()},
                 **{f"Z_M_{k.upper().replace(' ', '_')}": f"{v[1]:.5f}"
                    for k, v in stages.items()}}
    if worst_tick > DT:
        print(f"  [WARNING] slowest control tick took {1e3 * worst_tick:.1f} ms "
              f"(> {1e3 * DT:.0f} ms period)")
    if START_MODE == "contact" and CONTACT_RETREAT > 0:
        # Off the object right away, so the hand does not stay pressed on it.
        if CONTACT_RETREAT_DELAY > 0:
            time.sleep(CONTACT_RETREAT_DELAY)
        print(f"Backing off {CONTACT_RETREAT * 1e3:.0f} mm at "
              f"{CONTACT_RETREAT_SPEED * 1e3:.0f} mm/s ...")
        run_velocity_phase(panda, model, local_twist_command(R_pushset, -CONTACT_RETREAT_SPEED),
                           CONTACT_RETREAT / CONTACT_RETREAT_SPEED)

    result = process_and_save_data(logger.rec, run_id=trial, action_0=a0, action_1=a1,
                                   x_dir=x_dir, action_source=action_source,
                                   save_dir=save_dir, gripper_closed=gripper_closed,
                                   touch={**(touch or {}), **push_meta}, R_push=R_pushset,
                                   pose_fn=None if plan is None else plan.pose)
    if result and on_saved is not None:
        try:
            on_saved(result)
        except Exception:                                   # noqa: BLE001
            log.exception("on_saved callback failed; the push data is saved, "
                          "collection continues")
    return SAVED if result else NOT_SAVED


# =============================================================================
# 6. DATA PROCESSING & SAVING
# =============================================================================
def find_impact_peak(vel_axis, acc_axis):
    """Two-stage: velocity minimum, then the acceleration spike near it."""
    n = len(vel_axis)
    if n <= 2 * IMPACT_SKIP:
        return int(np.argmin(acc_axis))
    t_vel = int(np.argmin(vel_axis[IMPACT_SKIP:-IMPACT_SKIP])) + IMPACT_SKIP
    lo = max(0, t_vel - ACC_SEARCH_RADIUS)
    hi = min(n, t_vel + ACC_SEARCH_RADIUS)
    t_acc = int(np.argmin(acc_axis[lo:hi])) + lo
    print(f"t_peak_vel (Velocity Drop): {t_vel}")
    print(f"t_peak_acc (Impact Spike):  {t_acc}")
    return t_acc


def window_bounds(t_peak, total_steps):
    """(inf_start, inf_end, ctx_start, ctx_end), absolute step indices."""
    inf_start = max(0, t_peak + T_BEFORE)
    inf_end = inf_start + WINDOW_LEN
    if inf_end > total_steps:
        shift = inf_end - total_steps
        inf_start, inf_end = inf_start - shift, inf_end - shift

    ctx_start = max(0, inf_start - PAD_BEFORE_INF)
    ctx_end = ctx_start + CTX_LEN
    if ctx_end > total_steps:
        ctx_end = total_steps
        ctx_start = max(0, ctx_end - CTX_LEN)
    return inf_start, inf_end, ctx_start, ctx_end


def extreme(x, lo=0, hi=None, mode="min"):
    """(value, absolute step) of the min or max of x[lo:hi]."""
    seg = x[lo:hi]
    i = int(np.argmin(seg) if mode == "min" else np.argmax(seg))
    return float(seg[i]), lo + i


def _write_csv(path, header, rows):
    with open(path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def process_and_save_data(rec, run_id, action_0, action_1, x_dir,
                          action_source="random", save_dir=DATA_DIR,
                          gripper_closed=True, touch=None, R_push=None, pose_fn=None):
    """Find the impact, cut the windows, and save CSVs, metadata and a plot.

    Worst manipulability is the MINIMUM over the 60-step inference window (what
    PhyPush's dataset.py uses); the whole-push minimum is kept for reference. For
    the inertial channels the adverse moment is the MAXIMUM.

    Returns True on success.
    """
    rec.validate()
    vel = np.asarray(rec.vel)
    acc = np.asarray(rec.acc)
    w = np.asarray(rec.w)
    w_dir = np.asarray(rec.w_dir)
    meff = np.asarray(rec.meff, dtype=float)
    lam = np.asarray(rec.lam, dtype=float)
    q = np.asarray(rec.q, dtype=float).reshape(-1, NUM_ARM_JOINTS)
    n = len(vel)

    if n < CTX_LEN:
        print(f"Not enough data (Total Steps: {n}). Need at least {CTX_LEN}.")
        return False

    if START_MODE == "contact":
        # No impact: the window starts CONTACT_WINDOW_OFFSET steps into the push.
        # window_bounds puts the window start at t_peak + T_BEFORE.
        t_peak = CONTACT_WINDOW_OFFSET - T_BEFORE
        print(f"--- Contact start: window from push step {CONTACT_WINDOW_OFFSET} ---")
    else:
        t_peak = find_impact_peak(vel[:, PUSH_AXIS_IDX], acc[:, PUSH_AXIS_IDX])
        print(f"--- Final Anchored Impact Peak at Step {t_peak} ---")
    inf_s, inf_e, ctx_s, ctx_e = window_bounds(t_peak, n)

    # --- worst values ---
    w_min, w_min_step = extreme(w, inf_s, inf_e, "min")
    wd_min, wd_min_step = extreme(w_dir, inf_s, inf_e, "min")
    w_min_full, w_min_full_step = extreme(w, mode="min")
    wd_min_full, wd_min_full_step = extreme(w_dir, mode="min")
    me_max, me_max_step = extreme(meff, inf_s, inf_e, "max")
    lam_max, lam_max_step = extreme(lam, inf_s, inf_e, "max")
    me_max_full, _ = extreme(meff, mode="max")
    lam_max_full, _ = extreme(lam, mode="max")

    print("--- Worst over the 60-step window ---")
    print(f"      w      {w_min:.5f} at step {w_min_step} (window-local {w_min_step - inf_s})")
    print(f"      w_dir  {wd_min:.5f} at step {wd_min_step} (window-local {wd_min_step - inf_s})")
    print(f"      m_eff  {me_max:.4f} kg (window max, step {me_max_step}), "
          f"whole push {me_max_full:.4f}")
    print(f"      Lambda {lam_max:.4f} kg (window max, step {lam_max_step}), "
          f"whole push {lam_max_full:.4f}")
    print("--- Whole push, for reference ---")
    print(f"      w      {w_min_full:.5f} at step {w_min_full_step}")
    print(f"      w_dir  {wd_min_full:.5f} at step {wd_min_full_step}")

    win = slice(inf_s, inf_e)
    n_bad = int(np.sum(~np.isfinite(meff[win]) | (meff[win] <= 0))
                + np.sum(~np.isfinite(lam[win]) | (lam[win] <= 0)))
    if n_bad:
        print(f"  [WARNING] {n_bad} zero / non-finite inertia samples inside the "
              f"window. The log-transformed variants cannot use this push cleanly.")

    # --- directories ---
    condition_folder = {"random": "rand_multi_angle",
                        "manual": "manual_multi_angle"}[action_source]
    if START_MODE == "contact":
        condition_folder += "_contact"
    gripper_folder = "gripper_closed" if gripper_closed else "gripper_opened"
    pair_dir = os.path.join(save_dir, condition_folder, gripper_folder, OBJ_SURFACE_PAIR)
    vis_dir = os.path.join(pair_dir, "vis")
    csv_dir = os.path.join(pair_dir, "csv")
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"trial{run_id}_{timestamp}"
    ax = PUSH_AXIS_IDX

    # --- CSV 1: full sequence ---
    _write_csv(
        os.path.join(csv_dir, f"{base}_full.csv"),
        ['step', 'v_local_z', 'a_local_z', 'manipulability', 'dir_manipulability',
         'eff_mass', 'osim_lam', *JOINT_COLS, 'is_context_region', 'is_inference_region'],
        ([i, vel[i, ax], acc[i, ax], w[i], w_dir[i], meff[i], lam[i], *q[i],
          int(ctx_s <= i < ctx_e), int(inf_s <= i < inf_e)] for i in range(n)))

    # --- CSV 2: 100-step context ---
    _write_csv(
        os.path.join(csv_dir, f"{base}_100steps.csv"),
        ['step_local', 'v_local_z', 'a_local_z', 'manipulability', 'dir_manipulability',
         'eff_mass', 'osim_lam', *JOINT_COLS, 'is_inference_region'],
        ([k, vel[i, ax], acc[i, ax], w[i], w_dir[i], meff[i], lam[i], *q[i],
          int(inf_s <= i < inf_e)] for k, i in enumerate(range(ctx_s, ctx_e))))

    # --- CSV 3: ground truth (once per pair) ---
    gt_path = os.path.join(pair_dir, "ground_truth.csv")
    if not os.path.exists(gt_path):
        _write_csv(gt_path, ["Parameter", "Value"], [["M_GT", M_GT], ["MU_GT", MU_GT]])
        print(f"Created unified Ground Truth file: {gt_path}")

    # --- metadata ---
    push_angle_rad = action_0 * np.pi
    metadata = {
        "RUN_ID": run_id,
        "TIMESTAMP": timestamp,
        "OBJ_SURFACE_PAIR": OBJ_SURFACE_PAIR,
        "GRIPPER_CLOSED": int(gripper_closed),
        "RANDOM_SEED": RANDOM_SEED,
        "ACTION_SOURCE": action_source,
        "ACTION_INDEX": run_id - 1 if action_source == "manual" else "",
        "ACTION_0": f"{action_0:.6f}",
        "ACTION_1": f"{action_1:.6f}",
        "X_DIR": x_dir,
        "PUSH_ANGLE_RAD": f"{push_angle_rad:.6f}",
        "PUSH_ANGLE_DEG": f"{np.degrees(push_angle_rad):.4f}",
        "YAW_OFFSET_RAD": f"{action_1 * 0.5:.6f}",
        "NUM_ACTION": NUM_ACTION,
        "START_MODE": START_MODE,
        "WINDOW_ANCHOR": "impact" if START_MODE == "approach" else "start",
        "WINDOW_OFFSET": CONTACT_WINDOW_OFFSET if START_MODE == "contact" else "",
        **(touch or {}),
        # what the estimator consumes: minimum over the 60-step window
        "worst_manipulability": f"{w_min:.6f}",
        "worst_dir_manipulability": f"{wd_min:.6f}",
        "worst_manipulability_step": w_min_step,
        "worst_dir_manipulability_step": wd_min_step,
        # whole-push minima, reference only
        "worst_manipulability_full": f"{w_min_full:.6f}",
        "worst_dir_manipulability_full": f"{wd_min_full:.6f}",
        "worst_manipulability_full_step": w_min_full_step,
        "worst_dir_manipulability_full_step": wd_min_full_step,
        # inertial channels: MAXIMUM is the adverse moment
        "INERTIA_FRAME": str(INERTIA_FRAME),
        "max_eff_mass": f"{me_max:.6f}",
        "max_eff_mass_step": me_max_step,
        "max_osim_lam": f"{lam_max:.6f}",
        "max_osim_lam_step": lam_max_step,
        "max_eff_mass_full": f"{me_max_full:.6f}",
        "max_osim_lam_full": f"{lam_max_full:.6f}",
        # joint configuration at the impact step and at the window start
        **{f"q{j}_at_impact": f"{q[t_peak, j]:.6f}" for j in range(NUM_ARM_JOINTS)},
        **{f"q{j}_at_inf_start": f"{q[inf_s, j]:.6f}" for j in range(NUM_ARM_JOINTS)},
        "OBJ_POS_X": OBJ_POS[0],
        "OBJ_POS_Y": OBJ_POS[1],
        "OBJ_POS_Z": OBJ_POS[2],
        "OBJ": OBJ,
        "OBJ_SIZE": OBJ_SIZE,
        "PUSH_VELOCITY_DURATION": PUSH_VELOCITY_DURATION,
        "SET_VELOCITY_DURATION": SET_VELOCITY_DURATION,
        "V_PUSHSET_SPEED": V_PUSHSET_SPEED,
        "DT": DT,
        "SMOOTHING_WINDOW": SMOOTHING_WINDOW,
        "TOTAL_STEPS": n,
        "GLOBAL_IMPACT_STEP": t_peak,
        "CTX_START_ABS": ctx_s,
        "CTX_END_ABS": ctx_e,
        "INF_START_ABS": inf_s,
        "INF_END_ABS": inf_e,
    }
    _write_csv(os.path.join(pair_dir, f"{base}_metadata.csv"),
               ["Parameter", "Value"], metadata.items())

    # --- plot ---
    plot_verification(
        os.path.join(vis_dir, f"{base}_verification.png"),
        run_id, action_0, t_peak, (inf_s, inf_e, ctx_s),
        vel[:, ax], acc[:, ax], w, w_dir, meff, lam, q,
        worst=dict(w=(w_min, w_min_step), wd=(wd_min, wd_min_step),
                   w_full=(w_min_full, w_min_full_step),
                   wd_full=(wd_min_full, wd_min_full_step),
                   me=(me_max, me_max_step), lam=(lam_max, lam_max_step)),
        gripper_closed=gripper_closed)

    print(f"\nCollection Successful (Trial {run_id}, "
          f"{'gripper closed' if gripper_closed else 'gripper opened'})!")
    print(f"Saved to: {csv_dir}")

    # --- EE trajectory log (where the hand actually went during the push) ---
    try:
        save_ee_trajectory(rec, R_push, pair_dir, csv_dir, vis_dir, base, run_id,
                           action_0, gripper_closed, inf_s, inf_e, pose_fn=pose_fn)
    except Exception as exc:                                # noqa: BLE001
        print(f"  [ee traj] not saved: {type(exc).__name__}: {exc}")

    # Returned (truthy) instead of True, so a caller can use the push without
    # re-reading the CSVs. "window" holds exactly the 60 inference-window rows
    # of the columns the real-robot evaluation reads from *_100steps.csv.
    win_cols = {"v_local_z": vel[:, ax], "a_local_z": acc[:, ax],
                "manipulability": w, "dir_manipulability": w_dir,
                "eff_mass": meff, "osim_lam": lam}
    return {
        "run_id": run_id, "timestamp": timestamp, "base": base,
        "pair_dir": pair_dir, "csv_dir": csv_dir, "vis_dir": vis_dir,
        "gripper_closed": bool(gripper_closed), "start_mode": START_MODE,
        "action_0": float(action_0), "action_1": float(action_1),
        "push_angle_deg": float(np.degrees(push_angle_rad)),
        "t_peak": int(t_peak), "inf_start": int(inf_s), "inf_end": int(inf_e),
        "m_gt": M_GT, "mu_gt": MU_GT, "obj_surface_pair": OBJ_SURFACE_PAIR,
        "window": {k: np.asarray(v[inf_s:inf_e], dtype=float)
                   for k, v in win_cols.items()},
    }


# =============================================================================
# 6b. EE TRAJECTORY LOG
# =============================================================================
EE_COLS = ["step", "t_s", "in_window",
           "x", "y", "z",                                   # base frame [m]
           "d_along_mm", "d_lateral_mm", "d_up_mm",         # from the push start [mm]
           "rot_deg", "rot_x_deg", "rot_y_deg", "rot_z_deg", # rotation from the start
           "push_axis_pitch_deg",                           # + = push axis tilted upward
           "v_along", "v_lateral", "v_up",                  # [m/s], base-frame components
           "commanded_v"]


def _rotvec(R):
    """Rotation vector (axis * angle, rad) of a rotation matrix."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2.0 * np.sin(ang)) * ang


EE_TGT_COLS = ["tgt_d_along_mm", "tgt_d_lateral_mm", "tgt_d_up_mm", "tgt_rot_deg",
               "lag_along_mm", "lag_lateral_mm", "lag_up_mm"]     # as the sim's ee_traj CSV


def _target_pose_fn(rec, pose_fn):
    """EE pose at the joint target q_d: the line plan's pose(), else panda_py.fk times the
    tool transform fixed at step 0 (fk(q0)^-1 O_T_EE(q0)). None if not possible."""
    if pose_fn is not None:
        return pose_fn
    if not hasattr(panda_py, "fk") or not rec.q:
        return None
    fk = lambda q: np.asarray(panda_py.fk(np.asarray(q, float)), float).reshape(4, 4)  # noqa
    C = np.linalg.inv(fk(rec.q[0])) @ np.asarray(rec.T[0], float)
    return lambda q: fk(q) @ C


def save_joint_lag(rec, csv_dir, base, inf_s, inf_e):
    """Per step and joint: the target q_d (get_qd), the measured q and dq, the lag
    e = q_d - q and the law's steady prediction (D/K) dq. Fits T_fit = sum(e dq) / sum(dq^2)
    per joint over the window and returns {j: (T_fit, D/K)}."""
    qd, q, dq = (np.asarray(x, float) for x in (rec.qd, rec.q, rec.dq))
    if not np.isfinite(qd).all():
        return None
    e = qd - q
    n = len(q)
    cols = ["step", "in_window"] + [f"{c}_j{j + 1}" for c in ("q", "qd", "dq", "lag", "pred_lag")
                                    for j in range(NUM_ARM_JOINTS)]
    _write_csv(os.path.join(csv_dir, f"{base}_joint_lag.csv"), cols, (
        [k, int(inf_s <= k < inf_e)] + [f"{v:.6f}" for v in
                                        (*q[k], *qd[k], *dq[k], *e[k], *(CTRL_LAG_T * dq[k]))]
        for k in range(n)))
    win = slice(inf_s, inf_e)
    out = {}
    for j in range(NUM_ARM_JOINTS):
        den = float((dq[win, j] ** 2).sum())
        out[j + 1] = ((float((e[win, j] * dq[win, j]).sum()) / den) if den > 1e-12 else float("nan"),
                      float(CTRL_LAG_T[j]))
    print("  [lag] joint lag time over the window, measured T_fit (law D/K): "
          + "  ".join(f"j{j} {a:.3f} ({b:.3f})" for j, (a, b) in out.items()) + " s")
    return out


def save_ee_trajectory(rec, R_push, pair_dir, csv_dir, vis_dir, base, run_id, action_0,
                       gripper_closed, inf_s, inf_e, pose_fn=None):
    """Per control step of the push: the EE position and orientation (libfranka O_T_EE,
    measured), split into along the push / sideways / up, relative to the push start.

    Writes  csv/<base>_ee_traj.csv  (one row per step),  vis/<base>_ee_traj.png,  and one
    row per push in  <pair>/ee_drift_summary.csv  (max / end vertical and sideways drift,
    rotation), and prints that row.
    """
    T = np.asarray(rec.T, float)
    n = len(T)
    p = T[:, 0:3, 3]
    R0 = T[0, 0:3, 0:3]
    Rp = R_push if R_push is not None else R0
    # horizontal push direction, horizontal sideways, world up
    u = Rp @ np.array([0.0, 0.0, 1.0])
    along = np.array([u[0], u[1], 0.0])
    along /= np.linalg.norm(along) + 1e-12
    up = np.array([0.0, 0.0, 1.0])
    lat = np.cross(up, along)
    d = p - p[0]
    d_al, d_lat, d_up = d @ along, d @ lat, d @ up
    rv = np.array([_rotvec(R0.T @ T[k, 0:3, 0:3]) for k in range(n)])      # in the start frame
    rot = np.degrees(np.linalg.norm(rv, axis=1))
    z_axis = T[:, 0:3, 2]                                                  # EE z = push axis
    pitch = np.degrees(np.arcsin(np.clip(z_axis[:, 2], -1, 1)))
    v = np.gradient(p, DT, axis=0) if n > 1 else np.zeros_like(p)
    t = np.arange(n) * DT

    # the joint TARGET's EE path (where the controller tells the hand to be) and the lag
    tgt = None
    try:
        tfn = _target_pose_fn(rec, pose_fn)
        qd_arr = np.asarray(rec.qd, float)
        if tfn is not None and len(qd_arr) == n and np.isfinite(qd_arr).all():
            Tt = np.array([tfn(qk) for qk in qd_arr])
            dt_ = Tt[:, 0:3, 3] - p[0]
            tgt = dict(al=dt_ @ along, lat=dt_ @ lat, up=dt_ @ up,
                       rot=np.degrees([np.linalg.norm(_rotvec(R0.T @ Tt[k, 0:3, 0:3]))
                                       for k in range(n)]))
    except Exception as exc:                                # noqa: BLE001
        print(f"  [ee traj] no target path: {type(exc).__name__}: {exc}")

    path = os.path.join(csv_dir, f"{base}_ee_traj.csv")
    _write_csv(path, EE_COLS + (EE_TGT_COLS if tgt else []), (
        [k, f"{t[k]:.3f}", int(inf_s <= k < inf_e),
         f"{p[k, 0]:.6f}", f"{p[k, 1]:.6f}", f"{p[k, 2]:.6f}",
         f"{1e3 * d_al[k]:.3f}", f"{1e3 * d_lat[k]:.3f}", f"{1e3 * d_up[k]:.3f}",
         f"{rot[k]:.4f}", *(f"{x:.4f}" for x in np.degrees(rv[k])), f"{pitch[k]:.4f}",
         f"{v[k] @ along:.5f}", f"{v[k] @ lat:.5f}", f"{v[k] @ up:.5f}", V_PUSH_SPEED]
        + ([] if tgt is None else [
            f"{1e3 * tgt['al'][k]:.3f}", f"{1e3 * tgt['lat'][k]:.3f}", f"{1e3 * tgt['up'][k]:.3f}",
            f"{tgt['rot'][k]:.4f}", f"{1e3 * (tgt['al'][k] - d_al[k]):.3f}",
            f"{1e3 * (tgt['lat'][k] - d_lat[k]):.3f}", f"{1e3 * (tgt['up'][k] - d_up[k]):.3f}"])
        for k in range(n)))
    lagfit = None
    try:
        lagfit = save_joint_lag(rec, csv_dir, base, inf_s, inf_e)
    except Exception as exc:                                # noqa: BLE001
        print(f"  [lag] not saved: {type(exc).__name__}: {exc}")

    win = slice(inf_s, inf_e)
    summ = dict(
        trial=run_id, base=base, gripper_closed=int(gripper_closed),
        push_angle_deg=round(float(np.degrees(action_0 * np.pi)), 3), steps=n,
        start_x=round(float(p[0, 0]), 5), start_y=round(float(p[0, 1]), 5),
        start_z=round(float(p[0, 2]), 5),
        travel_along_mm=round(1e3 * float(d_al[-1]), 2),
        up_end_mm=round(1e3 * float(d_up[-1]), 3),
        up_max_mm=round(1e3 * float(d_up.max()), 3),
        up_min_mm=round(1e3 * float(d_up.min()), 3),
        up_window_end_mm=round(1e3 * float(d_up[min(inf_e, n) - 1]), 3),
        lateral_end_mm=round(1e3 * float(d_lat[-1]), 3),
        lateral_maxabs_mm=round(1e3 * float(np.abs(d_lat).max()), 3),
        rot_end_deg=round(float(rot[-1]), 3), rot_max_deg=round(float(rot.max()), 3),
        pitch_start_deg=round(float(pitch[0]), 3), pitch_end_deg=round(float(pitch[-1]), 3),
        up_per_100mm_along=round(float(d_up[-1] / d_al[-1] * 100) if abs(d_al[-1]) > 1e-4
                                 else float("nan"), 3),
        v_up_window_mean_mm_s=round(1e3 * float((v[win] @ up).mean()), 3),
        v_along_window_mean_mm_s=round(1e3 * float((v[win] @ along).mean()), 2),
        v_along_window_peak_mm_s=round(1e3 * float((v[win] @ along).max()), 2),
        target_path=PUSH_TARGET_PATH,
        gains="K " + " ".join(f"{x:g}" for x in CTRL_STIFFNESS)
              + " / D " + " ".join(f"{x:g}" for x in CTRL_DAMPING))
    if tgt is not None:
        summ.update(
            tgt_lateral_end_mm=round(1e3 * float(tgt["lat"][-1]), 3),
            tgt_lateral_maxabs_mm=round(1e3 * float(np.abs(tgt["lat"]).max()), 3),
            tgt_up_end_mm=round(1e3 * float(tgt["up"][-1]), 3),
            tgt_up_maxabs_mm=round(1e3 * float(np.abs(tgt["up"]).max()), 3),
            tgt_rot_end_deg=round(float(tgt["rot"][-1]), 3),
            lag_along_max_mm=round(1e3 * float(np.abs(tgt["al"] - d_al).max()), 3),
            lag_lateral_maxabs_mm=round(1e3 * float(np.abs(tgt["lat"] - d_lat).max()), 3),
            lag_up_maxabs_mm=round(1e3 * float(np.abs(tgt["up"] - d_up).max()), 3))
    if lagfit:
        summ.update({f"lag_T_fit_j{j}": round(a, 4) for j, (a, _) in lagfit.items()})
    spath = os.path.join(pair_dir, "ee_drift_summary.csv")
    new = not os.path.exists(spath)
    with open(spath, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ))
        if new:
            wr.writeheader()
        wr.writerow(summ)
    print(f"--- EE trajectory: along {summ['travel_along_mm']:+.1f} mm, up end "
          f"{summ['up_end_mm']:+.2f} mm (max {summ['up_max_mm']:+.2f}, min {summ['up_min_mm']:+.2f}), "
          f"sideways end {summ['lateral_end_mm']:+.2f} mm, rotation end {summ['rot_end_deg']:.2f} deg, "
          f"push-axis pitch {summ['pitch_start_deg']:+.2f} -> {summ['pitch_end_deg']:+.2f} deg ---")
    print(f"Saved EE trajectory: {path}")

    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for a in ax:
        a.axvspan(inf_s, inf_e, color="yellow", alpha=0.15, label="60-step window")
        a.grid(alpha=0.3)
    ax[0].plot(d_al * 1e3, "b-", label="actual")
    ax[0].set_ylabel("along push [mm]")
    ax[1].plot(d_up * 1e3, "r-", label="up")
    ax[1].plot(d_lat * 1e3, "g-", label="sideways")
    if tgt is not None:
        ax[0].plot(tgt["al"] * 1e3, "b--", lw=1, label="joint target")
        ax[0].legend(fontsize=8)
        ax[1].plot(tgt["up"] * 1e3, "r--", lw=1, label="up, joint target")
        ax[1].plot(tgt["lat"] * 1e3, "g--", lw=1, label="sideways, joint target")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("drift [mm]")
    ax[1].legend(fontsize=8)
    ax[2].plot(rot, "k-", label="total")
    for j, c in enumerate("xyz"):
        ax[2].plot(np.degrees(rv[:, j]), lw=1, label=f"about start-frame {c}")
    ax[2].set_ylabel("rotation from start [deg]")
    ax[2].legend(fontsize=7, ncol=2)
    ax[3].plot(1e3 * (v @ along), "b-", label="along")
    ax[3].plot(1e3 * (v @ up), "r-", label="up")
    ax[3].plot(1e3 * (v @ lat), "g-", label="sideways")
    ax[3].axhline(1e3 * V_PUSH_SPEED, color="k", ls=":", lw=1, label="commanded")
    ax[3].set_ylabel("EE velocity [mm/s]")
    ax[3].set_xlabel("push step (10 ms)")
    ax[3].legend(fontsize=7, ncol=4)
    fig.suptitle(f"EE trajectory, trial {run_id} ({'closed' if gripper_closed else 'opened'}), "
                 f"{np.degrees(action_0 * np.pi):+.1f} deg | up end {summ['up_end_mm']:+.2f} mm, "
                 f"sideways end {summ['lateral_end_mm']:+.2f} mm, rot {summ['rot_end_deg']:.2f} deg")
    fig.tight_layout()
    fig.savefig(os.path.join(vis_dir, f"{base}_ee_traj.png"), dpi=110)
    plt.close(fig)
    return summ


# =============================================================================
# 7. VERIFICATION PLOT
# =============================================================================
def _plot_velocity(ax, steps, win, vel, ctx_s):
    ax.plot(steps, vel, 'b-', alpha=0.3, label='Full Velocity')
    ax.plot(steps[win], vel[win], 'b-', linewidth=3, label='60-Step Window')
    ax.axvline(ctx_s, color='g', linestyle='--', alpha=0.5, label='Context Window Start')
    ax.set_title("Velocity Output")
    ax.set_ylabel("Velocity (m/s)")


def _plot_acceleration(ax, steps, win, acc, t_peak):
    ax.plot(steps, acc, 'r-', alpha=0.3, label='Full Acceleration')
    ax.plot(steps[win], acc[win], 'r-', linewidth=3, label='60-Step Window')
    ax.axvline(t_peak, color='k', linestyle='--', alpha=0.8, label='Impact Peak')
    ax.set_title(f"Acceleration: Peak at Step {t_peak}")
    ax.set_ylabel("Acceleration (m/s^2)")


def _mark(ax, step, value, marker, color, label, text_offset=None):
    ax.plot(step, value, marker=marker, markersize=15, color=color,
            markeredgecolor='black', markeredgewidth=1.2, zorder=6,
            linestyle='none', label=label)
    if text_offset is not None:
        ax.annotate(f"{value:.5f}\nstep {step}", xy=(step, value),
                    xytext=text_offset, textcoords='offset points', fontsize=9,
                    fontweight='bold', color=color,
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.4),
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=color, alpha=0.85))


def _plot_manipulability(ax, steps, win, w, w_dir, worst):
    """w and w_dir on twin axes (a 6-D volume and a radius), window minima marked."""
    (w_min, w_step), (wd_min, wd_step) = worst['w'], worst['wd']
    (wf, wf_step), (wdf, wdf_step) = worst['w_full'], worst['wd_full']

    ax.plot(steps, w, 'g-', linewidth=1.4, alpha=0.45, label='w (full)')
    ax.plot(steps[win], w[win], 'g-', linewidth=2.8, label='w (window)')
    _mark(ax, w_step, w_min, 'v', 'darkgreen',
          f'worst w (window) = {w_min:.5f}', text_offset=(12, -28))
    if wf_step != w_step:
        ax.plot(wf_step, wf, marker='x', markersize=10, color='gray',
                markeredgewidth=2, linestyle='none', zorder=5,
                label=f'worst w (full) = {wf:.5f}')
    ax.set_ylabel("w", color='darkgreen')
    ax.tick_params(axis='y', labelcolor='darkgreen')

    ax2 = ax.twinx()
    ax2.plot(steps, w_dir, color='purple', linewidth=1.4, alpha=0.40,
             label='$w_{dir}$ (full)')
    ax2.plot(steps[win], w_dir[win], color='purple', linewidth=2.8,
             label='$w_{dir}$ (window)')
    _mark(ax2, wd_step, wd_min, '^', 'indigo',
          f'worst $w_{{dir}}$ (window) = {wd_min:.5f}', text_offset=(12, 22))
    if wdf_step != wd_step:
        ax2.plot(wdf_step, wdf, marker='x', markersize=10, color='plum',
                 markeredgewidth=2, linestyle='none', zorder=5,
                 label=f'worst $w_{{dir}}$ (full) = {wdf:.5f}')
    ax2.set_ylabel("$w_{dir}$", color='indigo')
    ax2.tick_params(axis='y', labelcolor='indigo')
    ax2.grid(False)

    ax.set_title(f"Manipulability | window worst: w={w_min:.5f} @ {w_step}, "
                 f"$w_{{dir}}$={wd_min:.5f} @ {wd_step}")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    return h1 + h2, l1 + l2


def _plot_inertia(ax, steps, win, meff, lam, worst):
    """m_eff and Lambda on one log axis (both kg), window maxima marked."""
    (me_max, me_step), (lam_max, lam_step) = worst['me'], worst['lam']
    for series, color, dark, name, (vmax, vstep), label_max in (
            (meff, 'tab:green', 'darkgreen', '$m_{eff}$', (me_max, me_step),
             f'max $m_{{eff}}$ (window) = {me_max:.4f}'),
            (lam, 'tab:brown', 'saddlebrown', r'mean $\Lambda_{ii}$', (lam_max, lam_step),
             f'max $\\Lambda$ (window) = {lam_max:.4f}')):
        ax.plot(steps, series, color=color, linewidth=1.4, alpha=0.45, label=f'{name} (full)')
        ax.plot(steps[win], series[win], color=color, linewidth=2.8, label=f'{name} (window)')
        ax.plot(vstep, vmax, marker='^', markersize=13, color=dark,
                markeredgecolor='black', linestyle='none', zorder=6, label=label_max)
    if np.all(meff > 0) and np.all(lam > 0):
        ax.set_yscale('log')
    ax.set_title(f"Operational-space inertia ({INERTIA_FRAME}) | window max: "
                 f"m_eff={me_max:.4f} kg, Lambda={lam_max:.4f} kg")
    ax.set_ylabel("[kg]")


def _plot_joints(ax, steps, win, q, inf_s, t_peak):
    """Each joint relative to its value at the window start, so the few
    hundredths of a radian the push moves each joint stay visible."""
    q_ref = q[inf_s]
    for j in range(NUM_ARM_JOINTS):
        line, = ax.plot(steps, q[:, j] - q_ref[j], linewidth=1.2, alpha=0.45)
        ax.plot(steps[win], q[win, j] - q_ref[j], color=line.get_color(), linewidth=2.4,
                label=f"q{j} (at window start {q_ref[j]:+.3f} rad)")
    ax.axvline(t_peak, color='k', linestyle='--', alpha=0.6, label='Impact Peak')
    span = np.ptp(q[win], axis=0)
    ax.set_title(f"Joint configuration, relative to window start | largest "
                 f"in-window change: q{int(np.argmax(span))} ({np.max(span):.4f} rad)")
    ax.set_ylabel("q - q(window start) [rad]")


def plot_verification(path, run_id, action_0, t_peak, bounds, vel, acc,
                      w, w_dir, meff, lam, q, worst, gripper_closed=True):
    inf_s, inf_e, ctx_s = bounds
    steps = np.arange(len(vel))
    win = slice(inf_s, inf_e)

    fig, axes = plt.subplots(5, 1, figsize=(12, 18))
    fig.suptitle(f"Push Trial {run_id} ({'gripper closed' if gripper_closed else 'gripper opened'}"
                 f", {START_MODE} start)"
                 f" | a0={action_0:+.3f} ({np.degrees(action_0 * np.pi):+.1f} deg)"
                 + (f" | Impact Peak at Step {t_peak}" if START_MODE == "approach"
                    else f" | window from push step {inf_s}"), fontsize=14, fontweight='bold')

    # Shade the inference window first so it sits first in each legend.
    for ax in axes[2:]:
        ax.axvspan(inf_s, inf_e, color='yellow', alpha=0.12, zorder=0,
                   label='60-step inference window')
        ax.set_xlabel("Steps")
    for ax in axes:
        ax.grid(True, alpha=0.3)

    _plot_velocity(axes[0], steps, win, vel, ctx_s)
    _plot_acceleration(axes[1], steps, win, acc, t_peak)
    manip_handles, manip_labels = _plot_manipulability(axes[2], steps, win, w, w_dir, worst)
    _plot_inertia(axes[3], steps, win, meff, lam, worst)
    _plot_joints(axes[4], steps, win, q, inf_s, t_peak)

    axes[0].legend()
    axes[1].legend()
    axes[2].legend(manip_handles, manip_labels, loc='best', fontsize=7, ncol=2)
    axes[3].legend(loc='best', fontsize=7, ncol=2)
    axes[4].legend(loc='best', fontsize=7, ncol=2)

    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


# =============================================================================
# 8. MAIN LOOP
# =============================================================================
def sample_action(rng, trial):
    """(a0, a1, action_source) for this trial."""
    if USE_MANUAL_ACTIONS:
        a0 = float(MANUAL_A0[trial - 1])
        a1 = (float(MANUAL_A1[trial - 1]) if MANUAL_A1 is not None
              else rng.uniform(-1.0, 1.0))
        return a0, a1, "manual"
    a0 = rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
    return a0, rng.uniform(-1.0, 1.0), "random"


def run_random_poses(save_dir=DATA_DIR, on_saved=None):
    """The collection loop. The two arguments are passed through to
    run_push_trial; called with none, it behaves exactly as before."""
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(RANDOM_SEED)
    print(f"Action sampling seeded with RANDOM_SEED={RANDOM_SEED}")

    panda = None
    model = None
    gripper = None
    saved = 0

    def reconnect(exc, what):
        """Drop the broken connections and open new ones (panda, model AND gripper:
        the gripper has its own libfranka connection, which goes stale with the arm's)."""
        nonlocal panda, model, gripper
        print(f"\n[connection] {exc}\n[connection] reconnecting to {HOSTNAME} "
              f"({what}) ...")
        panda = None          # drop the old connections first
        gripper = None
        time.sleep(CONNECTION_WAIT)
        panda = panda_py.Panda(HOSTNAME)
        model = panda.get_model()
        gripper = libfranka.Gripper(HOSTNAME)
        print("[connection] reconnected (arm and gripper).")

    def robust(fn, what):
        """fn(panda) for a plain motion, reconnecting and repeating it on a lost
        connection (CONNECTION_RETRIES times)."""
        for attempt in range(1, CONNECTION_RETRIES + 2):
            try:
                return fn(panda)
            except RuntimeError as exc:
                if attempt > CONNECTION_RETRIES or not _is_connection_error(exc):
                    raise
                reconnect(exc, f"repeating: {what}")

    try:
        print(f"Connecting to {HOSTNAME}...")
        panda = panda_py.Panda(HOSTNAME)
        gripper = libfranka.Gripper(HOSTNAME)
        model = panda.get_model()
        open_width = gripper_open_width(gripper)

        print("Moving to Neutral (Start) Position...")
        panda.move_to_start()
        time.sleep(1.0)

        checks_done = False
        for trial in range(1, NUM_RANDOM_TRIALS + 1):
            print(f"\n=== Trial {trial}/{NUM_RANDOM_TRIALS} ===")
            # a0: 0.5 left lateral, 0.75 left behind diag, 0.25 left ahead diag,
            #     negative values mirror to the right.
            a0, a1, action_source = sample_action(rng, trial)
            x_dir = -1
            print(f"Sampled action: a0={a0:+.4f} ({np.degrees(a0 * np.pi):+.2f} deg), "
                  f"a1={a1:+.4f}, x_dir={x_dir}")

            for gripper_closed in GRIPPER_STATES:
                for attempt in range(1, CONNECTION_RETRIES + 2):
                    try:
                        result = run_push_trial(panda, gripper, model, trial, a0, a1, x_dir,
                                                action_source, gripper_closed,
                                                run_checks=not checks_done,
                                                open_width=open_width,
                                                save_dir=save_dir, on_saved=on_saved)
                        break
                    except RuntimeError as exc:
                        # A lost connection ("libfranka: UDP receive: Timeout" and
                        # the like) costs this one trial, not the session: reconnect
                        # and run the trial again from Phase 1.
                        if attempt > CONNECTION_RETRIES or not _is_connection_error(exc):
                            raise
                        reconnect(exc, f"repeating trial {trial}, attempt {attempt + 1}")
                        if START_MODE == "contact":
                            print("[connection] re-place the object if it was moved.")
                if result == UNREACHABLE:
                    # Same poses for both gripper states: if one is unreachable,
                    # the other is too.
                    print("Skipping the rest of this trial.")
                    robust(lambda p: p.move_to_start(), "move to start")
                    break
                checks_done = True
                saved += result == SAVED

            
            if USE_MANUAL_ACTIONS and a0 == -_MAG[-1]:
                # Lift over the object before swinging to the other side. If the
                # connection drops on the way, the repeat lifts straight up from
                # wherever the hand stopped and then goes to neutral, so it never
                # goes back down next to the object.
                dz = 0.15
                state = {"first": True}

                def lift_and_return(p):
                    if state.pop("first", False):
                        move_to_ik(p, get_pose_from_actions(a0, 0.0, x_dir), 0.1,
                                   "Move to pushset")
                    pose = p.get_pose()
                    if pose[2, 3] < FIXED_Z + dz - 0.01:
                        pose[2, 3] = FIXED_Z + dz   # translation only; rotation untouched
                        move_to_ik(p, pose, 0.1, f"Lift to +{dz * 100:.0f} cm",
                                   ref="current")
                    print("Angle sign transition detected. Returning to Neutral...")
                    p.move_to_start()
                robust(lift_and_return, "lift and return to neutral")
                time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception:
        log.exception("Collection aborted")
    finally:
        print(f"\n{saved} push(es) saved.")
        if panda is not None:
            print("Returning to Neutral...")
            try:
                robust(lambda p: p.move_to_start(), "return to neutral")
            except Exception:
                log.exception("Could not return to the start pose")


if __name__ == "__main__":
    run_random_poses()