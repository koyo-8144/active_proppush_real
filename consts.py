import os

import numpy as np

hostname_vincent = '172.22.2.3'
hostname_bob = '172.22.2.4'
hostname_zaphod = '172.22.2.30'

USER_NAME = 'cobotmakerspace'
PASSWORD = 'cobotmakerspace'



PUSHSET_POSE_V1 = np.array([
    [ 0.,  1., 0.,  0.41308047,],
    [ 0.,  0., 1., -0.01612842,],
    [ 1.,  0., 0.,  0.07658673,],
    [ 0.,  0., 0.,          1.,]
])




PUSHSET_Q_V1 = np.array([
    -0.852148751337913, 1.1573284969047053, -0.12168608730060357, -1.2507769851512773, 0.7917023137013117, 0.986492392027983, -1.9371021080181205
])



PUSHSET_Q = PUSHSET_Q_V1

PUSHSET_POSE = PUSHSET_POSE_V1
USE_IK = 1
# Push-set IK (collect_multi_angle_data.solve_ik_robust, 2026-12-16):
#   "ready"    franka_ik.solve: the valid panda_py.ik / ik_full solution closest to the
#              FIXED ready pose, the same rule as the simulation (--ik_solver=panda;
#              datasets *_ikpanda). The posture no longer depends on the previous trial.
#   "current"  the earlier rule: closest to the arm's current q.
IK_REF = "ready"
NUM_ACTION = 1

# HOSTNAME = hostname_vincent
# HOSTNAME = hostname_bob
HOSTNAME = hostname_zaphod


# cube, tincan, placon
OBJ = "tincan"
M_GT = 0.346
# M_GT = 0.0
# rubber, woodsmooth, woodrough
SURFACE = "woodsmooth"

USE_MANUAL_ACTIONS = True

# Push-angle magnitudes for USE_MANUAL_ACTIONS (collect_multi_angle_data.py):
# MANUAL_A0 = [-m for m in _MAG] + _MAG, negative side first; one trial per entry.
# push angle [deg] = a0 * 180:
#     0.30 -> 54 deg      0.35 -> 63 deg      0.40 -> 72 deg      0.45 -> 81 deg
#     0.50 -> 90 deg (lateral)    0.60 -> 108 deg     0.70 -> 126 deg
_MAG = [0.30, 0.40, 0.50, 0.60, 0.70]
# _MAG = [0.30, 0.325, 0.35, 0.375, 0.40, 0.425, 0.45, 0.475, 0.50]
# _MAG = [0.30, 0.35, 0.40, 0.45]
CLOSE_GRIPPER_EVAL = True

if OBJ == "cube":
    FIXED_Z = 0.09
    OBJ_SIZE = 0.15 # cube:15cm^3, tincan: 10cm^3, placon: 12cm^3

    if SURFACE == "rubber":
        MU_GT = 0.4334
    elif SURFACE == "woodsmooth":
        MU_GT = 0.3421
    elif SURFACE == "woodrough":
        MU_GT = 0.2550
elif OBJ == "tincan":
    FIXED_Z = 0.07
    OBJ_SIZE = 0.10

    if SURFACE == "rubber":
        MU_GT = 0.3654
    elif SURFACE == "woodsmooth":
        MU_GT = 0.2724
    elif SURFACE == "woodrough":
        MU_GT = 0.3747
elif OBJ == "placon":
    FIXED_Z = 0.07
    OBJ_SIZE = 0.12

    if SURFACE == "rubber":
        MU_GT = 0.2987
    elif SURFACE == "woodsmooth":
        MU_GT = 0.1580
    elif SURFACE == "woodrough":
        MU_GT = 0.1799


OBJ_SURFACE_PAIR = f"{OBJ}{M_GT}-{SURFACE}_{MU_GT}"


G = 9.81

# Real-World Ranges
REAL_M_MAX = 1.980
REAL_M_MIN = 0.211
REAL_MU_MAX = 0.4334
REAL_MU_MIN = 0.1580
REAL_M_RANGE = REAL_M_MAX - REAL_M_MIN
REAL_MU_RANGE = REAL_MU_MAX - REAL_MU_MIN
REAL_FRIC_RANGE = (REAL_M_MAX * REAL_MU_MAX * G) - (REAL_M_MIN * REAL_MU_MIN * G)


# Object centre in the robot base frame (collect_multi_angle_data.py, plot_push_geometry.py).
# x = 0.3 is the simulation's position (phypush_mujoco.CUBE_XY).
OBJ_POS = np.array([0.3, 0.0, FIXED_Z])
# OBJ_POS = np.array([0.4, 0.0, FIXED_Z])

# =============================================================================
# ONLINE ESTIMATION  (estimators.py, collect_estimate.py, plot_estimate_polar.py)
# =============================================================================
# Variants to load (each as PhyPush and / or ProPPush, ESTIMATOR_BACKENDS below). Any subset of:
#   vel_only, vel_manip_cond, vel_dirmanip_cond, vel_manip_seq,
#   vel_dirmanip_seq, vel_osim_seq, vel_eff_seq
# (The ESTIMATOR_VARIANTS environment variable, if set, overrides this list.)
ESTIMATOR_VARIANTS = [
    "vel_only",
    "vel_manip_cond",
    "vel_dirmanip_cond",
    "vel_manip_seq",
    "vel_dirmanip_seq",
    # "vel_osim_seq",
    # "vel_eff_seq",
]

# =============================================================================
# START MODE  (collect_multi_angle_data.py, collect_estimate.py, estimators.py)
# =============================================================================
#   "approach"  the hand starts 12 cm off the object and hits it (the original
#               pushes; window = 3 steps before the impact peak + 57 after)
#   "contact"   the closed gripper starts touching the object at rest: after the set
#               phase the robot stays where it is and waits while you place the object
#               against the gripper by hand (press Enter, or CONTACT_WAIT seconds), then
#               pushes from rest; window = the first 60 steps of the push
#               (+ CONTACT_WINDOW_OFFSET). Matches the simulated contact-start data
#               (collect.py --start-mode contact).
# The data, the online estimates and the model checkpoints are kept apart per mode.
START_MODE = "contact"

CONTACT_WAIT = 1.5           # "enter": wait for Enter; a number: wait that many seconds
CONTACT_SETTLE = 1.0             # s, still time after Enter (hand away from the object)
CONTACT_PUSH_DURATION = 1.0      # s, push length (100-step context + margin; sim: 1.0 s)
# The real logger stores the state read BEFORE each 10 ms command, the simulator the
# state AFTER it, so real step k+1 is sim step k. Offset 1 makes the real window start
# at the same moment as the simulated one (sim window_offset 0).
CONTACT_WINDOW_OFFSET = 1
# After the push the hand backs off along the push line, away from the object, so it
# does not stay pressed on it. CONTACT_RETREAT = 0 switches this off.
CONTACT_RETREAT = 0.05           # m, back-off distance
CONTACT_RETREAT_SPEED = 0.05     # m/s
CONTACT_RETREAT_DELAY = 0.0      # s, wait after the push before backing off

# =============================================================================
# PUSH MOTION CORRECTIONS  (collect_multi_angle_data.py, the recorded push only)
# =============================================================================
# The EE log of 2026-12-10 showed the hand starting 1.9 deg tilted up, the push
# command following that tilt (+2.6 mm over 80 mm), and the hand twisting ~1.8 deg and
# veering ~4.7 mm sideways while it took up the load (nothing held its orientation).
# The set phase (before the push) gets the same corrections when any is on.
# PUSH_LEVEL            push along the HORIZONTAL part of the hand's pointing direction
#                       (no upward / downward component in the command)
# PUSH_HOLD_ORIENTATION turn the hand back to its orientation at the push start
#                       (angular velocity = PUSH_K_ROT x rotation error, <= PUSH_W_MAX)
# PUSH_HOLD_LINE        pull the hand back onto the straight push line, sideways and
#                       vertically only (= PUSH_K_LINE x offset, <= PUSH_V_CORR_MAX); the
#                       speed ALONG the push is never corrected, it is the measured signal
# All False = the push as before 2026-12-10.
PUSH_LEVEL = True
PUSH_HOLD_ORIENTATION = False
PUSH_HOLD_LINE = False
PUSH_K_ROT = 5.0           # 1/s  (15 made the hand oscillate, period ~0.55 s; keep <= 5)
PUSH_W_MAX = 0.3           # rad/s
PUSH_K_LINE = 5.0          # 1/s  (same)
PUSH_V_CORR_MAX = 0.02     # m/s

# =============================================================================
# TRAINED MODELS  (estimators.py)
# =============================================================================
# The training repo on this computer, and the checkpoint set of each start mode
# (results/checkpoints/<tag>/ for PhyPush, results/diffusion/<tag>/ for ProPPush).
PHYPUSH_REPO = os.path.expanduser(os.environ.get("PHYPUSH_REPO", "~/active_proppush_mujoco"))
MODEL_TAG = {                     # gripper closed
    "approach": "data_cube_closed_gripper_multi_angle_mjx__noisy",   # old, approach only
    "contact": "data_cube_closed_gripper_multi_angle_warp_fr3v2_imp10_pads_contact_line_com_eqT_ikpanda_jpsysidw1",
}
MODEL_TAG_OPENED = {              # gripper opened (trained 2026-12-10, contact only)
    "contact": "data_cube_opened_gripper_multi_angle_warp_fr3v2_imp10_pads_contact_line_com_eqT_ikpanda_jpsysidw1",
}


def model_tag(mode=None, gripper="closed"):
    """Checkpoint set of a start mode and gripper state. The models follow
    GRIPPER_MODE: "closed" / "opened" load that set, "both" loads both sets and every
    push is estimated with the models of its own gripper state."""
    tags = MODEL_TAG if gripper == "closed" else MODEL_TAG_OPENED
    mode = mode or START_MODE
    if mode not in tags:
        raise KeyError(f"no {gripper}-gripper models for START_MODE={mode!r} "
                       f"(consts.MODEL_TAG{'' if gripper == 'closed' else '_OPENED'})")
    return tags[mode]
# Which estimators run for the variants in ESTIMATOR_VARIANTS:
#   "both"      PhyPush '<variant>' AND ProPPush '<variant>_diffusion', as pairs (default)
#   "phypush"   PhyPush Transformer only
#   "proppush"  ProPPush Diffusion only (its frozen Transformer still runs inside it)
# The ESTIMATOR_BACKENDS environment variable, if set, overrides this.
ESTIMATOR_BACKENDS = "both"
PROPPUSH_CKPT = "last"           # last | best  (evaluate_diffusion.py uses last)
PROPPUSH_N_Z = 100               # samples per push
# Push-by-push figure: False = one estimates_<session>.png with every estimator's line;
# True = that figure AND one per variant (its PhyPush and ProPPush lines together) in
# estimates_<session>_lines/<variant>.png. Env SAVE_EACH_LINE overrides.
SAVE_EACH_LINE = True

# Gripper state(s) pushed at every angle: "closed", "opened" or "both".
# Read by collect_multi_angle_data.py and collect_estimate.py (which pushes),
# and by plot_estimate_polar.py (which images to draw).
# "both" pushes closed first, then opened, as before.
# The models follow it too (consts.model_tag): "opened" loads the opened-gripper
# checkpoints, "both" loads both sets and estimates each push with its own state's models.
GRIPPER_MODE = "both"

# =============================================================================
# SIM-vs-REAL PUSH GEOMETRY CHECK  (plot_push_geometry.py)
# =============================================================================
# A small extract of the MJX training CSV: push_angle_deg, push_dir_b_*,
# arm_q0..6 and arm_ee_pos_* for 5 rows near each real angle. Made on the
# simulation computer (command in README.md, "Sim-vs-real push geometry") and
# copied here; any collect.py CSV with those columns works too.
SIM_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_geom_check.csv")
# Which sim angle a real push angle corresponds to:
#     sim_angle = SIM_ANGLE_SIGN * real_angle + SIM_ANGLE_OFFSET_DEG
# +1 / 0 for the MJX collector: phypush_mjx.MjxPush._start_pose places the push
# start at CUBE_XY + r (cos theta, sin theta) with the hand yawed theta + pi,
# exactly what get_pose_from_actions does with theta = a0 * 180, and collect.py
# simulates real trial1 (a0 = -0.3) at -54 deg. (compare_sim_real_channels.py
# uses -1 for its sim_channels.csv; plot_push_geometry.py shows which is right
# for a given sim CSV: the arms overlap only with the right sign.)
SIM_ANGLE_SIGN = 1.0
SIM_ANGLE_OFFSET_DEG = 0.0# Push command and joint gains (2026-12-14; the sim defaults, see the project doc
# claude/FINDINGS_push_drift_sim.md).
# PUSH_TARGET_PATH  "line":  the joint path is planned before the push so that the joint TARGET
#                            keeps the EE on the straight levelled line at V_PUSH_SPEED with the
#                            start orientation (panda_py.fk, checked against libfranka's Jacobian
#                            at the start); each tick sends (q_plan[k] - q_d) / DT
#                   "twist": pinv(J) v every tick (before 2026-12-14; the target bends a little)
# CTRL_STIFFNESS / CTRL_DAMPING: controllers.IntegratedVelocity gains (tau = K (q_d - q) - D dq).
#   eqT (default): equal D/K = 0.083 s per joint -> the hand stays much closer to the line.
#   panda-py defaults (before): K 600 600 600 600 250 150 50, D 50 50 50 20 20 20 10.
# Models must be trained on sim data with the same setting (CSV names with _line ... _eqT).
# NOTE: the sim now pushes at the cube's centre-of-mass height (table top + OBJ_SIZE / 2).
#   FIXED_Z must be that height in the robot base frame for the real push to match; measure it.
PUSH_TARGET_PATH = "line"
CTRL_STIFFNESS = [600.0, 600.0, 600.0, 600.0, 250.0, 240.0, 120.0]
CTRL_DAMPING = [50.0, 50.0, 50.0, 50.0, 20.83, 20.0, 10.0]

# 	joint 1	 2	3	4	5	6	7
# stiffness now	600	600	600	600	250	150	50
# damping now	50	50	50	20	20	20	10
# lag time D/K now [s]	0.083	0.083	0.083	0.033	0.080	0.133	0.200
# stiffness, sim (eqT)	600	600	600	600	250	240	120
# damping, sim (eqT)	50	50	50	50	20.83	20	10