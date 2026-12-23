"""Settings of collect_seq_push.py (sequential pushes of one object, SeqPhyPush and active pushing).

Robot address, joint gains and the push command are taken from consts.py, so that they stay the same as
in collect_multi_angle_data.py. Everything that belongs to the sequential pushes is here.
"""
import os

from active_proppush.consts import (CONTACT_WINDOW_OFFSET, CTRL_DAMPING, CTRL_STIFFNESS,  # noqa: F401
                                    HOSTNAME, PUSH_TARGET_PATH)

# =============================================================================
# OBJECT AND SURFACE: CHECK THESE BEFORE EVERY SESSION
# =============================================================================
OBJ = "placon"                     # a name in OBJECTS
M_GT = 1.010                      # kg, weighed, with everything that is inside. None: asked at the start
SURFACE = "woodsmooth"                   # a name in the object's "mu" table. None: asked at the start
NOTES = ""                       # free text for the session, for example "0.5 kg weight in the middle"

# size: x, y, z edges [m], standing on the x-y face. open_top: (wall, floor) [m] of a box without a lid, else None.
# mu: measured dynamic friction of the object on each surface; None = not measured.
# (The mu values are those of consts.py. Measure again if the object or the surface has changed.)
# Only boxes and cubes: test_face_push.py plans pushes on flat faces. The top must be at least about
# 0.13 m above the table, because the hand pushes 0.107 m above it (the camera needs that height).
OBJECTS = {
    "cube": dict(size=(0.15, 0.15, 0.15), open_top=(0.015, 0.010),
                 mu=dict(rubber=0.4334, woodsmooth=0.3421, woodrough=0.2550)),
    # standing upright (0.24 m vertical), closed box. CHECK the size with a ruler, to the millimetre.
    "placon": dict(size=(0.12, 0.12, 0.24), open_top=None,
                   mu=dict(rubber=0.2987, woodsmooth=0.1580, woodrough=0.1799)),
}

# =============================================================================
# PUSH (the same values as in the simulated data realsetup_*)
# =============================================================================
GRIPPER = "closed"               # closed or opened, for the whole session
FIXED_Z = 0.095                   # m, EE height of the push in the base frame
PUSH_SPEED = 0.08                # m/s
PUSH_TIME = 1.0                  # s; the model reads the first 60 steps of 10 ms
LATERAL_RANGE = (-0.01, 0.01)    # m, contact point from the middle of the face, uniform
AREA = (0.35, 0.725, -0.35, 0.35)    # xmin, xmax, ymin, ymax [m]: object centre before a push
CAMERA_EXTRA = 0.015             # m, bracket and cable below the camera housing. MEASURE IT
CLEAR_TABLE = 0.01               # m, smallest distance of arm and camera to the table
CLEAR_OBJECT = 0.02              # m, and to the object

# =============================================================================
# WHICH PUSH NEXT (the behaviour policy of the data)
# =============================================================================
#   "random"        every possible face that keeps the object inside the area has the same probability; faces that
#                   push it out are used only if there is no other. Best for learning a push policy later: the
#                   probability of the choice (propensity) is known and all kinds of pushes occur.
#   "least_pushed"  the face pushed least often so far; if equal, a random one
#   "ask"           you choose the face (keys 0-3); no propensity
# You can always choose another face in the window. Such a push is marked human_choice, without propensity.
POLICY = "sim"             # sim, random, least_pushed or ask
N_MAX = 10                       # pushes per episode, as in the simulated data

# A new episode starts by itself when the object has moved this much between two pushes (by hand).
HAND_MOVE_TOL = 0.010            # m
HAND_TURN_TOL = 3.0              # deg

# =============================================================================
# FILES
# =============================================================================
DATA_SEQ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_seq")
SAVE_IMAGES = True               # colour and depth image before and after every push (about 3 MB per push)
FP_URL = os.environ.get("FP_URL", "http://10.249.69.36:8010")    # FoundationPose server; the key: FP_API_KEY
