"""SeqPhyPush face pushes on the real FR3, at the object pose measured with FoundationPose.

One push is the simulated push of SeqPhyPush (data_collection/episode_plan.py, engines.py):
  * push a face square-on: bearing theta = object yaw + k*90 deg (the side the EE stands on);
    the EE moves along theta + 180 deg
  * lateral offset delta_perp ~ U(-1, 1) cm, faces pushed least often first; the object
    centre must be inside BOX, the area that the camera sees from the capture pose, before the
    push. A push may move it out; such pushes are offered last. The hand may be outside BOX.
  * gripper closed, hand horizontal, contact start from rest, 0.08 m/s for 1.0 s on a straight
    line with the collector's planner and gains (collect_multi_angle_data.py: LinePlan, eqT)
  * the arm posture at contact is franka_ik.solve(), as in the simulation
Different from the simulation:
  * BOX is x 0.35-0.725, y -0.35-0.35 m (first training data: x 0.25-0.55, y -0.20-0.20 m, hand
    included; new data realsetup_*: the same area and rule as here)
  * the push height is FIXED_Z (the simulation: random, 0.098-0.122 m above the table)
  * the simulated arm starts at contact. Here the EE stops STANDOFF before the face and creeps to
    OVERTRAVEL past the measured face, so that it touches in spite of a small pose error. The
    object moves a little in this step (the poke), before the recorded push starts; its length is
    estimated after the push and saved. The new training data have a random poke of 0-25 mm.

    python test_face_push.py --cube 0.15          # or --box X Y Z, standing on its X-Y face
    python test_face_push.py --cube 0.15 --dry_run    # plan and check, never push

First: home, gripper closed, capture pose (asks). Mark the object (SPACE, rectangle, y). Then:
    p plan a push and show it:   y push   n next face   other key: cancel
    g open / close the gripper (before 'p'; all training data are with a CLOSED gripper)
    r new first image    q quit
The image shows the face numbers of the object (face k has its outward normal at yaw + 90 k deg) and
the allowed area of the object centre (yellow). After 'p' the colour of a number tells what is
possible: green = can be pushed, orange = can be pushed, but the object centre leaves the area (it
is offered last, and the sequence ends after it), red = the arm cannot do it, or arm or camera would
come too close to the table. The reasons are printed. No push starts from outside the area.
After 'r' the numbers can sit on other faces.
The arm goes over the object at a safe height, down beside it, pushes, backs off, lifts, returns
to the capture pose, and measures the object again. Every path is checked before the first motion
against the object and the table (points on the surface of the real arm, hand and camera).

Output: face_push_out/<session>/push_<k>.csv (every 10 ms), .json (poses, angle, start), .png
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import sys
import time

import cv2
import matplotlib
import numpy as np
import panda_py
from panda_py import libfranka

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_get_object_pose_foundationpose as FP  # noqa: E402  (also adds fr3_ws to sys.path)
from active_proppush import collect_multi_angle_data as C  # noqa: E402  (controller, line planner)
from active_proppush import episode_plan as EP  # noqa: E402  (the simulator's planner, a copy)
from active_proppush import franka_ik  # noqa: E402

matplotlib.use("Agg")                  # figures go to files; the window is OpenCV's
aruco = FP.aruco

# ==========================================
# 1. CONFIGURATION
# ==========================================
FIXED_Z = 0.09           # m, EE height of the push in the base frame (lower: the camera touches the table)
BOX = EP.Box(xmin=0.35, xmax=0.725, ymin=-0.35, ymax=0.35)     # m, base frame: object centre before a push (camera view)
SPEED = 0.08             # m/s  (simulation: TARGET_VEL)
PUSH_TIME = 1.0          # s    (simulation: 1.0 s; the model reads the first 0.6 s)
WINDOW = 60              # steps of 10 ms that the model reads
TIP = 0.008              # m, closed fingertip in front of the EE point (simulation: contact at half width + 8 mm)

STANDOFF = 0.04          # m, fingertip to measured face when the EE comes down
OVERTRAVEL = 0.005       # m, the creep goes this far past the measured face
CREEP_SPEED = 0.02       # m/s
SETTLE = 1.0             # s, at rest before the push
RETREAT, RETREAT_SPEED = 0.05, 0.05    # m, m/s
SAFE_Z = (0.40, 0.35, 0.30, 0.25, 0.20)    # m, EE height of the way in and out (first that is clear)
MOVE_SPEED, DOWN_SPEED = 0.2, 0.1      # speed factors
SMOOTH = 60              # passes of the smoothing of the joint path up and down

FINGER_OPEN = 0.04       # m, each finger from the middle when the gripper is open (Franka Hand)
GOAL_TOL = 0.02          # rad per joint: a motion that ends closer than this to its goal counts as done
POSE_Z_TOL = 0.02        # m, a pose whose height is wrong by more than this is replaced (see measure())
CLEAR_OBJECT = 0.02      # m, smallest allowed distance of arm / hand / camera to the object
TOP_MARGIN = 0.010       # m, the EE pushes at least this far below the top (the fingertip is +-6.5 mm high)
CAMERA_EXTRA = 0.015     # m, bracket and cable hang this far below the camera housing (on 23 December the
                         # camera touched the table where the housing alone still had about 13 mm)
CLEAR_TABLE = 0.01       # m, and to the table (its height is measured to about 5 mm)
READY_Q = franka_ik.REF_Q


# ==========================================
# 2. COLLISION CHECK (surface points)
# ==========================================
DH = [(0, .333, 0), (0, 0, -np.pi / 2), (0, .316, np.pi / 2), (.0825, 0, np.pi / 2),
      (-.0825, .384, -np.pi / 2), (0, 0, np.pi / 2), (.088, 0, np.pi / 2)]       # a, d, alpha
# arm_surface_points.npz: points on the surface of the FR3 v2 + Franka Hand meshes (MuJoCo Menagerie), at
# most 9 mm apart, in the joint frame of each link; hand and fingers (closed) in the EE frame. Each
# point stands for a small sphere (6 mm). SPHERES: (x, y, z, radius) [m]
_P = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_surface_points.npz"))
# RealSense D435 housing (90 x 25 x 25 mm) around the colour lens, camera axes: 25 mm high (y), and 80 mm
# to both sides (x), because the lens is not in its middle. Bracket and cable: CAMERA_EXTRA.
CAMERA = [(x, y, z, .006) for x in np.linspace(-.08, .08, 17) for y in (-.009, 0.0, .009) for z in (-.02, -.01, 0.0)]
PARTS = ["link2", "link3", "link4", "link5", "link6", "link7", "hand", "fingers", "camera"]
SPHERES = [np.column_stack([_P[k] / 1e4, np.full(len(_P[k]), float(_P["radius"]))]) for k in PARTS[:-1]]
SPHERES.append(np.array(CAMERA))


def link_frames(q):
    """Joint frames 1-7 (4x4 each), base frame (FR3 kinematics, modified DH)."""
    M, out = np.eye(4), []
    for (a, d, al), th in zip(DH, q):
        c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        M = M @ np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -sa * d], [s * sa, c * sa, ca, ca * d], [0, 0, 0, 1]])
        out.append(M)
    return out


class Scene:
    """The object (upright box at centre xy, yaw) on the table. table: its height at the object [m];
    slope: (dz/dx, dz/dy) of the table, see table_plane()."""

    def __init__(self, xy, yaw_deg, size, table, T_cam2ee, opened=False, slope=(0.0, 0.0)):
        self.slope, self.xy0 = np.asarray(slope, float), np.asarray(xy, float)[:2]
        a = np.radians(yaw_deg)
        self.R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        self.size, self.table, self.T_cam2ee = np.asarray(size, float), float(table), T_cam2ee
        self.c = np.array([xy[0], xy[1], table + size[2] / 2])
        self.opened = opened

    def moved(self, d):
        s = Scene(self.c[:2] + d, 0, self.size, self.floor(self.c[:2] + d), self.T_cam2ee, self.opened, self.slope)
        s.R = self.R
        return s

    def floor(self, xy):
        """Height of the table at base-frame points (..., 2) [m]."""
        return self.table + (np.asarray(xy, float)[..., :2] - self.xy0) @ self.slope

    def worst(self, q, fingers=True):
        """(clearance beyond its limit [m], what) of the closest part at joints q; < 0: too close."""
        T = franka_ik.ik_pose(q)
        frames = link_frames(q)[1:] + [T, T, T @ self.T_cam2ee]
        best = (np.inf, "")
        for name, F, s in zip(PARTS, frames, SPHERES):
            if name == "fingers" and self.opened:        # both fingers at both places: covers more than needed
                s = np.vstack([s + [0, FINGER_OPEN, 0, 0], s - [0, FINGER_OPEN, 0, 0]])
            p = s[:, :3] @ F[:3, :3].T + F[:3, 3]
            if name != "link2":                  # link 2 is the shoulder
                extra = CAMERA_EXTRA if name == "camera" else 0.0
                best = min(best, (float((p[:, 2] - s[:, 3] - self.floor(p)).min()) - extra - CLEAR_TABLE, f"{name} - table"))
            if name == "fingers" and not fingers:
                continue
            e = np.abs((p - self.c) @ self.R) - self.size / 2
            sd = np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0)
            best = min(best, (float((sd - s[:, 3]).min()) - CLEAR_OBJECT, f"{name} - object"))
        return best

    def table_gap(self, path):
        """(smallest distance to the table [m], which part) at the joint points of path."""
        best = (np.inf, "")
        for q in path:
            T = franka_ik.ik_pose(q)
            for name, F, s in zip(PARTS[1:], link_frames(q)[2:] + [T, T, T @ self.T_cam2ee], SPHERES[1:]):
                extra = CAMERA_EXTRA if name == "camera" else 0.0
                p = s[:, :3] @ F[:3, :3].T + F[:3, 3]
                best = min(best, (float((p[:, 2] - s[:, 3] - self.floor(p)).min()) - extra, name))
        return best

    def check(self, path, fingers=True):
        """Straight joint motion through path: '' if clear, else what is too close."""
        for a, b in zip(path[:-1], path[1:]):
            n = max(2, int(np.ceil(np.abs(b - a).max() / 0.03)) + 1)
            for s in np.linspace(0, 1, n):
                v, what = self.worst(a + s * (b - a), fingers)
                if v < 0:
                    part, other = what.split(" - ")
                    need = CLEAR_TABLE if other == "table" else CLEAR_OBJECT
                    return (f"{part} would be {1000 * (v + need):.0f} mm from the {other} "
                            f"(at least {1000 * need:.0f} mm needed)")
        return ""


# ==========================================
# 3. PLANNING
# ==========================================
def hand_pose(theta_deg, p):
    """EE pose (4x4) at p: pointing along -u(theta), horizontal, x axis down (x_dir = -1)."""
    z = np.array([*-EP.u_vec(theta_deg), 0.0])
    x = np.array([0.0, 0.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = p
    return T


def straight(q, T, goal, tol=0.003):
    """Joint waypoints [q, ..., q_goal] with the EE on the line from T to goal (within tol) and
    the orientation of T, or None if out of reach."""
    p0 = T[:3, 3].copy()
    for n in (1, 2, 4, 8):
        path, Tk = [np.asarray(q, float)], T.copy()
        for k in range(1, n + 1):
            nxt = p0 + k / n * (goal - p0)
            qk = aruco.follow_line(path[-1], Tk, nxt)
            if qk is None:
                return None
            path.append(qk)
            Tk[:3, 3] = nxt
        mid = [franka_ik.ik_pose((a + b) / 2)[:3, 3] - (p0 + (k + .5) / n * (goal - p0))
               for k, (a, b) in enumerate(zip(path[:-1], path[1:]))]
        if max(np.linalg.norm(m) for m in mid) < tol:
            return path
    return path


def way_between(scene, q_a, q_b):
    """Joint path q_a -> q_b that stays clear: direct, else through the ready pose."""
    for path in ([q_a, q_b], [q_a, READY_Q, q_b]):
        why = scene.check(path)
        if not why:
            return path, ""
    return None, why


def vertical(q, T, z, step=0.005):
    """Joint points every step [m] on the vertical line from EE pose T (joints q) to height z, with
    the orientation of T; None if out of reach. go_through() runs them as one motion without stops.
    The joint path is smoothed (ends fixed), so that no joint changes its speed abruptly at a point;
    the hand leaves the vertical line by a few mm at most."""
    n = max(1, int(np.ceil(abs(z - T[2, 3]) / step)))
    path, Tk = [np.asarray(q, float)], T.copy()
    for h in np.linspace(T[2, 3], z, n + 1)[1:]:
        goal = np.array([T[0, 3], T[1, 3], h])
        qk = aruco.follow_line(path[-1], Tk, goal)
        if qk is None:
            return None
        path.append(qk)
        Tk[:3, 3] = goal
    path = np.array(path)
    for _ in range(SMOOTH):
        path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    return list(path)


def plan_push(cand, scene, q_now):
    """All motions of one candidate push. Returns (plan dict, '') or (None, reason)."""
    th = cand["theta"]
    u, n = np.array([*EP.u_vec(th), 0.0]), np.array([*EP.n_vec(th), 0.0])
    below = scene.table + scene.size[2] - FIXED_Z
    if below < TOP_MARGIN:
        return None, f"the hand would push {1000 * below:.0f} mm below the top (at least {1000 * TOP_MARGIN:.0f} mm needed): object too low"
    half = scene.size[cand["face"] % 2] / 2
    if scene.opened and FINGER_OPEN + 0.012 + abs(cand["lateral"]) + 0.005 > scene.size[(cand["face"] + 1) % 2] / 2:
        return None, "the face is too narrow for the open fingers"
    touch = np.array([scene.c[0], scene.c[1], FIXED_Z]) + (half + TIP) * u + cand["lateral"] * n
    T = hand_pose(th, touch)
    q_touch = franka_ik.solve(T)                 # the simulation's posture
    if q_touch is None:
        return None, "contact pose not reachable"
    above = touch + STANDOFF * u
    back = straight(q_touch, T, above)
    end = straight(q_touch, T, touch - (OVERTRAVEL + SPEED * PUSH_TIME) * u)
    if back is None or end is None:
        return None, "the push line leaves the arm's reach"
    travel = -(OVERTRAVEL + SPEED * PUSH_TIME) * u[:2]
    q_end = end[-1]
    why = scene.check(back[::-1], fingers=False)
    if not why and scene.moved(travel).check([q_end, q_end], fingers=False):
        why = "at the end of the push: " + scene.moved(travel).check([q_end, q_end], fingers=False)
    if why:
        return None, why
    q_pre, T_pre = back[-1], hand_pose(th, above)
    for z in SAFE_Z:
        up = vertical(q_pre, T_pre, z)
        if up is None:
            why = f"no straight way up to z {z:.2f} m"
            continue
        why = scene.check(up)
        if why:
            continue
        way, why = way_between(scene, q_now, up[-1])
        if way is not None:
            return dict(cand=cand, u=u, touch=touch, end=touch - (OVERTRAVEL + SPEED * PUSH_TIME) * u,
                        way=way, down=up[::-1], z_safe=z, q_touch=q_touch, q_end=q_end, gap=scene.table_gap([q_pre, q_touch, q_end])), ""
    return None, why


# ==========================================
# 4. ROBOT
# ==========================================
def move_fingers(gripper, opened):
    """Open or close with move() and check the width. Not grasp(): on 23 December grasp(0) opened the
    fingers when they were already closed. Raises RuntimeError if the fingers are not where they must be."""
    gripper.move(float(gripper.read_once().max_width) if opened else 0.0, 0.1)
    time.sleep(0.5)
    w = float(gripper.read_once().width)
    if (w < 0.06) if opened else (w > 0.003):
        raise RuntimeError(f"the gripper is not {'open' if opened else 'closed'} (width {1000 * w:.1f} mm)")
    print(f"Gripper {'open' if opened else 'closed'}: width {1000 * w:.1f} mm")


def go(panda, path, speed, what):
    """Joint motions through path. panda_py returns False above 0.01 rad of final error, which
    joint friction alone can cause: accept up to GOAL_TOL, else try once more, slower."""
    for q in path[1:]:
        for factor in (speed, speed / 2):
            if panda.move_to_joint_position(q, speed_factor=factor):
                break
            e = np.abs(np.asarray(panda.get_state().q, float) - q)
            print(f"  {what}: joint {e.argmax() + 1} ends {e.max():.4f} rad from the goal"
                  + (" (accepted)" if e.max() <= GOAL_TOL else ""))
            if e.max() <= GOAL_TOL:
                break
        else:
            raise RuntimeError(f"the robot did not complete: {what}")


def go_through(panda, path, speed, what):
    """One motion through all points of path, without stops. The points must lie close together."""
    if not panda.move_to_joint_position([np.asarray(q, float) for q in path[1:]], speed_factor=speed):
        e = np.abs(np.asarray(panda.get_state().q, float) - path[-1])
        if e.max() > GOAL_TOL:
            raise RuntimeError(f"the robot did not complete: {what} (joint {e.argmax() + 1} is {e.max():.3f} rad off)")


def drive_line(panda, model, along, speed, seconds, on_step=None):
    """The collector's push controller on a straight level line from where the arm is."""
    plan = C.LinePlan(model, panda.get_state(), along, speed, int(round(seconds / C.DT)) + 10)
    return C.run_plan_phase(panda, model, plan, seconds, on_step=on_step)


class Tee:
    """One on_step callback that calls several (those that are not None)."""

    def __init__(self, *steps):
        self.steps, self._ctrl = [s for s in steps if s is not None], None

    @property
    def ctrl(self):
        return self._ctrl

    @ctrl.setter
    def ctrl(self, c):                           # set by the control loop: the controller, for its joint target
        self._ctrl = c
        for s in self.steps:
            if hasattr(s, "ctrl"):
                s.ctrl = c

    def __call__(self, state, J):
        for s in self.steps:
            s(state, J)


def way_up(q, T, plan, scene):
    """Joint points from the present hand pose T (joints q, beside the object) up to z_safe. Straight up; if the
    arm cannot do that here (joint limits near the end of some pushes), back along the push line, away from
    the object, to the place where the hand came down, and up the same way. Raises if both are not possible.
    scene: with the object where it is now."""
    up = vertical(q, T, plan["z_safe"])
    if up is not None and not scene.check(up, fingers=False):      # the fingers may still be near the face
        return up
    along = float((plan["touch"] + STANDOFF * plan["u"] - T[:3, 3]) @ plan["u"])
    if along > 0:
        back = straight(q, T, T[:3, 3] + along * plan["u"])
        if back is not None:
            path = [np.asarray(q, float)]
            for a, b in zip(back[:-1], back[1:]):                      # close points: one motion without stops
                path += [a + s * (b - a) for s in np.linspace(0, 1, 6)[1:]]
            path += list(plan["down"][::-1])
            why = scene.check(path, fingers=False)
            if not why:
                print("  no straight way up here: back to the start of the push, then up")
                return path
            raise RuntimeError(f"no clear way up from here ({why}); the arm stays where it is")
    raise RuntimeError("no way up from here; the arm stays where it is")


def execute(panda, model, plan, scene, q_home, on_recorded, log=None):
    """The whole push. on_recorded(record, T_start, T_end) saves the data as soon as the hand has
    backed off. Returns the farthest hand pose. Raises if a motion fails.
    log: function (phase name: creep, rest, push, retreat) -> on_step callback that gets every robot
    state of that phase (collect_seq_push.py); None: only the push is recorded."""
    log = log or (lambda phase: None)
    print(f"1/6 over the object (EE z {plan['z_safe']:.2f} m)")
    go(panda, plan["way"], MOVE_SPEED, "way over the object")
    print("2/6 down beside the object")
    go_through(panda, plan["down"], DOWN_SPEED, "way down")
    time.sleep(0.5)
    along = -plan["u"]
    # from where the hand really is, plus the distance by which the arm lags behind its target
    gap = float((plan["touch"] - np.asarray(panda.get_pose())[:3, 3]) @ along)
    way = gap + OVERTRAVEL + CREEP_SPEED * float(np.max(C.CTRL_LAG_T))
    print(f"3/6 creep to the face ({1000 * way:.0f} mm at {1000 * CREEP_SPEED:.0f} mm/s)")
    if not 0 < way < STANDOFF + OVERTRAVEL + 0.02:
        raise RuntimeError(f"the hand is {1000 * gap:.0f} mm from the face, expected {1000 * STANDOFF:.0f} mm")
    drive_line(panda, model, along, CREEP_SPEED, way / CREEP_SPEED, on_step=log("creep"))
    resting = log("rest")
    if resting is None:
        time.sleep(SETTLE)
    else:
        for _ in range(int(round(SETTLE / C.DT))):
            state = panda.get_state()
            resting(state, C.jacobian(model, state))
            time.sleep(C.DT)

    T0 = np.asarray(panda.get_pose())
    print(f"  fingertip {1000 * float((T0[:3, 3] - plan['touch']) @ along):+.1f} mm past the measured face")
    R, pitch = C.level_frame(T0[:3, :3])
    logger = C.PushLogger(model, R, C.push_direction(R))
    print(f"4/6 PUSH: {SPEED} m/s for {PUSH_TIME} s from X {T0[0, 3]:.4f}, Y {T0[1, 3]:.4f}, Z {T0[2, 3]:.4f} m "
          f"(hand pitch {pitch:+.2f} deg)")
    worst = drive_line(panda, model, R[:, 2], SPEED, PUSH_TIME, on_step=Tee(logger, log("push")))
    if worst > C.DT:
        print(f"  WARNING: slowest control step {1000 * worst:.1f} ms (> 10 ms)")
    T1 = np.asarray(panda.get_pose())
    print("5/6 back off and lift")
    over = [0.0]                                 # how far the hand still goes on after the recorded push

    def watch(state, _):
        ee = np.asarray(state.O_T_EE, float).reshape(4, 4, order="F")[:3, 3]
        over[0] = max(over[0], float((ee - T1[:3, 3]) @ along))

    C.run_velocity_phase(panda, model, C.local_twist_command(R, -RETREAT_SPEED), RETREAT / RETREAT_SPEED, on_step=Tee(watch, log("retreat")))
    print(f"  after the recorded push the hand went {1000 * over[0]:.1f} mm further before it moved back")
    on_recorded(logger.rec, T0, T1)

    T1 = T1.copy()
    T1[:3, 3] += over[0] * along                 # the farthest point: where the object was left
    after = scene.moved(T1[:2, 3] - np.asarray(plan["touch"][:2]))
    q, T = np.asarray(panda.get_state().q, float), np.asarray(panda.get_pose())
    up = way_up(q, T, plan, after)
    go_through(panda, up, DOWN_SPEED, "lift")
    way, why = way_between(after, up[-1], q_home)
    if way is None:
        raise RuntimeError(f"way back to the capture pose is not clear ({why}); the arm stays above the object")
    print("6/6 back to the capture pose")
    go(panda, way, MOVE_SPEED, "way back")
    time.sleep(0.5)
    return T1


# ==========================================
# 5. OUTPUT
# ==========================================
def save_meta(out, k, meta):
    with open(os.path.join(out, f"push_{k:02d}.json"), "w") as f:
        json.dump(meta, f, indent=1)


def save_push(out, k, rec, meta):
    v = np.array(rec.vel)[:, C.PUSH_AXIS_IDX]
    a = np.array(rec.acc)[:, C.PUSH_AXIS_IDX]
    T, s0 = np.array(rec.T), C.CONTACT_WINDOW_OFFSET
    base = os.path.join(out, f"push_{k:02d}")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "t_s", "in_window", "v_local_z", "a_local_z", "ee_x", "ee_y", "ee_z",
                    *[f"q{j}" for j in range(7)], *[f"qd{j}" for j in range(7)]])
        for i in range(len(v)):
            w.writerow([i, f"{i * C.DT:.2f}", int(s0 <= i < s0 + WINDOW), f"{v[i]:.6f}", f"{a[i]:.5f}",
                        *(f"{x:.6f}" for x in (*T[i, :3, 3], *rec.q[i], *rec.qd[i]))])
    save_meta(out, k, meta)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    ax.axvspan(s0, s0 + WINDOW, color="0.9", label="60 steps for the model")
    ax.plot(v, "C0", label="EE velocity along the push")
    ax.axhline(SPEED, color="k", ls=":", lw=1, label="command")
    ax.set(xlabel="step (10 ms)", ylabel="m/s", title=f"push {k}: alpha {meta['alpha_deg']:.1f} deg")
    ax.legend(fontsize=8)
    fig.savefig(base + ".png", dpi=120)
    plt.close(fig)
    if len(v) < s0 + WINDOW:
        print(f"  WARNING: only {len(v)} steps recorded, fewer than the {WINDOW} of the model")
    print(f"  mean velocity in the 60 steps {v[s0:s0 + WINDOW].mean():.4f} m/s, last {v[-1]:.4f} m/s\n  -> {base}.csv, .json, .png")


def pixels(tracker, res, points):
    """(N,2) image positions of base-frame points; NaN behind the camera."""
    T = np.linalg.inv(res["T_cam2base"])
    c = (np.asarray(points, float) @ T[:3, :3].T + T[:3, 3]) @ tracker.cam.K.T
    with np.errstate(all="ignore"):
        return np.where(c[:, 2:] > 0.05, np.clip(c[:, :2] / c[:, 2:], -5000, 5000), np.nan)


COLOURS = dict(ok=(0, 200, 0), area=(0, 150, 255), arm=(0, 0, 255), unknown=(230, 230, 230))     # BGR


def draw_faces(view, tracker, res, c, yaw, status=None):
    """The allowed area of the object centre (yellow, on the table) and the number of each side face
    on the top face, next to its edge. status: {face: ok | area | arm}."""
    size = tracker.bounds[1] - tracker.bounds[0]
    if not np.isfinite(tracker.table):
        return
    corners = [(BOX.xmin, BOX.ymin), (BOX.xmax, BOX.ymin), (BOX.xmax, BOX.ymax), (BOX.xmin, BOX.ymax)]
    edge = [np.array(p) + t * (np.array(q) - p) for p, q in zip(corners, corners[1:] + corners[:1])
            for t in np.linspace(0, 1, 9)[:-1]]
    uv = pixels(tracker, res, [(*p, tracker.table) for p in edge])
    for p, q in zip(uv, np.roll(uv, -1, 0)):
        if np.isfinite([p, q]).all():
            cv2.line(view, tuple(int(i) for i in p), tuple(int(i) for i in q), (0, 210, 255), 2)
    top = tracker.table + size[2]
    at = [np.asarray(c[:2]) + 0.68 * size[k % 2] / 2 * EP.u_vec(yaw + 90 * k) for k in range(4)]
    for k, p in enumerate(pixels(tracker, res, [(*q, top) for q in at])):
        if not np.isfinite(p).all():
            continue
        x = int(np.clip(p[0], 22, view.shape[1] - 22))      # a face outside the image: number at the border
        y = int(np.clip(p[1], 22, view.shape[0] - 22))
        cv2.circle(view, (x, y), 19, (0, 0, 0), -1)
        cv2.circle(view, (x, y), 17, COLOURS[(status or {}).get(k, "unknown")], -1)
        cv2.putText(view, str(k), (x - 9, y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)


def object_view(tracker, res):
    """The camera image with the object's box and axes, without text."""
    img = FP.draw_pose(res["rgb"], res["T_obj2cam"], tracker.cam.K, tracker.bounds)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def with_text(view, lines):
    """Text in a bar above the image, so that it hides nothing."""
    bar = np.zeros((14 + 28 * len(lines), view.shape[1], 3), np.uint8)
    FP.put(bar, lines)
    return np.vstack([bar, view])


def show_plan(tracker, res, c, yaw, status, plan, lines):
    """The measured object, face numbers, the push as an arrow (contact point -> end) and text."""
    view = object_view(tracker, res)
    draw_faces(view, tracker, res, c, yaw, status)
    if plan is not None:
        uv = pixels(tracker, res, [plan["touch"] + STANDOFF * plan["u"], plan["end"]])
        if np.isfinite(uv).all():
            cv2.arrowedLine(view, *(tuple(int(i) for i in p) for p in uv), (0, 0, 255), 5, tipLength=0.2)
    lines = [*lines, "face numbers: green = possible, orange = possible, but leaves the area, red = arm or camera cannot do it"]
    cv2.imshow(FP.WINDOW, with_text(view, lines))


# ==========================================
# 6. ONE PUSH, AND THE MAIN LOOP
# ==========================================
def fit_box(tracker, res, mask, levels, near_xy, yaw_near):
    """The upright box (object size) whose outline in the image covers mask best. levels: base z [m]
    of the lower and upper end of the part that mask shows. The part outside the image is left out.
    Returns (overlap = intersection / union, share of the outline in the image, xy, yaw [deg])."""
    size = tracker.bounds[1] - tracker.bounds[0]
    K, T = tracker.cam.K, res["T_cam2base"]
    v, u = np.nonzero(mask)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) @ T[:3, :3].T
    middle = (T[:2, 3] + ray[:, :2] * ((max(levels) - T[2, 3]) / ray[:, 2])[:, None]).mean(0)
    half = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size[:2] / 2

    def overlap(q):
        c, s = np.cos(q[2]), np.sin(q[2])
        xy = half @ np.array([[c, s], [-s, c]]) + q[:2]
        uv = pixels(tracker, res, np.vstack([np.column_stack([xy, [z] * 4]) for z in levels]))
        if not np.isfinite(uv).all():
            return 0.0, 0.0
        uv = cv2.convexHull(uv.astype(np.float32))[:, 0]
        poly = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(poly, np.round(uv * 16).astype(np.int32), 1, shift=4)
        both, inside = cv2.countNonZero(poly & mask), cv2.countNonZero(poly)
        return both / max(1, inside + len(u) - both), inside / max(1.0, cv2.contourArea(uv))

    best = (-1.0, None)
    for xy in (near_xy, middle):
        for turn in (0, 30, -30):                # direct search from several first guesses
            q, step = np.array([*xy, np.radians(yaw_near + turn)]), np.array([0.02, 0.02, np.radians(8)])
            f = overlap(q)[0]
            while step[0] > 2e-4:
                moved = False
                for i in range(3):
                    for sign in (1, -1):
                        t = q.copy()
                        t[i] += sign * step[i]
                        ft = overlap(t)[0]
                        if ft > f:
                            q, f, moved = t, ft, True
                if not moved:
                    step /= 2
            if f > best[0]:
                best = (f, q)
    f, q = best
    period = 90 if abs(size[0] - size[1]) < 1e-3 else 180
    yaw = yaw_near + (np.degrees(q[2]) - yaw_near + period / 2) % period - period / 2
    return f, overlap(q)[1], q[:2], float(yaw)


def depth_pose(tracker, res, near_xy, yaw_near):
    """Centre (x, y) [m] and yaw [deg] of a box from the depth image alone, and a text about it.
    First with the pixels at the height of the top face; if the depth there is not good enough, with
    the outline of everything that stands above the table. (None, None, text) if neither fits
    (overlap below 0.85, or less than 40 % in the image)."""
    size = tracker.bounds[1] - tracker.bounds[0]
    top, low = tracker.table + size[2], tracker.table + tracker.a.min_height
    z = np.nan_to_num(FP.heights(res["depth"] * tracker.cam.depth_scale, tracker.cam.K, res["T_cam2base"]), nan=-9.0)
    near = pixels(tracker, res, [(*near_xy, top)])[0]
    said = []
    for what, m, levels in (("top face", np.abs(z - top) < 0.015, [top]), ("outline", z > low, [low, top])):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9)))
        n, label, stats, _ = cv2.connectedComponentsWithStats(m)
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 2000]
        if not big or not np.isfinite(near).all():
            said.append(f"{what}: no pixels")
            continue
        part = min(big, key=lambda i: np.linalg.norm(np.argwhere(label == i).mean(0)[::-1] - near))
        hull = cv2.convexHull(np.argwhere(label == part)[:, ::-1].astype(np.int32))       # closes holes
        m = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        f, seen, xy, yaw = fit_box(tracker, res, m, levels, np.asarray(near_xy, float), yaw_near)
        said.append(f"{what}: overlap {f:.2f}, {100 * min(seen, 1):.0f} % in the image")
        if f >= 0.85 and seen >= 0.4:
            return xy, yaw, said[-1]
    return None, None, "; ".join(said)


def save_check(tracker, res, out):
    """Images and numbers of a measurement, to look at later."""
    if out is None or not os.path.isdir(out):
        return
    base = os.path.join(out, "pose_check_" + datetime.datetime.now().strftime("%H%M%S"))
    cv2.imwrite(base + "_color.png", res["bgr"])
    cv2.imwrite(base + "_depth.png", res["depth"])
    cv2.imwrite(base + "_pose.png", object_view(tracker, res))
    with open(base + ".json", "w") as f:
        json.dump(dict(K=tracker.cam.K.tolist(), depth_scale=tracker.cam.depth_scale, table_z=tracker.table,
                       size=(tracker.bounds[1] - tracker.bounds[0]).tolist(), T_cam2base=np.asarray(res["T_cam2base"]).tolist(),
                       T_obj2base=np.asarray(res["T_obj2base"]).tolist()), f, indent=1)
    print(f"  images saved: {base}_*.png")


def table_plane(tracker, res, xy):
    """The table around the object from one depth image: (height at xy [m], (dz/dx, dz/dy)), or None.
    The table is not level in the base frame (about 1.4 deg along y), so one height for all places would
    be wrong by some mm. Least squares on the pixels near the known height, outliers removed."""
    K, T, step = tracker.cam.K, res["T_cam2base"], 6
    d = res["depth"][::step, ::step].astype(float) * tracker.cam.depth_scale
    v, u = np.nonzero(d > 0)
    d = d[v, u]
    p = np.stack([(u * step - K[0, 2]) / K[0, 0] * d, (v * step - K[1, 2]) / K[1, 1] * d, d], 1) @ T[:3, :3].T + T[:3, 3]
    p = p[np.abs(p[:, 2] - tracker.table) < 0.025]
    A = np.column_stack([np.ones(len(p)), p[:, 0] - xy[0], p[:, 1] - xy[1]])
    keep = np.ones(len(p), bool)
    for tol in (0.012, 0.008, 0.006):
        if keep.sum() < 2000:
            return None
        f = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)[0]
        keep = np.abs(A @ f - p[:, 2]) < tol
    if keep.sum() < 2000 or keep.mean() < 0.5 or np.hypot(*f[1:]) > np.tan(np.radians(4)):
        return None
    return float(f[0]), f[1:]


def seen_height(tracker, res, xy):
    """Height of the object's top above the table in the depth image [m], or None: the 95 % point of the
    pixels over its footprint (at a box without a lid the walls count, not the floor)."""
    K, T = tracker.cam.K, res["T_cam2base"]
    d = res["depth"][::2, ::2].astype(float) * tracker.cam.depth_scale
    v, u = np.nonzero(d > 0)
    d = d[v, u]
    p = np.stack([(u * 2 - K[0, 2]) / K[0, 0] * d, (v * 2 - K[1, 2]) / K[1, 1] * d, d], 1) @ T[:3, :3].T + T[:3, 3]
    r = 0.55 * float(min((tracker.bounds[1] - tracker.bounds[0])[:2]))
    h = p[np.hypot(p[:, 0] - xy[0], p[:, 1] - xy[1]) < r, 2] - tracker.table
    h = h[h > tracker.a.min_height]
    return float(np.percentile(h, 95)) if len(h) > 300 else None


def measure(tracker, out=None):
    """tracker.sample(), compared with the depth image. FoundationPose can lock on a pose that looks
    right in the image but lies at the wrong height, or is tilted; then the depth image gives X, Y
    and yaw. If that does not work either, FoundationPose's X, Y are used with a warning: the push
    height does not depend on them (FIXED_Z). Adds: z_error_m, depth_xy, source."""
    m = tracker.sample()
    size = tracker.bounds[1] - tracker.bounds[0]
    plane = table_plane(tracker, m["last"], m["position"][:2]) if np.isfinite(tracker.table) else None
    m["table_slope"] = (0.0, 0.0)
    if plane is None:
        print(f"  table: no plane found in the depth image, using one height, z {tracker.table:.3f} m. Watch the camera.")
    else:
        tracker.table, m["table_slope"] = plane
        print(f"  table at the object: z {1000 * plane[0]:+.1f} mm, slope {np.degrees(np.arctan(plane[1][0])):+.2f} deg along X, "
              f"{np.degrees(np.arctan(plane[1][1])):+.2f} deg along Y")
    z = tracker.table + size[2] / 2
    m.update(z_error_m=float(m["position"][2] - z), depth_xy=None, source="foundationpose")
    if not np.isfinite(z):
        return m
    xy, yaw, text = depth_pose(tracker, m["last"], m["position"][:2], m["yaw_deg"])
    wrong = abs(m["z_error_m"]) > POSE_Z_TOL or m["tilt_deg"] > FP.MAX_TILT
    if xy is not None:
        m["depth_xy"] = xy.tolist()
        e = 1000 * (m["position"][:2] - xy)
        print(f"  depth image ({text}): FoundationPose differs by X {e[0]:+.1f}, Y {e[1]:+.1f} mm, yaw {m['yaw_deg'] - yaw:+.1f} deg")
    else:
        print(f"  depth image: no fit ({text})")
    if wrong or xy is None:
        save_check(tracker, m["last"], out)
    if not wrong:
        return m
    print(f"  FoundationPose is wrong: {1000 * m['z_error_m']:+.0f} mm in height, tilt {m['tilt_deg']:.0f} deg.")
    if xy is not None:
        m.update(yaw_deg=yaw, tilt_deg=0.0, source="depth")
        print(f"  Using the depth image: X {xy[0]:.4f}, Y {xy[1]:.4f} m, yaw {yaw:.1f} deg")
    else:
        xy = m["position"][:2]
        m["source"] = "foundationpose, wrong height"
        print("  Using its X, Y and yaw. CHECK in the image that the green box fits the object before you press 'y'.")
    a = np.radians(m["yaw_deg"])
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T[:3, 3] = [*xy, z]
    m.update(position=T[:3, 3].copy(),
             last=dict(m["last"], T_obj2base=T, T_obj2cam=np.linalg.inv(m["last"]["T_cam2base"]) @ T))
    tracker.last = T
    return m


def push_once(tracker, panda, model, rng, counts, k, out, dry_run, opened=False):
    """Key 'p'. Returns the tracker result to go on with (None: mark the object again) and
    True if the robot pushed."""
    print(f"\n=== push {k}: measuring the object ...")
    m = measure(tracker, out)
    res, c, yaw = m["last"], m["position"], m["yaw_deg"]
    size = tracker.bounds[1] - tracker.bounds[0]
    print(f"Object X {c[0]:.4f}, Y {c[1]:.4f}, Z {c[2]:.4f} m, yaw {yaw:.1f} deg, tilt {m['tilt_deg']:.1f} deg, "
          f"spread {m['std_mm'].max():.1f} mm")
    if m["std_mm"].max() > 1000 * FP.MAX_SPREAD or m["tilt_deg"] > FP.MAX_TILT:
        print("No push: the pose is not good enough. Press 'r' and mark the object again.")
        return res, False
    if not np.isfinite(tracker.table):
        print("No push: the table height is not known. Press 'r' and mark the object again.")
        return res, False
    print(f"Push height FIXED_Z {FIXED_Z:.3f} m = {FIXED_Z - tracker.table:.3f} m above the table at the object "
          f"(z {tracker.table:.3f} m), {1000 * (tracker.table + size[2] - FIXED_Z):.0f} mm below the top; object centre {size[2] / 2:.3f} m, simulation 0.098-0.122 m")

    if not BOX.contains(c[:2]):
        print(f"No push: the object centre X {c[0]:.3f}, Y {c[1]:.3f} m is outside the area x {BOX.xmin}-{BOX.xmax}, "
              f"y {BOX.ymin}-{BOX.ymax} m. Move the object by hand, then press 'r'.")
        show_plan(tracker, res, c, yaw, {k: "area" for k in range(4)}, None,
                  ["NO PUSH: the object centre is outside the yellow area. Move it by hand.", "any key: go on"])
        cv2.waitKey(0)
        return res, False
    cfg = EP.PlanConfig(box=BOX, box_for="object_start", obj_half=(size[0] / 2, size[1] / 2), travel=SPEED * PUSH_TIME)
    cands, n_faces = EP.plan_candidates(c[:2], yaw, cfg, rng, counts, dz=0.0, poke=OVERTRAVEL)
    scene = Scene(c[:2], yaw, size, tracker.table, tracker.T_cam2ee, opened, m["table_slope"])
    q_home = np.asarray(panda.get_state().q, float)
    status, plans = {}, []
    for cand in cands:
        plan, why = plan_push(cand, scene, q_home)
        status[cand["face"]] = "arm" if plan is None else "area" if cand["leaves"] else "ok"
        if plan is None:
            print(f"  face {cand['face']}, alpha {cand['theta']:.1f} deg: not possible, {why}")
        else:
            plans.append((cand, plan))
    offered = len(plans)
    for cand, plan in plans:
        name = f"face {cand['face']}, alpha {cand['theta']:.1f} deg"
        d, p = -plan["u"], plan["touch"]
        turn = np.degrees(np.abs(np.diff(plan["way"] + plan["down"][1:], axis=0)).max())
        print(f"  {name}: contact X {p[0]:.4f}, Y {p[1]:.4f}, Z {p[2]:.4f} m, lateral {1000 * cand['lateral']:+.1f} mm, "
              f"moves along ({d[0]:+.2f}, {d[1]:+.2f}); largest joint change {turn:.0f} deg")
        print(f"    closest to the table: {plan['gap'][1]}, {1000 * plan['gap'][0]:.0f} mm"
              + (" (with bracket and cable)" if plan["gap"][1] == "camera" else ""))
        if cand["leaves"]:
            print("    note: this push moves the object centre out of the area; the sequence ends after it")
        if dry_run:
            show_plan(tracker, res, c, yaw, status, plan, [f"DRY RUN  {name}", "any key: next face"])
            cv2.waitKey(0)
            continue
        print(">>> THE ROBOT WILL MOVE AND PUSH. In the image window: y = push, n = next face, other = cancel.")
        show_plan(tracker, res, c, yaw, status, plan, [f"PUSH {k}: {name}, gripper {'OPEN' if opened else 'closed'}, along ({d[0]:+.2f}, {d[1]:+.2f})",
                                       "y: push   n: next face   other key: cancel"])
        key = cv2.waitKey(0) & 0xFF
        if key == ord("n"):
            continue
        if key != ord("y"):
            print("Cancelled.")
            return res, False
        meta = dict(gripper="opened" if opened else "closed", pose_source_before=m["source"], z_error_before_m=m["z_error_m"], object_before_depth_xy=m["depth_xy"])

        def on_recorded(rec, T0, T1):
            meta.update(push=k, alpha_deg=cand["theta"], face=cand["face"], lateral_m=cand["lateral"],
                        p_start=T0[:3, 3].tolist(), p_end=T1[:3, 3].tolist(), fixed_z=FIXED_Z,
                        table_z=tracker.table, table_slope=[float(v) for v in m["table_slope"]], object_size=size.tolist(), open_top=tracker.a.open_top, object_before=c.tolist(),
                        yaw_before_deg=yaw, speed=SPEED, push_time=PUSH_TIME, dt=C.DT,
                        leaves_area=bool(cand["leaves"]), camera_extra=CAMERA_EXTRA,
                        window_offset=C.CONTACT_WINDOW_OFFSET, stiffness=C.CTRL_STIFFNESS.tolist(),
                        damping=C.CTRL_DAMPING.tolist(), calibration=aruco.LOADED_T_CAM2EE)
            save_push(out, k, rec, meta)

        T1 = execute(panda, model, plan, scene, q_home, on_recorded)
        counts[cand["face"]] += 1
        # where the object must be now: it moved with the fingertip
        shift = float((T1[:3, 3] - p) @ d)
        tracker.last = tracker.last.copy()
        tracker.last[:3, 3] += shift * d
        for _ in range(30):
            tracker.cam.pipeline.wait_for_frames()
        res = tracker.register_again()
        if res is not None:
            m2 = measure(tracker, out)
            res, mv = m2["last"], m2["position"] - c
            dyaw = (m2["yaw_deg"] - yaw + 45) % 90 - 45
            # what the object moved more than the hand did in the push = the poke before the push
            hand = float((T1[:3, 3] - np.asarray(meta["p_start"])) @ d)
            poke = float(mv[:2] @ d[:2]) - hand
            meta.update(object_after=m2["position"].tolist(), p_farthest=T1[:3, 3].tolist(), yaw_after_deg=m2["yaw_deg"], poke_estimate_m=poke,
                        z_error_after_m=m2["z_error_m"], object_after_depth_xy=m2["depth_xy"], pose_source_after=m2["source"])
            print(f"Poke before the push: about {1000 * poke:.1f} mm (object {1000 * mv[:2] @ d[:2]:.1f} mm - hand {1000 * hand:.1f} mm)")
            print(f"Object moved {1000 * mv[:2] @ d[:2]:.1f} mm along the push (fingertip past the measured face: "
                  f"{1000 * shift:.1f} mm), {1000 * mv[:2] @ np.array([-d[1], d[0]]):+.1f} mm sideways, turned {dyaw:+.1f} deg")
            save_meta(out, k, meta)
        if res is None:
            print("The object was not found again. Mark it, or press 'q'.")
        return res, True
    if offered:
        print(f"No more faces ({offered} possible).")
    else:
        print("No push possible from here (reasons above). Move or turn the object by hand, then press 'r'.")
        show_plan(tracker, res, c, yaw, status, None, ["NO PUSH POSSIBLE. Reasons: see the terminal.", "any key: go on"])
        cv2.waitKey(0)
    return res, False


def main(argv=None):
    ap = FP.make_parser(__doc__)
    ap.add_argument("--dry_run", action="store_true", help="goes to the capture pose, plans, never pushes")
    ap.add_argument("--seed", type=int, default=0, help="random lateral offsets and face order")
    ap.add_argument("--out", default=os.path.join(aruco.TEST_DIR, "face_push_out"))
    a = ap.parse_args(argv)
    if not (a.cube or a.box):
        raise SystemExit("test_face_push.py needs --cube or --box")
    if C.PUSH_TARGET_PATH != "line":
        raise SystemExit("consts.PUSH_TARGET_PATH must be 'line', as in the simulation")
    print(f"Joint gains: K {C.CTRL_STIFFNESS.tolist()}, D {C.CTRL_DAMPING.tolist()}")
    client = FP.connect_server(a)
    T_cam2ee = aruco.load_calibration(aruco.LOADED_T_CAM2EE)
    print(f"Connecting to Robot ({aruco.HOSTNAME})...")
    panda = panda_py.Panda(aruco.HOSTNAME)
    input(">>> THE ROBOT WILL MOVE home, close the gripper, and go to the capture pose. Enter = go, Ctrl-C = stop: ")
    if not aruco.go_home(panda):
        return
    gripper, opened = libfranka.Gripper(aruco.HOSTNAME), False
    move_fingers(gripper, False)
    if not aruco.move_to_capture_pose(panda, aruco.X_OFFSET, aruco.Z_OFFSET):
        return
    time.sleep(0.5)
    model = panda.get_model()
    out = os.path.join(a.out, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    if not a.dry_run:
        os.makedirs(out, exist_ok=True)

    camera, tracker = FP.Camera(), None
    rng, counts, k = np.random.default_rng(a.seed), [0] * 4, 1
    try:
        tracker = FP.ObjectPose(a, client, camera, panda, T_cam2ee)
        res = tracker.register()
        while res is not None:
            view = object_view(tracker, res)
            p, yaw, _ = FP.describe(res["T_obj2base"], tracker.bounds.mean(0))
            draw_faces(view, tracker, res, p, yaw)
            cv2.imshow(FP.WINDOW, with_text(view, [f"object X {p[0]:.3f}  Y {p[1]:.3f} m  yaw {yaw:.1f} deg   next push: {k}   gripper: {'OPEN' if opened else 'closed'}",
                                                   "p: plan a push   g: open / close the gripper   r: new first image   q: quit"]))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            try:
                if key == ord("r"):
                    counts = [0] * 4
                    res = tracker.register()
                elif key == ord("g"):
                    opened = not opened
                    move_fingers(gripper, opened)
                    print(f"Gripper {'OPEN. The training data are with a closed gripper only' if opened else 'closed'}.")
                    res = tracker.track()
                elif key == ord("p"):
                    res, pushed = push_once(tracker, panda, model, rng, counts, k, out, a.dry_run, opened)
                    k += pushed
                    res = res or tracker.register()
                else:
                    res = tracker.track()
            except FP.PoseError as e:
                print(f"FoundationPose failed: {e}\nTake a new first image.")
                res = tracker.register()
    except KeyboardInterrupt:
        print("\nStopped. The arm stays where it is.")
    except RuntimeError as e:
        print(f"\nSTOPPED: {e}\nThe arm stays where it is. Move it away by hand (guiding mode) before you start again.")
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        if tracker is not None and tracker.info is not None:
            try:
                client.remove_object(FP.NAME)
            except FP.PoseError:
                pass


if __name__ == "__main__":
    main()
