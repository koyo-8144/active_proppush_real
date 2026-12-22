"""SeqPhyPush face pushes on the real FR3, at the object pose measured with FoundationPose.

One push is the simulated push of SeqPhyPush (data_collection/episode_plan.py, engines.py):
  * push a face square-on: bearing theta = object yaw + k*90 deg (the side the EE stands on);
    the EE moves along theta + 180 deg
  * lateral offset delta_perp ~ U(-1, 1) cm, faces pushed least often first, and EE start,
    EE end and object end inside BOX (here larger than the simulation's box B)
  * gripper closed, hand horizontal, contact start from rest, 0.08 m/s for 1.0 s on a straight
    line with the collector's planner and gains (collect_multi_angle_data.py: LinePlan, eqT)
  * the arm posture at contact is franka_ik.solve(), as in the simulation
Different from the simulation:
  * BOX is x 0.35-0.725, y -0.35-0.35 m (the simulation and the training data: x 0.25-0.55,
    y -0.20-0.20 m)
  * the push height is FIXED_Z (the simulation: centre of mass +- 2 cm)
  * the simulated arm starts at contact. Here the EE stops STANDOFF before the face and creeps to
    OVERTRAVEL past the measured face, so that it touches in spite of a small pose error. The
    object can move by up to about 1 cm in this step, before the recorded push starts.

    python test_face_push.py --cube 0.15          # or --box X Y Z, standing on its X-Y face
    python test_face_push.py --cube 0.15 --dry_run    # plan and check, never push

First: home, gripper closed, capture pose (asks). Mark the object (SPACE, rectangle, y). Then:
    p plan a push and show it:   y push   n next face   other key: cancel
    r new first image    q quit
The arm goes over the object at a safe height, down beside it, pushes, backs off, lifts, returns
to the capture pose, and measures the object again. Every path is checked before the first motion
against the object and the table (arm, hand and camera covered with spheres).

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
import episode_plan as EP  # noqa: E402  (the simulator's planner, a copy)
import test_get_object_pose_foundationpose as FP  # noqa: E402
from active_proppush import collect_multi_angle_data as C  # noqa: E402  (controller, line planner)
from active_proppush import franka_ik  # noqa: E402

matplotlib.use("Agg")                  # figures go to files; the window is OpenCV's
aruco = FP.aruco

# ==========================================
# 1. CONFIGURATION
# ==========================================
FIXED_Z = 0.09           # m, EE height of the push in the base frame (cube)
BOX = EP.Box(xmin=0.35, xmax=0.725, ymin=-0.35, ymax=0.35)     # m, base frame: EE start, EE end, object end
SIM_BOX = EP.Box()       # the box of the training data (x 0.25-0.55, y -0.20-0.20 m)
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

CLEAR_OBJECT = 0.02      # m, smallest allowed distance of arm / hand / camera to the object
CLEAR_TABLE = 0.01       # m, and to the table
READY_Q = franka_ik.REF_Q


# ==========================================
# 2. COLLISION CHECK (spheres)
# ==========================================
DH = [(0, .333, 0), (0, 0, -np.pi / 2), (0, .316, np.pi / 2), (.0825, 0, np.pi / 2),
      (-.0825, .384, -np.pi / 2), (0, 0, np.pi / 2), (.088, 0, np.pi / 2)]       # a, d, alpha
# (x, y, z, radius) [m] in the joint frame of each link; hand and fingers (closed) in the EE frame.
# Fitted so that they cover every vertex of the FR3 v2 + Franka Hand meshes (MuJoCo Menagerie).
PART_SPHERES = {
    "link2": [(0.025, -0.081, 0.017, 0.062), (0, -0.155, 0.005, 0.072), (-0.005, -0.137, -0.018, 0.076), (-0.014, 0.019, 0.042, 0.062),
              (-0.027, -0.002, 0.092, 0.053), (-0.003, -0.093, 0.07, 0.066), (0.016, 0.027, 0.096, 0.053), (0.02, -0.033, 0.094, 0.053),
              (-0.028, -0.066, 0.023, 0.072), (0.038, 0.005, 0.032, 0.059)],
    "link3": [(0.035, 0.006, 0.009, 0.063), (0.115, 0.025, -0.003, 0.061), (0.091, 0.055, 0.033, 0.061), (-0.029, -0.001, -0.046, 0.051),
              (0.04, -0.003, -0.102, 0.051), (0.098, 0.086, -0.019, 0.052), (0.07, 0.007, -0.061, 0.048), (-0.015, -0.021, -0.086, 0.064),
              (0.055, 0.08, 0.001, 0.049), (0.034, 0.063, -0.042, 0.052), (-0.008, 0.037, -0.086, 0.059), (0.022, -0.038, -0.05, 0.045)],
    "link4": [(0.033, 0.014, 0.025, 0.051), (-0.114, 0.049, -0.001, 0.051), (-0.057, 0.045, 0.057, 0.048), (-0.094, 0.086, -0.032, 0.06),
              (0.033, -0.006, 0.073, 0.047), (-0.037, -0.003, 0.077, 0.041), (0, 0.031, 0.08, 0.043), (-0.068, 0.002, 0.005, 0.043),
              (-0.016, 0.059, 0.002, 0.048), (-0.04, 0.097, 0.002, 0.055), (-0.061, 0.045, -0.038, 0.041), (-0, -0.039, 0.031, 0.057),
              (-0.097, 0.089, 0.026, 0.061), (-0.002, -0.023, 0.092, 0.042)],
    "link5": [(0.004, 0.052, -0.236, 0.045), (-0.006, 0.085, -0.125, 0.039), (0.034, 0.098, 0.008, 0.037), (0.006, 0.071, -0.192, 0.043),
              (0.022, 0.096, -0.039, 0.041), (0.029, 0.006, -0.191, 0.047), (-0.045, 0.003, -0.235, 0.05), (-0.026, 0.096, -0.035, 0.04),
              (-0.026, 0.004, -0.189, 0.047), (0.015, 0.065, -0.144, 0.044), (-0.021, 0.059, -0.174, 0.045), (-0.003, -0.039, -0.221, 0.051),
              (0.047, 0.017, -0.24, 0.032), (0.012, 0.09, -0.073, 0.035), (-0.001, 0.053, 0.039, 0.046), (-0.031, 0.098, 0.01, 0.041),
              (0.034, -0.032, -0.238, 0.038), (0.004, 0.117, 0.012, 0.038), (0.036, 0.044, -0.002, 0.05), (-0.037, 0.043, -0.002, 0.049),
              (-0.003, 0.048, -0.051, 0.038), (-0.013, 0.096, -0.068, 0.039)],
    "link6": [(0.084, 0.056, -0.021, 0.036), (-0.011, 0.03, 0.003, 0.054), (0.056, 0.067, -0.012, 0.034), (0.109, 0.053, 0.022, 0.036),
              (0.111, 0.05, -0.019, 0.039), (0.117, -0.01, 0.005, 0.055), (-0.015, -0.014, 0.019, 0.051), (0.06, -0.027, 0.036, 0.049),
              (0.018, -0.03, -0.003, 0.055), (0.064, 0.025, 0.042, 0.042), (0.053, 0.026, -0.022, 0.046), (0.06, 0.064, 0.021, 0.038),
              (0.088, -0.015, -0.036, 0.051), (-0.004, 0.03, 0.036, 0.048)],
    "link7": [(0.04, 0.011, 0.093, 0.028), (0.048, -0.006, 0.069, 0.035), (-0.004, -0.033, 0.065, 0.039), (-0.033, 0.009, 0.065, 0.034),
              (-0.025, -0.025, 0.082, 0.03), (0.01, 0.04, 0.093, 0.029), (0.04, 0.067, 0.083, 0.025), (0.04, 0.039, 0.074, 0.032),
              (-0.001, 0.051, 0.069, 0.03), (0.07, 0.038, 0.084, 0.025), (0.013, -0.017, 0.091, 0.033), (-0.014, 0.011, 0.102, 0.035)],
    "hand": [(0, -0.086, -0.124, 0.009), (-0.018, 0.038, -0.105, 0.016), (0.015, -0.066, -0.086, 0.021), (0.013, 0.091, -0.055, 0.021),
             (0, -0.049, -0.121, 0.011), (0.013, -0.024, -0.103, 0.018), (0.019, 0.078, -0.085, 0.019), (0.011, -0.084, -0.103, 0.015),
             (-0.009, -0.081, -0.042, 0.018), (-0.01, 0.096, -0.05, 0.015), (0, -0.101, -0.113, 0.006), (0, -0.019, -0.039, 0.023),
             (0.011, 0.03, -0.102, 0.016), (-0.025, 0.007, -0.099, 0.014), (0, -0.098, -0.096, 0.01), (-0.012, 0.09, -0.097, 0.018),
             (0.016, 0.014, -0.039, 0.022), (-0.016, -0.095, -0.079, 0.013), (0, -0.075, -0.118, 0.011), (0.009, -0.096, -0.051, 0.015),
             (0.001, 0.055, -0.041, 0.021), (0.021, -0.004, -0.099, 0.017), (0.022, 0.085, -0.095, 0.023), (-0.013, 0.08, -0.105, 0.017),
             (-0.009, 0.002, -0.1, 0.018), (-0.023, -0.014, -0.098, 0.013), (-0, -0.076, -0.126, 0.008), (0.009, -0.095, -0.079, 0.015),
             (0.009, -0.08, -0.042, 0.018), (-0.013, 0.033, -0.102, 0.02), (-0.003, -0.055, -0.116, 0.017), (0, -0.097, -0.12, 0.007),
             (-0.01, -0.025, -0.103, 0.017), (-0.017, -0.067, -0.082, 0.016), (-0.011, -0.084, -0.103, 0.015), (0.022, 0.034, -0.105, 0.012),
             (-0.016, 0.032, -0.039, 0.022), (-0.019, 0.069, -0.087, 0.023), (0, -0.098, -0.084, 0.01), (-0.009, 0.088, -0.044, 0.014),
             (0.015, 0.014, -0.099, 0.016), (-0.012, 0.09, -0.071, 0.018), (0.011, 0.052, -0.097, 0.018), (-0.012, -0.096, -0.052, 0.012),
             (0, -0.064, -0.124, 0.009)],
    "fingers": [(-0.004, -0.009, -0, 0.013), (-0.006, 0.019, -0.035, 0.014), (0.007, -0.022, -0.04, 0.008), (-0.006, -0.018, -0.035, 0.014),
                (0.007, 0.017, -0.04, 0.012), (0.003, 0.012, -0, 0.012), (0.002, 0, 0, 0.012), (-0.005, 0.007, -0.008, 0.01),
                (0.006, -0.018, -0.031, 0.01), (-0.008, 0.001, -0.043, 0.011), (0.005, -0.012, -0, 0.012), (0.008, -0.003, -0.043, 0.011),
                (0.006, 0.018, -0.03, 0.01), (-0.004, 0.006, 0.003, 0.011)],
}
CAMERA = [(x, 0.0, 0.0, .025) for x in np.linspace(-.06, .06, 7)]     # around the colour lens, its x axis
PARTS = [*PART_SPHERES, "camera"]
SPHERES = [np.array(PART_SPHERES[k]) for k in PART_SPHERES] + [np.array(CAMERA)]


def link_frames(q):
    """Joint frames 1-7 (4x4 each), base frame (FR3 kinematics, modified DH)."""
    M, out = np.eye(4), []
    for (a, d, al), th in zip(DH, q):
        c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        M = M @ np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -sa * d], [s * sa, c * sa, ca, ca * d], [0, 0, 0, 1]])
        out.append(M)
    return out


class Scene:
    """The object (upright box at centre xy, yaw) on the table."""

    def __init__(self, xy, yaw_deg, size, table, T_cam2ee):
        a = np.radians(yaw_deg)
        self.R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        self.size, self.table, self.T_cam2ee = np.asarray(size, float), float(table), T_cam2ee
        self.c = np.array([xy[0], xy[1], table + size[2] / 2])

    def moved(self, d):
        s = Scene(self.c[:2] + d, 0, self.size, self.table, self.T_cam2ee)
        s.R = self.R
        return s

    def worst(self, q, fingers=True):
        """(clearance beyond its limit [m], what) of the closest part at joints q; < 0: too close."""
        T = franka_ik.ik_pose(q)
        frames = link_frames(q)[1:] + [T, T, T @ self.T_cam2ee]
        best = (np.inf, "")
        for name, F, s in zip(PARTS, frames, SPHERES):
            p = s[:, :3] @ F[:3, :3].T + F[:3, 3]
            if name != "link2":                  # link 2 is the shoulder
                best = min(best, (float((p[:, 2] - s[:, 3]).min()) - self.table - CLEAR_TABLE, f"{name} - table"))
            if name == "fingers" and not fingers:
                continue
            e = np.abs((p - self.c) @ self.R) - self.size / 2
            sd = np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0)
            best = min(best, (float((sd - s[:, 3]).min()) - CLEAR_OBJECT, f"{name} - object"))
        return best

    def check(self, path, fingers=True):
        """Straight joint motion through path: '' if clear, else what is too close."""
        for a, b in zip(path[:-1], path[1:]):
            n = max(2, int(np.ceil(np.abs(b - a).max() / 0.03)) + 1)
            for s in np.linspace(0, 1, n):
                v, what = self.worst(a + s * (b - a), fingers)
                if v < 0:
                    return f"{what}: {-1000 * v:.0f} mm too close"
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


def plan_push(cand, scene, q_now):
    """All motions of one candidate push. Returns (plan dict, '') or (None, reason)."""
    th = cand["theta"]
    u, n = np.array([*EP.u_vec(th), 0.0]), np.array([*EP.n_vec(th), 0.0])
    half = scene.size[cand["face"] % 2] / 2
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
        up = straight(q_pre, T_pre, np.array([above[0], above[1], z]))
        if up is None:
            why = f"no straight way up to z {z:.2f} m"
            continue
        why = scene.check(up)
        if why:
            continue
        way, why = way_between(scene, q_now, up[-1])
        if way is not None:
            return dict(cand=cand, u=u, touch=touch, end=touch - (OVERTRAVEL + SPEED * PUSH_TIME) * u,
                        way=way, down=up[::-1], z_safe=z), ""
    return None, why


# ==========================================
# 4. ROBOT
# ==========================================
def go(panda, path, speed, what):
    for q in path[1:]:
        if not panda.move_to_joint_position(q, speed_factor=speed):
            raise RuntimeError(f"the robot did not complete: {what}")


def drive_line(panda, model, along, speed, seconds, on_step=None):
    """The collector's push controller on a straight level line from where the arm is."""
    plan = C.LinePlan(model, panda.get_state(), along, speed, int(round(seconds / C.DT)) + 10)
    return C.run_plan_phase(panda, model, plan, seconds, on_step=on_step)


def execute(panda, model, plan, scene, q_home):
    """The whole push. Returns the record and the EE poses. Raises if a motion fails."""
    print(f"1/6 over the object (EE z {plan['z_safe']:.2f} m)")
    go(panda, plan["way"], MOVE_SPEED, "way over the object")
    print("2/6 down beside the object")
    go(panda, plan["down"], DOWN_SPEED, "way down")
    time.sleep(0.5)
    along = -plan["u"]
    print(f"3/6 creep to the face ({1000 * (STANDOFF + OVERTRAVEL):.0f} mm at {1000 * CREEP_SPEED:.0f} mm/s)")
    drive_line(panda, model, along, CREEP_SPEED, (STANDOFF + OVERTRAVEL) / CREEP_SPEED)
    time.sleep(SETTLE)

    T0 = np.asarray(panda.get_pose())
    R, pitch = C.level_frame(T0[:3, :3])
    logger = C.PushLogger(model, R, C.push_direction(R))
    print(f"4/6 PUSH: {SPEED} m/s for {PUSH_TIME} s from X {T0[0, 3]:.4f}, Y {T0[1, 3]:.4f}, Z {T0[2, 3]:.4f} m "
          f"(hand pitch {pitch:+.2f} deg)")
    worst = drive_line(panda, model, R[:, 2], SPEED, PUSH_TIME, on_step=logger)
    if worst > C.DT:
        print(f"  WARNING: slowest control step {1000 * worst:.1f} ms (> 10 ms)")
    T1 = np.asarray(panda.get_pose())
    print("5/6 back off and lift")
    C.run_velocity_phase(panda, model, C.local_twist_command(R, -RETREAT_SPEED), RETREAT / RETREAT_SPEED)

    after = scene.moved(T1[:2, 3] - np.asarray(plan["touch"][:2]))
    q, T = np.asarray(panda.get_state().q, float), np.asarray(panda.get_pose())
    up = straight(q, T, np.array([T[0, 3], T[1, 3], plan["z_safe"]]))
    if up is None:
        raise RuntimeError("no straight way up from here; the arm stays where it is")
    go(panda, up, DOWN_SPEED, "lift")
    way, why = way_between(after, up[-1], q_home)
    if way is None:
        raise RuntimeError(f"way back to the capture pose is not clear ({why}); the arm stays above the object")
    print("6/6 back to the capture pose")
    go(panda, way, MOVE_SPEED, "way back")
    time.sleep(0.5)
    return logger.rec, T0, T1


# ==========================================
# 5. OUTPUT
# ==========================================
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
    json.dump(meta, open(base + ".json", "w"), indent=1)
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


def show_plan(tracker, res, plan, lines):
    """The measured object, the push as an arrow (contact point -> end) and text."""
    view = tracker.draw(res)
    T = np.linalg.inv(res["T_cam2base"])
    uv = []
    for p in (plan["touch"] + STANDOFF * plan["u"], plan["end"]):
        c = tracker.cam.K @ (T[:3, :3] @ p + T[:3, 3])
        uv.append(tuple(int(i) for i in np.clip(c[:2] / c[2], -5000, 5000)))
    cv2.arrowedLine(view, uv[0], uv[1], (0, 0, 255), 5, tipLength=0.2)
    view[:14 + 28 * len(lines)] = 0
    FP.put(view, lines)
    cv2.imshow(FP.WINDOW, view)


# ==========================================
# 6. ONE PUSH, AND THE MAIN LOOP
# ==========================================
def push_once(tracker, panda, model, rng, counts, k, out, dry_run):
    """Key 'p'. Returns the tracker result to go on with (None: mark the object again) and
    True if the robot pushed."""
    print(f"\n=== push {k}: measuring the object ...")
    m = tracker.sample()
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
    print(f"Push height FIXED_Z {FIXED_Z:.3f} m = {FIXED_Z - tracker.table:.3f} m above the table seen by the camera "
          f"(z {tracker.table:.3f} m); object centre {size[2] / 2:.3f} m, simulation {size[2] / 2 - .02:.3f}-{size[2] / 2 + .02:.3f} m")

    cfg = EP.PlanConfig(box=BOX, obj_half=(size[0] / 2, size[1] / 2), travel=SPEED * PUSH_TIME)
    cands, n_faces = EP.plan_candidates(c[:2], yaw, cfg, rng, counts, dz=0.0)
    print(f"{len(cands)} of {n_faces} faces keep the push inside x {BOX.xmin}-{BOX.xmax}, y {BOX.ymin}-{BOX.ymax} m")
    scene = Scene(c[:2], yaw, size, tracker.table, tracker.T_cam2ee)
    q_home = np.asarray(panda.get_state().q, float)
    offered = 0
    for cand in cands:
        plan, why = plan_push(cand, scene, q_home)
        name = f"face {cand['face']}, alpha {cand['theta']:.1f} deg"
        if plan is None:
            print(f"  {name}: skipped, {why}")
            continue
        offered += 1
        d, p = -plan["u"], plan["touch"]
        turn = np.degrees(np.abs(np.diff(plan["way"] + plan["down"][1:], axis=0)).max())
        print(f"  {name}: contact X {p[0]:.4f}, Y {p[1]:.4f}, Z {p[2]:.4f} m, lateral {1000 * cand['lateral']:+.1f} mm, "
              f"moves along ({d[0]:+.2f}, {d[1]:+.2f}); largest joint change {turn:.0f} deg")
        if not all(SIM_BOX.contains(v[:2]) for v in (p, plan["end"])):
            print("    note: this push is outside the box of the training data (x 0.25-0.55, y -0.20-0.20 m)")
        if dry_run:
            show_plan(tracker, res, plan, [f"DRY RUN  {name}", "any key: next face"])
            cv2.waitKey(0)
            continue
        print(">>> THE ROBOT WILL MOVE AND PUSH. In the image window: y = push, n = next face, other = cancel.")
        show_plan(tracker, res, plan, [f"PUSH {k}: {name}, along ({d[0]:+.2f}, {d[1]:+.2f})",
                                       "y: push   n: next face   other key: cancel"])
        key = cv2.waitKey(0) & 0xFF
        if key == ord("n"):
            continue
        if key != ord("y"):
            print("Cancelled.")
            return res, False
        rec, T0, T1 = execute(panda, model, plan, scene, q_home)
        counts[cand["face"]] += 1
        meta = dict(push=k, alpha_deg=cand["theta"], face=cand["face"], lateral_m=cand["lateral"],
                    p_start=T0[:3, 3].tolist(), p_end=T1[:3, 3].tolist(), fixed_z=FIXED_Z,
                    table_z=tracker.table, object_size=size.tolist(), object_before=c.tolist(),
                    yaw_before_deg=yaw, speed=SPEED, push_time=PUSH_TIME, dt=C.DT,
                    inside_training_box=all(SIM_BOX.contains(v[:2]) for v in (T0[:3, 3], T1[:3, 3])),
                    window_offset=C.CONTACT_WINDOW_OFFSET, stiffness=C.CTRL_STIFFNESS.tolist(),
                    damping=C.CTRL_DAMPING.tolist(), calibration=aruco.LOADED_T_CAM2EE)
        # where the object must be now: it moved with the fingertip
        shift = float((T1[:3, 3] - p) @ d)
        tracker.last = tracker.last.copy()
        tracker.last[:3, 3] += shift * d
        for _ in range(30):
            tracker.cam.pipeline.wait_for_frames()
        res = tracker.register_again()
        if res is not None:
            m2 = tracker.sample()
            res, mv = m2["last"], m2["position"] - c
            dyaw = (m2["yaw_deg"] - yaw + 45) % 90 - 45
            meta.update(object_after=m2["position"].tolist(), yaw_after_deg=m2["yaw_deg"])
            print(f"Object moved {1000 * mv[:2] @ d[:2]:.1f} mm along the push (fingertip past the measured face: "
                  f"{1000 * shift:.1f} mm), {1000 * mv[:2] @ np.array([-d[1], d[0]]):+.1f} mm sideways, turned {dyaw:+.1f} deg")
        save_push(out, k, rec, meta)
        if res is None:
            print("The object was not found again. Mark it, or press 'q'.")
        return res, True
    if offered:
        print(f"No more faces ({offered} possible).")
    else:
        print(f"No push possible from here. The EE start, the EE end and the object end must all be inside "
              f"x {BOX.xmin}-{BOX.xmax}, y {BOX.ymin}-{BOX.ymax} m, and the arm must reach them. "
              "Move or turn the object, then press 'r'.")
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
    C.set_gripper(libfranka.Gripper(aruco.HOSTNAME), True, None)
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
            view = tracker.draw(res)
            view[:70] = 0
            p, yaw, _ = FP.describe(res["T_obj2base"], tracker.bounds.mean(0))
            FP.put(view, [f"object X {p[0]:.3f}  Y {p[1]:.3f} m  yaw {yaw:.1f} deg   next push: {k}",
                          "p: plan a push   r: new first image   q: quit"])
            cv2.imshow(FP.WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            try:
                if key == ord("r"):
                    counts = [0] * 4
                    res = tracker.register()
                elif key == ord("p"):
                    res, pushed = push_once(tracker, panda, model, rng, counts, k, out, a.dry_run)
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
