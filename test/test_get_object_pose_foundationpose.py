"""Object pose from FoundationPose, with the RealSense on the end effector (EE).

The FoundationPose server runs on the simulation computer. This client takes colour + depth
images, gets the object pose in the camera frame from the server, shows it on the image, and
converts it to the robot base frame with the calibration of test_get_aruco_pose.py:

    T_obj2base = panda.get_pose() @ T_cam2ee @ T_obj2cam            (4x4, metres)

    python test_get_object_pose_foundationpose.py --cube 0.15            # edge [m]
    python test_get_object_pose_foundationpose.py --box 0.20 0.10 0.15   # edges x y z [m]
    python test_get_object_pose_foundationpose.py --cylinder 0.15 0.15   # diameter, height [m]
    ... --open_top 0.015 0.010      --cube / --box without a lid: wall and floor thickness [m]
    python test_get_object_pose_foundationpose.py --mesh obj.obj --mesh-scale 0.001
    ... --move        first go home, close the gripper, go to the capture pose (as the ArUco test)
    ... --url http://127.0.0.1:8010        through an SSH tunnel (README.md)

Without --move the robot moves only with key 'm'. The API key is read from FP_API_KEY.

First image: drag a rectangle around the object, then Enter. Inside it, the pixels that are
higher than the table (by --min-height) become the mask. Keys after that:
    y accept the mask    w use the whole rectangle    q quit    other key: draw again
Tracking:
    r new first image (use it if the drawn box leaves the object)    q quit
    s measure over 15 images, print the median and the spread, and save it
    m move the EE over the object: HOVER_HEIGHT above its top, hand turned to its yaw. Shows the
      target first and moves only after 'y'. Afterwards the object is measured again from there.

The position is the CENTRE of the object. Generated shapes are symmetric, so many rotations look
the same: the one with z up and the smallest |yaw| is shown (a cube: yaw in -45..45 deg; a
cylinder: yaw has no meaning). Keep the robot still: the image and the robot pose are not
time-synchronised.
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import sys
import time

import cv2
import numpy as np
import panda_py
import pyrealsense2 as rs
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_get_aruco_pose as aruco  # noqa: E402  (calibration, robot motion; adds fr3_ws to sys.path)
from active_proppush.foundationpose_client import FoundationPoseClient, PoseError, draw_pose  # noqa: E402

NAME = "fr3_test_object"               # object name on the server
WINDOW = "FoundationPose"
N_MEASURE = 15                         # images for key 's'
HOVER_HEIGHT = 0.30                    # m, key 'm': EE (between the fingertips) above the TOP of the object
MAX_SPREAD = 0.005                     # m, key 'm' is refused if the position is noisier than this (std)
MAX_TILT = 10.0                        # deg, key 'm' is refused for a generated shape that seems tilted
RING = 40                              # px around the rectangle, used to find the table height


# ==========================================
# 1. OBJECT MODEL
# ==========================================
def box_symmetries(size):
    """(S,4,4): rotations that map a plain box onto itself (cube 24, two equal edges 8, else 4)."""
    out = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in np.ndindex(2, 2, 2):
            R = np.zeros((3, 3))
            R[range(3), perm] = 1 - 2 * np.array(signs)
            if np.linalg.det(R) > 0 and np.allclose(np.abs(R) @ size, size, atol=1e-6):
                T = np.eye(4)
                T[:3, :3] = R
                out.append(T)
    return np.array(out)


def cylinder_symmetries(step_deg=5):
    """(S,4,4): turns about the z axis, each also upside down."""
    out = []
    for a in np.radians(np.arange(0, 360, step_deg)):
        for flip in (np.eye(3), np.diag([1.0, -1.0, -1.0])):
            T = np.eye(4)
            T[:3, :3] = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ flip
            out.append(T)
    return np.array(out)


def obj_files(v, f, rgb):
    """({file name: bytes}, main file) of an OBJ in one colour, centred at the origin."""
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), tuple(int(c) for c in rgb)).save(buf, format="PNG")
    lines = ["mtllib shape.mtl", "usemtl shape"] + ["v %.6f %.6f %.6f" % tuple(p) for p in v]
    lines += ["vt 0.5 0.5"] + ["f " + " ".join(f"{i + 1}/1" for i in t) for t in f]
    return {"shape.obj": "\n".join(lines).encode(), "shape.png": buf.getvalue(),
            "shape.mtl": b"newmtl shape\nKd 1 1 1\nmap_Kd shape.png\n"}, "shape.obj"


def box_mesh(size):
    v, f = [], []
    for ax in range(3):
        a, b = (ax + 1) % 3, (ax + 2) % 3
        for sign in (1, -1):
            n = len(v)
            for ca, cb in [(-1, -1), (1, -1), (1, 1), (-1, 1)][::sign]:       # outward normal
                p = np.zeros(3)
                p[ax], p[a], p[b] = sign, ca, cb
                v.append(p * np.asarray(size) / 2)
            f += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return v, f


def open_box_mesh(size, wall, floor):
    """A box without a lid: outer sides and bottom, inner sides and floor, rim. Its bounding box is
    centred at the origin, so the pose is that of the closed box of the same outer size."""
    x, y, z = np.asarray(size, float) / 2
    a, b, c = x - wall, y - wall, -z + floor

    def ring(p, q, h):
        return [(-p, -q, h), (p, -q, h), (p, q, h), (-p, q, h)]

    v, f = [], []

    def quad(*p):
        n = len(v)
        v.extend(p)
        f.extend([(n, n + 1, n + 2), (n, n + 2, n + 3)])

    ob, ot, ib, it = ring(x, y, -z), ring(x, y, z), ring(a, b, c), ring(a, b, z)
    for i in range(4):
        j = (i + 1) % 4
        quad(ob[i], ob[j], ot[j], ot[i])                    # outer side
        quad(ib[j], ib[i], it[i], it[j])                    # inner side, seen from inside
        quad(ot[i], ot[j], it[j], it[i])                    # rim
    quad(ob[3], ob[2], ob[1], ob[0])                        # bottom, seen from below
    quad(*ib)                                               # floor, seen from above
    return v, f


def cylinder_mesh(diameter, height, n=64):
    r, h = diameter / 2, height / 2
    ring = [(r * np.cos(a), r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    v = [(x, y, z) for z in (-h, h) for x, y in ring] * 2 + [(0, 0, -h), (0, 0, h)]     # side, caps
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)]                                         # side
        f += [(4 * n, 2 * n + j, 2 * n + i), (4 * n + 1, 3 * n + i, 3 * n + j)]         # bottom, top
    return v, f


# ==========================================
# 2. CAMERA
# ==========================================
class Camera:
    """Colour 1280x720 and depth aligned to it."""

    def __init__(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        print("Starting RealSense pipeline (colour + depth)...")
        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()    # m per unit
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]], dtype=float)
        if np.abs(i.coeffs).max() > 1e-6:
            print(f"Note: the colour image has lens distortion {np.round(i.coeffs, 4).tolist()}. "
                  "FoundationPose ignores it (small error at the image borders).")
        for _ in range(30):                      # auto exposure
            self.pipeline.wait_for_frames()

    def read(self):
        """Newest image: bgr (720,1280,3) uint8, depth (720,1280) uint16 in depth_scale units."""
        self.pipeline.wait_for_frames()          # drop the image that waited during the server call
        while True:
            frames = self.align.process(self.pipeline.wait_for_frames())
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if c and d:
                return np.asanyarray(c.get_data()).copy(), np.asanyarray(d.get_data()).copy()

    def stop(self):
        self.pipeline.stop()


def heights(depth_m, K, T_cam2base):
    """(H,W) base-frame z [m] of every pixel; NaN where there is no depth."""
    v, u = np.mgrid[0:depth_m.shape[0], 0:depth_m.shape[1]]
    p = np.stack([(u - K[0, 2]) / K[0, 0] * depth_m, (v - K[1, 2]) / K[1, 1] * depth_m, depth_m], -1)
    return np.where(depth_m > 0, p @ T_cam2base[2, :3] + T_cam2base[2, 3], np.nan)


def object_mask(z, rect, min_height):
    """Pixels inside rect (x, y, w, h) that are min_height above the table. The table height is
    the median z of a ring around the rectangle. Returns (mask (H,W) bool, table z [m])."""
    x, y, w, h = rect
    H, W = z.shape
    ring = np.zeros((H, W), bool)
    ring[max(0, y - RING):y + h + RING, max(0, x - RING):x + w + RING] = True
    ring[y:y + h, x:x + w] = False
    mask = np.zeros((H, W), bool)
    if not np.isfinite(z[ring]).any():
        return mask, float("nan")
    table = float(np.nanmedian(z[ring]))
    mask[y:y + h, x:x + w] = np.nan_to_num(z[y:y + h, x:x + w], nan=-np.inf) > table + min_height
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n > 1:                                    # keep the largest piece
        mask = label == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return mask, table


def shrink(rgb, depth, K, s, mask=None):
    """Smaller images for the network, with K for them."""
    if s == 1:
        return rgb, depth, K, mask
    size = (round(rgb.shape[1] * s), round(rgb.shape[0] * s))
    K = K.copy()
    K[:2] *= s
    K[:2, 2] += (s - 1) / 2                      # pixel centres are at whole numbers
    near = dict(interpolation=cv2.INTER_NEAREST)
    if mask is not None:
        mask = cv2.resize(mask.astype(np.uint8), size, **near) > 0
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.resize(depth, size, **near), K, mask


# ==========================================
# 3. POSE
# ==========================================
def same_looking_pose(T, sym, previous=None):
    """T @ S for the best symmetry S: the closest to the previous pose, or at the start the one
    with the z axis most upward, then the smallest |yaw|."""
    c = T @ sym
    if previous is not None:
        return c[int(np.argmax(np.einsum("nij,ij->n", c[:, :3, :3], previous[:3, :3])))]
    up = c[c[:, 2, 2] > c[:, 2, 2].max() - 1e-3]
    return up[int(np.argmin([abs(aruco.yaw_of(t)) for t in up]))]


def describe(T, centre):
    """Object centre [m], yaw [deg] and tilt of its z axis from the vertical [deg], base frame."""
    p = T[:3, :3] @ centre + T[:3, 3]
    return p, np.degrees(aruco.yaw_of(T)), np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))


class ObjectPose:
    def __init__(self, a, client, camera, panda, T_cam2ee):
        self.a, self.client, self.cam, self.panda, self.T_cam2ee = a, client, camera, panda, T_cam2ee
        self.sym, self.shape = np.eye(4)[None], None
        if a.mesh is None:
            if a.cylinder:
                self.sym, self.shape = cylinder_symmetries(), cylinder_mesh(*a.cylinder)
            else:
                size = np.array(a.box or [a.cube] * 3)
                self.sym, self.shape = box_symmetries(size), box_mesh(size)
                if a.open_top:               # it looks the same only after turns about z
                    self.sym = self.sym[self.sym[:, 2, 2] > 0.5]
                    self.shape = open_box_mesh(size, *a.open_top)
        self.info = self.last = None
        self.table = float("nan")

    def _load(self, rgb, mask):
        """Send the object to the server. A generated shape gets the colour seen in the mask."""
        if self.shape is None:
            if self.info is None:
                self.info = self.client.add_object(NAME, self.a.mesh, scale=self.a.mesh_scale)
        else:
            ys, xs = np.nonzero(mask)            # middle of the mask: object, not background
            (y0, y1), (x0, x1) = np.percentile(ys, [25, 75]).astype(int), np.percentile(xs, [25, 75]).astype(int)
            colour = np.median(rgb[y0:y1 + 1, x0:x1 + 1].reshape(-1, 3), axis=0)
            self.info = self.client.add_object(NAME, obj_files(*self.shape, colour), symmetry_tfs=self.sym)
        self.bounds = np.asarray(self.info["bounds_m"], dtype=float)

    def _frame(self):
        bgr, depth = self.cam.read()
        T_cam2base = np.asarray(self.panda.get_pose()) @ self.T_cam2ee
        return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth, T_cam2base

    def _result(self, r, bgr, rgb, depth, T_cam2base):
        T = same_looking_pose(T_cam2base @ r["pose"], self.sym, self.last)
        self.last = T
        return dict(T_obj2base=T, T_obj2cam=np.linalg.inv(T_cam2base) @ T, T_cam2base=T_cam2base,
                    bgr=bgr, rgb=rgb, depth=depth, server_s=r.get("time_s"))

    def choose_mask(self):
        """Live view, rectangle, mask. Returns (frame, mask) or None to quit."""
        print("Press SPACE in the image window to take the first image ('q' = quit).")
        while True:
            bgr, rgb, depth, T_cam2base = self._frame()
            view = bgr.copy()
            put(view, ["SPACE: take the first image   q: quit"])
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return None
            if key != ord(" "):
                continue
            while True:
                print("Drag a rectangle around the object, then press Enter (c = cancel).")
                x, y, w, h = (int(i) for i in cv2.selectROI(WINDOW, bgr, showCrosshair=False))
                if w == 0 or h == 0:
                    break                        # cancelled: back to the live view
                x0, y0 = max(x, 0), max(y, 0)        # keep the rectangle inside the image
                x, y, w, h = x0, y0, min(x + w, bgr.shape[1]) - x0, min(y + h, bgr.shape[0]) - y0
                z = heights(depth * self.cam.depth_scale, self.cam.K, T_cam2base)
                mask, self.table = object_mask(z, (x, y, w, h), self.a.min_height)
                if not mask.any():
                    print("No pixels above the table in the rectangle. Press 'w' to use all of it, or draw again.")
                view = bgr.copy()
                view[mask] = (0.5 * view[mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
                put(view, [f"mask {int(mask.sum())} px, table z {self.table:.3f} m",
                           "y: accept   w: whole rectangle   q: quit   other: draw again"])
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    return None
                if key == ord("w"):
                    mask[:] = False
                    mask[y:y + h, x:x + w] = True
                if key in (ord("y"), ord("w")) and mask.any():
                    return (bgr, rgb, depth, T_cam2base), mask

    def register(self):
        """First image. Returns a result, or None to quit."""
        while True:
            chosen = self.choose_mask()
            if chosen is None:
                return None
            f, mask = chosen
            try:
                self._load(f[1], mask)
                rgb, depth, K, m = shrink(f[1], f[2], self.cam.K, self.a.image_scale, mask)
                t = time.monotonic()
                r = self.client.register(NAME, rgb, depth, K, m, depth_scale=self.cam.depth_scale)
            except PoseError as e:
                print(f"Registration failed: {e}")
                continue
            self.last = None
            res = self._result(r, *f)
            p, yaw, tilt = describe(res["T_obj2base"], self.bounds.mean(0))
            print(f"Registered in {time.monotonic() - t:.2f} s (server {r.get('time_s', float('nan')):.2f} s): "
                  f"X {p[0]:.4f}, Y {p[1]:.4f}, Z {p[2]:.4f} m, yaw {yaw:.1f} deg, tilt {tilt:.1f} deg")
            if self.shape is not None and np.isfinite(self.table):
                up = self.height(res["T_obj2base"])
                print(f"Check: table z {self.table:.4f} + half the object height {up / 2:.4f} = "
                      f"{self.table + up / 2:.4f} m; the pose gives Z {p[2]:.4f} m "
                      f"({1000 * (p[2] - self.table - up / 2):+.1f} mm)")
            return res

    def height(self, T_obj2base):
        """Height [m] of the object as it lies: its size along the most vertical axis."""
        return float((self.bounds[1] - self.bounds[0])[np.argmax(np.abs(T_obj2base[2, :3]))])

    def register_again(self):
        """New first image after a robot motion, without a drawn rectangle: the object did not
        move in the base frame, so its place in the image is known. None if it is not in view."""
        f = self._frame()
        T = np.linalg.inv(f[3]) @ self.last
        corners = np.array([[self.bounds[i, 0], self.bounds[j, 1], self.bounds[k, 2]]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        c = corners @ T[:3, :3].T + T[:3, 3]
        if c[:, 2].min() < 0.05:
            return None
        uv = c @ self.cam.K.T
        hull = cv2.convexHull((uv[:, :2] / uv[:, 2:]).astype(np.float32))
        area = np.zeros(f[2].shape, np.uint8)
        cv2.fillConvexPoly(area, np.round(hull).astype(np.int32), 1)
        z = heights(f[2] * self.cam.depth_scale, self.cam.K, f[3])
        mask = (area > 0) & (np.nan_to_num(z, nan=-np.inf) > self.table + self.a.min_height)
        seen, has_depth = area.sum() / cv2.contourArea(hull), mask.sum() / max(1, area.sum())
        if seen < 0.5 or has_depth < 0.3:
            print(f"Object not usable from here: {100 * min(seen, 1):.0f} % in the image, "
                  f"{100 * has_depth:.0f} % of that with depth above the table.")
            return None
        rgb, depth, K, m = shrink(f[1], f[2], self.cam.K, self.a.image_scale, mask)
        return self._result(self.client.register(NAME, rgb, depth, K, m, depth_scale=self.cam.depth_scale), *f)

    def move_over(self):
        """Key 'm'. Returns the result to go on with, or None if the object must be marked again."""
        print("Measuring the object...")
        q = self.sample()
        res, p, yaw = q["last"], q["position"], np.radians(q["yaw_deg"])
        if q["std_mm"].max() > 1000 * MAX_SPREAD:
            print(f"Move refused: position spread {q['std_mm'].max():.1f} mm (limit {1000 * MAX_SPREAD:.0f} mm).")
            return res
        if self.shape is not None and q["tilt_deg"] > MAX_TILT and not (self.a.cylinder and q["tilt_deg"] > 80):
            print(f"Move refused: the object seems tilted by {q['tilt_deg']:.0f} deg. Press 'r' and mark it again.")
            return res
        h = self.height(res["T_obj2base"])
        top = float(np.nanmax([p[2] + h / 2, self.table + h]))        # the higher one, to be safe
        aruco.HOVER_HEIGHT = HOVER_HEIGHT        # plan_hover reads these from its own module
        aruco.TRAVEL_HEIGHT = max(aruco.TRAVEL_HEIGHT, HOVER_HEIGHT)
        aruco.ALIGN_YAW = not self.a.cylinder    # the yaw of a cylinder has no meaning
        plan = aruco.plan_hover(self.panda, np.array([p[0], p[1], top]), yaw)
        if plan is None:
            return res
        goal, path = plan
        if not path:
            print("The EE is already over the object.")
            return res
        q_now = np.asarray(self.panda.get_state().q, dtype=float)
        change = np.degrees(np.abs(np.diff([q_now, *path], axis=0)).max())
        print(f"Object centre X {p[0]:.4f}, Y {p[1]:.4f}, Z {p[2]:.4f} m, top Z {top:.4f} m, yaw {q['yaw_deg']:.1f} deg")
        print(f"EE target X {goal[0]:.4f}, Y {goal[1]:.4f}, Z {goal[2]:.4f} m = {HOVER_HEIGHT:.2f} m above the top "
              f"({len(path)} step(s), largest joint change {change:.0f} deg)")
        print(f"Joint 7 goes from {np.degrees(q_now[6]):.0f} to {np.degrees(path[-1][6]):.0f} deg"
              + ("" if aruco.ALIGN_YAW else " (hand orientation is kept: cylinder)"))
        if abs(path[-1][6] - q_now[6]) > np.pi:
            print("WARNING: the wrist turns more than 180 deg. Check the camera cable, or cancel.")
        print(">>> THE ROBOT WILL MOVE. Press 'y' in the image window to go, any other key to cancel.")
        view = self.draw(res)
        put(view, [f"MOVE the EE to X {goal[0]:.3f}  Y {goal[1]:.3f}  Z {goal[2]:.3f} m ?", "y: go   any other key: cancel"])
        cv2.imshow(WINDOW, view)
        if cv2.waitKey(0) & 0xFF != ord("y"):
            print("Move cancelled.")
            return res
        for joints in path:
            if not self.panda.move_to_joint_position(joints, speed_factor=aruco.HOVER_SPEED):
                print("Move stopped: the robot did not complete the motion.")
                return None
        time.sleep(0.5)
        T_end = np.asarray(self.panda.get_pose())
        e = T_end[:3, 3]
        print(f"Move complete. EE at X {e[0]:.4f}, Y {e[1]:.4f}, Z {e[2]:.4f} m, yaw {np.degrees(aruco.yaw_of(T_end)):.1f} deg")
        for _ in range(30):                      # drop images taken before / during the move
            self.cam.pipeline.wait_for_frames()
        if not np.isfinite(self.table) or self.register_again() is None:
            print("Mark the object again if you can see it, or press 'q'. A restart with --move goes home first.")
            return None
        q2 = self.sample()
        d = 1000 * (q2["position"] - p)
        dyaw = (q2["yaw_deg"] - q["yaw_deg"] + 180) % 360 - 180
        print(f"Same object from here: X {q2['position'][0]:.4f}, Y {q2['position'][1]:.4f}, Z {q2['position'][2]:.4f} m, "
              f"yaw {q2['yaw_deg']:.1f} deg")
        print(f"Change between the two views: X {d[0]:+.1f}, Y {d[1]:+.1f}, Z {d[2]:+.1f} mm"
              + (f", yaw {dyaw:+.1f} deg" if aruco.ALIGN_YAW else "")
              + " (0 with a perfect calibration and pose)")
        return q2["last"]

    def track(self):
        f = self._frame()
        rgb, depth, K, _ = shrink(f[1], f[2], self.cam.K, self.a.image_scale)
        return self._result(self.client.track(NAME, rgb, depth, K, depth_scale=self.cam.depth_scale), *f)

    def draw(self, res, extra=""):
        img = draw_pose(res["rgb"], res["T_obj2cam"], self.cam.K, self.bounds)
        view = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        p, yaw, tilt = describe(res["T_obj2base"], self.bounds.mean(0))
        put(view, [f"base frame: X {p[0]:.3f}  Y {p[1]:.3f}  Z {p[2]:.3f} m   yaw {yaw:.1f}  tilt {tilt:.1f} deg",
                   "r: new first image   s: measure and save   m: move over the object   q: quit" + extra])
        return view

    def sample(self):
        """Pose over N_MEASURE images: median position, circular mean yaw, median tilt, spread."""
        P, Y, L = [], [], []
        for _ in range(N_MEASURE):
            res = self.track()
            p, yaw, tilt = describe(res["T_obj2base"], self.bounds.mean(0))
            P.append(p), Y.append(np.radians(yaw)), L.append(tilt)
        P, Y = np.array(P), np.array(Y)
        yaw = np.arctan2(np.sin(Y).mean(), np.cos(Y).mean())
        dy = np.degrees((Y - yaw + np.pi) % (2 * np.pi) - np.pi)
        return dict(last=res, position=np.median(P, 0), std_mm=1000 * P.std(0), yaw_deg=float(np.degrees(yaw)),
                    yaw_std_deg=float(dy.std()), tilt_deg=float(np.median(L)))

    def measure(self):
        """Key 's': sample(), printed and saved."""
        q = self.sample()
        res, med, std = q["last"], q["position"], q["std_mm"]
        print(f"Median of {N_MEASURE} images: X {med[0]:.4f}, Y {med[1]:.4f}, Z {med[2]:.4f} m, "
              f"yaw {q['yaw_deg']:.2f} deg, tilt {q['tilt_deg']:.2f} deg")
        print(f"Spread (std): X {std[0]:.2f}, Y {std[1]:.2f}, Z {std[2]:.2f} mm, yaw {q['yaw_std_deg']:.2f} deg")
        out = os.path.join(self.a.out, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, "pose.png"), self.draw(res))
        cv2.imwrite(os.path.join(out, "color.png"), res["bgr"])
        cv2.imwrite(os.path.join(out, "depth.png"), res["depth"])
        json.dump(dict(position_median_m=med.tolist(), position_std_mm=std.tolist(),
                       yaw_deg=q["yaw_deg"], yaw_std_deg=q["yaw_std_deg"], tilt_deg=q["tilt_deg"], n_images=N_MEASURE, table_z_m=self.table,
                       last_T_obj2base=res["T_obj2base"].tolist(), last_T_obj2cam=res["T_obj2cam"].tolist(),
                       last_T_cam2base=res["T_cam2base"].tolist(), K=self.cam.K.tolist(),
                       depth_scale=self.cam.depth_scale, calibration=aruco.LOADED_T_CAM2EE,
                       object=dict(cube=self.a.cube, box=self.a.box, cylinder=self.a.cylinder, mesh=self.a.mesh,
                                   open_top=self.a.open_top)),
                  open(os.path.join(out, "pose.json"), "w"), indent=1)
        print(f"Saved in {out}")


def put(image, lines):
    image[:14 + 28 * len(lines)] //= 4           # dark bar behind the text
    for i, text in enumerate(lines):
        cv2.putText(image, text, (10, 26 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


# ==========================================
# 4. MAIN
# ==========================================
def run(tracker):
    res = tracker.register()
    t_print = 0.0
    while res is not None:
        cv2.imshow(WINDOW, tracker.draw(res))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return
        if key == ord("r"):
            res = tracker.register()
            continue
        try:
            if key == ord("s"):
                tracker.measure()
            if key == ord("m"):
                res = tracker.move_over() or tracker.register()
                continue
            t = time.monotonic()
            res = tracker.track()
            if time.monotonic() - t_print > 0.5:
                t_print = time.monotonic()
                p, yaw, tilt = describe(res["T_obj2base"], tracker.bounds.mean(0))
                print(f"X {p[0]:.4f}, Y {p[1]:.4f}, Z {p[2]:.4f} m, yaw {yaw:.2f}, tilt {tilt:.2f} deg "
                      f"({1000 * (t_print - t):.0f} ms per image)")
        except PoseError as e:
            print(f"Tracking failed: {e}\nTake a new first image.")
            res = tracker.register()


def make_parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cube", type=float, metavar="EDGE")
    g.add_argument("--box", type=float, nargs=3, metavar=("X", "Y", "Z"))
    g.add_argument("--cylinder", type=float, nargs=2, metavar=("DIAMETER", "HEIGHT"))
    g.add_argument("--mesh", help="OBJ, PLY, STL or GLB file")
    ap.add_argument("--open_top", type=float, nargs=2, metavar=("WALL", "FLOOR"),
                    help="--cube / --box is a hollow box without a lid: thickness of walls and floor, m")
    ap.add_argument("--mesh-scale", type=float, default=1.0, help="0.001 for a mesh in millimetres")
    ap.add_argument("--url", default=os.environ.get("FP_URL", "http://10.249.69.36:8010"))
    ap.add_argument("--min-height", type=float, default=0.01, help="m above the table for the mask")
    ap.add_argument("--image-scale", type=float, default=0.5, help="size of the images sent (1 = 1280x720)")
    ap.add_argument("--jpeg", type=int, default=95, help="JPEG quality of the colour image, 0 = lossless PNG")
    return ap


def connect_server(a):
    if a.mesh is None and max(a.box or a.cylinder or [a.cube]) > 1.0:
        raise SystemExit("sizes are in metres (15 cm = 0.15)")
    if a.open_top:
        size = a.box or ([a.cube] * 3 if a.cube else None)
        if size is None:
            raise SystemExit("--open_top needs --cube or --box")
        if min(a.open_top) <= 0 or 2 * a.open_top[0] >= min(size[:2]) or a.open_top[1] >= size[2]:
            raise SystemExit("--open_top: the walls or the floor are too thick for this size")
    client = FoundationPoseClient(a.url, os.environ.get("FP_API_KEY"), timeout=60, jpeg_quality=a.jpeg or None)
    try:
        print(f"Server {a.url}: {client.health()}")         # before anything moves
    except PoseError as e:
        raise SystemExit(f"{e}\nSee README.md, 'Connection'.")
    return client


def main(argv=None):
    ap = make_parser(__doc__)
    ap.add_argument("--move", action="store_true", help="home, close the gripper, capture pose; asks first")
    ap.add_argument("--out", default=os.path.join(aruco.TEST_DIR, "foundationpose_out"))
    a = ap.parse_args(argv)
    client = connect_server(a)
    T_cam2ee = aruco.load_calibration(aruco.LOADED_T_CAM2EE)

    print(f"Connecting to Robot ({aruco.HOSTNAME})...")
    panda = panda_py.Panda(aruco.HOSTNAME)
    if a.move:
        input(">>> THE ROBOT WILL MOVE home, close the gripper, and go to the capture pose. "
              "Enter = go, Ctrl-C = stop: ")
        if not (aruco.go_home(panda) and aruco.move_to_capture_pose(panda, aruco.X_OFFSET, aruco.Z_OFFSET)):
            return
        time.sleep(0.5)

    camera = Camera()
    tracker = None
    try:
        tracker = ObjectPose(a, client, camera, panda, T_cam2ee)
        run(tracker)
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        if tracker is not None and tracker.info is not None:
            try:
                client.remove_object(NAME)
            except PoseError:
                pass


if __name__ == "__main__":
    main()
