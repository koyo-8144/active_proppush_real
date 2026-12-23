"""Geometry of one SeqPhyPush episode step: no simulator, numpy only.

Explainer section 8a. Per push, from the current object pose:
  1. candidate bearings theta (yaw policy "face" or "free"),
  2. random offsets: lateral delta_perp (perpendicular to the push) and height delta_z,
  3. geometric filter: EE start, EE end and object end inside the safe box B,
then the collector solves IK lazily, on the candidates in random order, and stops at
the first one that IK reaches (collect_episodes.py).

Conventions (as phypush_mujoco / collect.py)
  theta (deg)   push BEARING: direction from the object centre to the EE start point,
                in the robot base frame. The object travels along theta + 180 deg.
                theta is the SeqPhyPush push angle alpha_t.
  cube yaw      object yaw in the base frame (deg). For a square push the cube yaw
                equals theta modulo 90 deg (collect.py: cube yaw = theta, aligned).
  yaw offset    phi = wrap45(cube_yaw - theta): 0 = square on the face.
  u(theta)      (cos theta, sin theta): object centre -> EE start.
  n(theta)      (-sin theta, cos theta): lateral, perpendicular to the push.

Every random draw here is independent of the object's mass and friction, so the
start position p_t cannot carry information about theta = (m, mu) (explainer step 2).

Single source of the defaults: PlanConfig and EPISODE_DEFAULTS below. collect_episodes.py
takes its --ep_* flag defaults from them, and export_widget_params.py writes them into the
explainer's 8a widget (test_episode_plan.py fails if the page is out of date).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np


# ---------------------------------------------------------------------------
# angles
# ---------------------------------------------------------------------------
def wrap180(a):
    """Angle(s) in degrees wrapped to (-180, 180]."""
    a = np.asarray(a, float)
    w = (a + 180.0) % 360.0 - 180.0
    w = np.where(w == -180.0, 180.0, w)
    return float(w) if w.ndim == 0 else w


def wrap_half(a, period):
    """Angle(s) in degrees wrapped to (-period/2, period/2]; period 90 for a cube."""
    a = np.asarray(a, float)
    h = 0.5 * period
    w = (a + h) % period - h
    w = np.where(w == -h, h, w)
    return float(w) if w.ndim == 0 else w


def u_vec(theta_deg):
    t = math.radians(theta_deg)
    return np.array([math.cos(t), math.sin(t)])


def n_vec(theta_deg):
    t = math.radians(theta_deg)
    return np.array([-math.sin(t), math.cos(t)])


# ---------------------------------------------------------------------------
# safe workspace box B
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Box:
    """Axis-aligned box in the base frame (m). Default: explainer 8a decision."""
    xmin: float = 0.25
    xmax: float = 0.55
    ymin: float = -0.20
    ymax: float = 0.20

    def contains(self, p, margin=0.0):
        p = np.asarray(p, float)
        return bool(self.xmin + margin <= p[0] <= self.xmax - margin
                    and self.ymin + margin <= p[1] <= self.ymax - margin)

    @property
    def centre(self):
        return np.array([0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax)])

    @property
    def half(self):
        return np.array([0.5 * (self.xmax - self.xmin), 0.5 * (self.ymax - self.ymin)])


def normalise_p(p, box: Box, z_centre: float, z_half: float):
    """p~ = (p - c_B) / h_B (explainer section 0). z has its own centre and half-width
    (the box is planar): by default the push-height range."""
    p = np.asarray(p, float)
    c = np.array([*box.centre, z_centre])
    h = np.array([*box.half, z_half])
    return (p - c) / h


# ---------------------------------------------------------------------------
# settings of the planner
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class PlanConfig:
    box: Box = dataclasses.field(default_factory=Box)
    yaw_policy: str = "face"            # face | free
    angle_range: tuple = (0.0, 180.0)   # |theta| range (deg): all bearings, so all 4 faces
                                        # (PhyPush used 54-126: only the two faces along +-y);
                                        # lazy IK drops what the arm cannot reach
    face_period: float = 90.0           # cube: faces every 90 deg
    face_tol: float = 0.0               # face: theta = yaw + k*90 + U(-tol, tol) (deg)
    n_free: int = 12                    # free: bearings drawn per push
    max_yaw_offset: float = 15.0        # free: |phi| limit (deg)
    lateral_range: tuple = (-0.01, 0.01)   # delta_perp (m)
    dz_max: float = 0.02                # delta_z ~ U(-h, h), h = dz_half() <= dz_max (m)
    dz_mode: str = "episode"            # episode: one delta_z per episode, kept for all its
                                        # pushes (as on the real robot); push: a new draw per push
    travel: float = 0.08                # EE travel per push (m): TARGET_VEL * PUSH_DURATION
    r_est: float = 0.085                # object centre -> EE start, for the box check (m)
    margin: float = 0.0                 # extra margin inside B (m)
    box_for: str = "all"                # all: EE start, EE end and object end inside the box;
                                        # object: only the object centre, before and after the
                                        # push (the area that the camera of the real robot sees);
                                        # object_start: only the object centre BEFORE the push. A
                                        # push may move it out of the box (then the episode ends),
                                        # but pushes that keep it inside are tried first
    start_margin: float = 0.05          # episode start: object centre this far inside B (m)
    start_yaw_range: tuple = (-180.0, 180.0)   # episode start yaw (deg): the full circle
    start_tries: int = 50               # resample the start until one push fits (0 = no check)
    choice: str = "faces"               # order of the lazy-IK candidates: faces | centre | random
    # push-height clamp (m, absolute z): above the table, below the tipping height
    table_top: float = 0.001
    obj_height: float = 0.15
    obj_width: float = 0.15             # along the push, for the tipping bound
    z_com: float = 0.076                # CoM height (push height with --push_z=com)
    z_clear_min: float = 0.02           # EE push point at least this far above the table
    z_top_margin: float = 0.02          # and this far below the object top
    tip_safety: float = 0.8             # h <= tip_safety * w / (2 mu_max)
    obj_half: tuple = None              # box with two widths: (SX/2, SY/2); the box check then
                                        # uses the half width of the pushed face (None: r_est)
    r_extra: float = 0.01               # EE start = half width along the push + this (m)
    mu_max: float = 0.625               # top of the mu range: the clamp must not use the
                                        # true mu, or p_z would carry information about mu

    def r_start(self, theta_deg, yaw_deg):
        """Object centre -> EE start (m) for the box check, for the face that is pushed."""
        if self.obj_half is None or self.face_period <= 0 or yaw_deg is None:
            return self.r_est
        return self.obj_half[face_index(theta_deg, yaw_deg, self.face_period) % 2] + self.r_extra

    def dz_half(self):
        """Half-width h of the push-height draw: delta_z ~ U(-h, h), symmetric about the
        CoM. h = min(dz_max, distance from z_com to each clamp limit), so a clamp that is
        closer on one side shrinks both sides instead of cutting one."""
        lo, hi = self.dz_bounds()
        return max(0.0, min(self.dz_max, -lo, hi))

    def dz_bounds(self):
        """(lo, hi) of delta_z (m) relative to z_com, from the three clamps.
        Quasi-static tipping: a box of width w tips when the push height h above the
        table exceeds about w / (2 mu); a rough bound, to be checked in sim."""
        lo = self.table_top + self.z_clear_min - self.z_com
        h_tip = self.tip_safety * self.obj_width / (2.0 * self.mu_max)
        hi = min(self.table_top + h_tip, self.table_top + self.obj_height - self.z_top_margin) - self.z_com
        return lo, hi


# ---------------------------------------------------------------------------
# one push: candidates and geometry
# ---------------------------------------------------------------------------
def push_points(c, theta_deg, r, travel, lateral):
    """EE start, EE end and object end (2-D, base frame) for a push from bearing theta.
    The object is assumed to move as far as the EE (A2, no slip)."""
    c = np.asarray(c, float)
    u, n = u_vec(theta_deg), n_vec(theta_deg)
    ee0 = c + r * u + lateral * n
    ee1 = ee0 - travel * u
    c1 = c - travel * u
    return ee0, ee1, c1


def geometric_ok(c, theta_deg, cfg: PlanConfig, lateral=0.0, yaw_deg=None, poke=0.0):
    """poke: distance (m) the object is moved before the push starts (see collect_episodes.py)."""
    pts = push_points(c, theta_deg, cfg.r_start(theta_deg, yaw_deg), cfg.travel + poke, lateral)
    if cfg.box_for == "object":
        pts = (np.asarray(c, float), pts[2])
    elif cfg.box_for == "object_start":
        pts = (np.asarray(c, float),)
    return all(cfg.box.contains(p, cfg.margin) for p in pts)


def candidate_bearings(yaw_deg, cfg: PlanConfig, rng):
    """[(theta, yaw_offset)] before the geometric filter (deg).
    face: theta = yaw + k*period (+ U(-tol, tol)), k = 0..3, kept if |theta| is in
          angle_range. A cube offers at most 4 square-on directions; with the
          default range at most 2 of them fall inside it. A round object (period 0)
          is square-on from every bearing: n_free bearings as for free, offset 0.
    free: n_free bearings with |theta| ~ U(angle_range), random sign, kept if the face
          is at most max_yaw_offset from square."""
    lo, hi = cfg.angle_range
    out = []
    if cfg.yaw_policy == "face" and cfg.face_period <= 0:
        mags = rng.uniform(lo, hi, cfg.n_free)
        signs = rng.choice([-1.0, 1.0], cfg.n_free)
        out = [(float(th), 0.0) for th in mags * signs]
    elif cfg.yaw_policy == "face":
        k_max = int(round(360.0 / cfg.face_period)) if cfg.face_period > 0 else 0
        for k in range(k_max):
            jit = rng.uniform(-cfg.face_tol, cfg.face_tol) if cfg.face_tol > 0 else 0.0
            th = wrap180(yaw_deg + k * cfg.face_period + jit)
            if lo <= abs(th) <= hi:
                out.append((th, wrap_half(yaw_deg - th, cfg.face_period)))
    elif cfg.yaw_policy == "free":
        mags = rng.uniform(lo, hi, cfg.n_free)
        signs = rng.choice([-1.0, 1.0], cfg.n_free)
        for th in mags * signs:
            off = wrap_half(yaw_deg - th, cfg.face_period) if cfg.face_period > 0 else 0.0
            if abs(off) <= cfg.max_yaw_offset:
                out.append((float(th), float(off)))
    else:
        raise ValueError(f"yaw_policy must be face or free, got {cfg.yaw_policy!r}")
    return out


def face_index(theta_deg, yaw_deg, period=90.0):
    """Which face of the object a push from bearing theta hits: 0..3 in the object's
    own frame (face k has its outward normal at yaw + k*period). A round object (period
    0) has one face, 0."""
    if period <= 0:
        return 0
    n = int(round(360.0 / period))
    return int(round(wrap180(theta_deg - yaw_deg) / period)) % n


def episode_dz(cfg: PlanConfig, rng):
    """delta_z of one episode (dz_mode "episode"): U(-h, h), drawn once at the episode start."""
    h = cfg.dz_half()
    return float(rng.uniform(-h, h))


def plan_candidates(c, yaw_deg, cfg: PlanConfig, rng, face_counts=None, dz=None, poke=0.0, reach=None):
    """Candidates of the next push that pass the geometric filter, in the order the
    collector tries them with lazy IK. Each candidate: dict(theta, yaw_offset, lateral,
    dz, d_centre, face). Also returns the count before the filter, for the log.
    dz: the episode's delta_z (dz_mode "episode"); None draws a new delta_z per candidate
    (dz_mode "push"). delta_perp is always a new draw per candidate.
    poke: see geometric_ok. reach: function (candidate) -> bool, an extra filter (the arm's reach).
    Order (cfg.choice):
      faces   the face pushed least often so far in this episode first (face_counts,
              one count per face), then centre; so all faces get pushed
      centre  the push whose object end is nearest the box centre first (keeps the
              object in B, so episodes last longer)
      random
    Ties keep a random order."""
    raw = candidate_bearings(yaw_deg, cfg, rng)
    h = cfg.dz_half()
    out = []
    for th, off in raw:
        lat = float(rng.uniform(*cfg.lateral_range))
        dz_k = float(rng.uniform(-h, h)) if dz is None else float(dz)
        if geometric_ok(c, th, cfg, lat, yaw_deg, poke):
            c1 = push_points(c, th, cfg.r_est, cfg.travel + poke, lat)[2]
            cand = dict(theta=float(th), yaw_offset=float(off), lateral=lat, dz=dz_k,
                        d_centre=float(np.linalg.norm(c1 - cfg.box.centre)),
                        leaves=not cfg.box.contains(c1),
                        face=face_index(th, yaw_deg, cfg.face_period))
            if reach is None or reach(cand):
                out.append(cand)
    out = [out[i] for i in rng.permutation(len(out))]
    counts = face_counts if face_counts is not None else [0] * 4
    if cfg.choice == "faces":
        out.sort(key=lambda k: (counts[k["face"]], k["d_centre"]))   # stable sort
    elif cfg.choice == "centre":
        out.sort(key=lambda k: k["d_centre"])
    elif cfg.choice != "random":
        raise ValueError(f"choice must be faces, centre or random, got {cfg.choice!r}")
    if cfg.box_for == "object_start":
        out.sort(key=lambda k: k["leaves"])                # stable: a push out of the box comes last
    return out, len(raw)


def start_pose(cfg: PlanConfig, rng, dz=None, poke=0.0, reach=None):
    """Random initial pose of an episode: object centre uniform in B shrunk by
    start_margin, yaw uniform over start_yaw_range (default the full circle);
    redrawn (up to start_tries times) until at least one push passes the geometric
    filter, so no episode is born without a feasible push. The check uses its own
    random stream, so the accepted pose does not shift the plan's draws.
    reach(c, yaw, candidate) -> bool: with it, at least one push must also be reachable."""
    b = cfg.box
    m = cfg.start_margin
    for _ in range(max(cfg.start_tries, 1)):
        x = rng.uniform(b.xmin + m, b.xmax - m)
        y = rng.uniform(b.ymin + m, b.ymax - m)
        yaw = rng.uniform(*cfg.start_yaw_range)
        c = np.array([x, y])
        if cfg.start_tries <= 0:
            break
        probe = np.random.default_rng(int(rng.integers(2**63)))
        r = None if reach is None else (lambda k, c=c, yaw=yaw: reach(c, yaw, k))
        if plan_candidates(c, yaw, cfg, probe, dz=dz, poke=poke, reach=r)[0]:
            break
    return c, float(yaw)


# ---------------------------------------------------------------------------
# random object size (one draw per episode)
# ---------------------------------------------------------------------------
def draw_dims(kind, dim_min, dim_max, ok, rng, tries=10000):
    """Object dimensions (m, rounded to 0.1 mm), each uniform between its limits and
    independent; redrawn until ok(dims) (the push-height clamps, see size_ok).
    box: (SX, SY, SZ), or a cube if dim_min has one value; cyl: (DIAMETER, HEIGHT)."""
    lo, hi = np.asarray(dim_min, float), np.asarray(dim_max, float)
    n = {"box": 3, "cyl": 2}[kind]
    if kind == "box" and lo.shape == (1,) and hi.shape == (3,) and np.ptp(hi) == 0:      # a cube
        for _ in range(tries):
            e = round(float(rng.uniform(lo[0], hi[0])), 4)
            if ok((e, e, e)):
                return e, e, e
        raise ValueError(f"no feasible cube between {dim_min} and {dim_max}")
    if lo.shape != (n,) or hi.shape != (n,) or (lo > hi).any():
        raise ValueError(f"{kind}: need {n} limits with min <= max, got {dim_min}, {dim_max}")
    for _ in range(tries):
        d = np.round(rng.uniform(lo, hi), 4)
        if ok(d):
            return tuple(float(v) for v in d)
    raise ValueError(f"no feasible {kind} size between {dim_min} and {dim_max}")


def size_ok(cfg: PlanConfig, dz_min):
    """The object can be pushed at its CoM height +- dz_min: high enough for the arm to
    clear the table, low enough not to tip (for its narrower width), below its top."""
    lo, hi = cfg.dz_bounds()
    return min(-lo, hi) >= dz_min - 1e-9


def height_ok(cfg: PlanConfig, h):
    """The object can be pushed at height h (m above the table): far enough below its top, and
    below the tipping height of its narrower width at mu_max."""
    return h <= min(cfg.obj_height - cfg.z_top_margin,
                    cfg.tip_safety * cfg.obj_width / (2.0 * cfg.mu_max)) + 1e-9


# ---------------------------------------------------------------------------
# episode-level defaults (collect_episodes.py flags) and the widget export
# ---------------------------------------------------------------------------
EPISODE_DEFAULTS = dict(
    nmax=10,                 # N_max pushes per episode
    min_pushes=2,            # an episode with fewer pushes is unusable
    max_ik_tries=8,          # lazy IK: candidates tried per push
    max_tilt=5.0,            # end the episode if the cube tilts more (deg)
    mass_range=(0.05, 5.0),  # kg, uniform per episode (= collect.py default)
    mu_range=(0.15, 0.625),  # uniform per episode (= collect.py default)
    obj="cube, 0.15 m edge, uniform density",
)


def widget_params(cfg: PlanConfig | None = None, ep: dict | None = None):
    """Every parameter the 8a widget shows and uses, from the code defaults."""
    cfg = cfg or PlanConfig()
    ep = dict(EPISODE_DEFAULTS, **(ep or {}))
    b = cfg.box
    lo, hi = cfg.dz_bounds()
    return dict(
        obj=ep["obj"], obj_width=cfg.obj_width, obj_height=cfg.obj_height,
        mass_range=list(ep["mass_range"]), mu_range=list(ep["mu_range"]),
        box=dict(xmin=b.xmin, xmax=b.xmax, ymin=b.ymin, ymax=b.ymax),
        c_B=[round(v, 6) for v in b.centre.tolist()], h_B=[round(v, 6) for v in b.half.tolist()],
        start_margin=cfg.start_margin, start_yaw_range=list(cfg.start_yaw_range),
        start_tries=cfg.start_tries, yaw_policy=cfg.yaw_policy, angle_range=list(cfg.angle_range),
        face_tol=cfg.face_tol, n_free=cfg.n_free, max_yaw_offset=cfg.max_yaw_offset,
        choice=cfg.choice, max_ik_tries=ep["max_ik_tries"],
        lateral_range=list(cfg.lateral_range), dz_max=cfg.dz_max, dz_half=round(cfg.dz_half(), 6),
        dz_mode=cfg.dz_mode,
        dz_clamp=[round(lo, 6), round(hi, 6)], z_com=cfg.z_com, table_top=cfg.table_top,
        z_clear_min=cfg.z_clear_min, z_top_margin=cfg.z_top_margin, tip_safety=cfg.tip_safety,
        mu_max=cfg.mu_max, travel=cfg.travel, r_est=cfg.r_est, margin=cfg.margin,
        nmax=ep["nmax"], min_pushes=ep["min_pushes"], max_tilt=ep["max_tilt"],
    )
