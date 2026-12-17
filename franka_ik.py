"""Start-pose inverse kinematics shared by the simulation and the real FR3.

The SAME file lives on both computers:
  sim:   ~/mujoco_playground/active_proppush/data_collection/franka_ik.py
  robot: ~/fr3_ws/active_proppush/franka_ik.py
Keep the two copies identical.

Solver: panda-py's analytic IK (panda_py.ik, panda_py.ik_full). The rule that
picks one solution is fixed and the same on both sides:
  candidates  panda_py.ik(T, q_ref, q_ref[6]), plus panda_py.ik_full(T, q_ref, q7)
              for q7 in Q7_GRID (4 solution branches each), as the robot's
              earlier solve_ik_robust
  kept        no NaN, inside JOINT_LIMITS, and the pose at the candidate equals
              T within POS_TOL / ROT_TOL (panda_py.ik returns a wrong pose for
              about 2-3 % of reachable targets; seen on panda-python 1.1.1)
  chosen      the kept candidate closest to q_ref (Euclidean norm in joint space)
q_ref is the FIXED reference REF_Q (Franka's ready pose), not the arm's
current joints. So the posture for a given target does not depend on
where the arm was before.

End-effector convention (measured on panda-python 1.1.1): panda_py.fk puts the
end effector 0.1030 m along the flange z axis, but panda_py.ik expects it at
0.1034 m (libfranka's default Franka Hand F_T_EE). ik_pose() is panda_py.fk
corrected by that offset (EE_DZ, measured at import), i.e. the frame
panda_py.ik inverts and libfranka's O_T_EE with the default Desk settings.
"""

import numpy as np
import panda_py

# The fixed reference posture: Franka's ready pose, i.e. where
# panda.move_to_start() puts the arm before the first push of a session (so the
# first real push of a session already used this choice). NOT consts.PUSHSET_Q:
# PUSHSET_Q_V1 holds the hand with its x axis UP (x_dir = +1), the pushes use
# x_dir = -1 (x axis down), so every push posture is ~3 rad (joint norm) away
# from it and it is a poor reference.
REF_Q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2,
                  np.pi / 4])
# q7 values searched with ik_full (the robot's earlier solve_ik_robust).
Q7_GRID = np.linspace(-2.8, 2.8, num=20)
# Joint limits [rad]: the tighter of Menagerie fr3v2.xml and the FR3 values in
# sysid_real.py. CHECK against the FR3 v2.1 datasheet.
JOINT_LIMITS = np.array([
    [-2.7437, 2.7437],
    [-1.7837, 1.7837],
    [-2.9007, 2.9007],
    [-3.0421, -0.1518],
    [-2.8065, 2.8065],
    [0.5445, 4.5169],
    [-3.0159, 3.0159],
])
POS_TOL = 1e-4  # m
ROT_TOL = 1e-3  # rad
READY_Q = REF_Q.copy()


def _tz(dz):
  t = np.eye(4)
  t[2, 3] = dz
  return t


def _measure_ee_dz() -> float:
  """Offset along the EE z axis between panda_py.fk's end effector and the one
  panda_py.ik inverts (0.0004 m on panda-python 1.1.1)."""
  t = np.asarray(panda_py.fk(READY_Q), float).reshape(4, 4)
  q = np.asarray(panda_py.ik(t, q_init=READY_Q, q_7=READY_Q[6]), float).ravel()
  t2 = np.asarray(panda_py.fk(q), float).reshape(4, 4)
  e = t[:3, :3].T @ (t2[:3, 3] - t[:3, 3])
  if abs(e[0]) > 1e-6 or abs(e[1]) > 1e-6:
    raise RuntimeError(f"panda_py fk/ik mismatch not along EE z: {e}")
  return float(-e[2])


EE_DZ = _measure_ee_dz()


def ik_pose(q) -> np.ndarray:
  """4x4 end-effector pose in the base frame, in panda_py.ik's convention."""
  t = np.asarray(panda_py.fk(np.asarray(q, float)), float).reshape(4, 4)
  return t @ _tz(EE_DZ)


def pose_error(t_a, t_b) -> tuple[float, float]:
  """(position error [m], rotation angle [rad]) between two 4x4 poses."""
  dp = float(np.linalg.norm(t_a[:3, 3] - t_b[:3, 3]))
  r = t_a[:3, :3].T @ t_b[:3, :3]
  ang = float(np.arccos(np.clip(0.5 * (np.trace(r) - 1.0), -1.0, 1.0)))
  return dp, ang


def candidates(target, q_ref) -> list[np.ndarray]:
  """All analytic solutions tried for target (NaN ones dropped)."""
  q_ref = np.asarray(q_ref, float).ravel()
  out = []
  q = panda_py.ik(target, q_init=q_ref, q_7=float(q_ref[6]))
  if q is not None:
    out.append(np.asarray(q, float).ravel())
  for q7 in Q7_GRID:
    for sol in np.asarray(panda_py.ik_full(target, q_init=q_ref, q_7=float(q7))):
      out.append(np.asarray(sol, float).ravel())
  return [s for s in out if s.shape == (7,) and not np.isnan(s).any()]


def solve(target, q_ref=REF_Q) -> np.ndarray | None:
  """The kept candidate closest to q_ref, or None. target: 4x4 O_T_EE."""
  target = np.asarray(target, float).reshape(4, 4)
  q_ref = np.asarray(q_ref, float).ravel()
  lo, hi = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
  kept = []
  for s in candidates(target, q_ref):
    if np.any(s < lo) or np.any(s > hi):
      continue
    dp, dr = pose_error(ik_pose(s), target)
    if dp <= POS_TOL and dr <= ROT_TOL:
      kept.append(s)
  if not kept:
    return None
  return min(kept, key=lambda s: float(np.linalg.norm(s - q_ref)))


def fingerprint() -> str:
  """Hash of the solutions for 50 fixed targets: equal on both computers if
  panda-py and this file behave the same there."""
  import hashlib  # pylint: disable=g-import-not-at-top
  rng = np.random.default_rng(0)
  sols = []
  for _ in range(50):
    q = REF_Q + rng.uniform(-0.6, 0.6, 7)
    s = solve(ik_pose(q))
    sols.append(np.full(7, np.nan) if s is None else s)
  return hashlib.sha1(np.round(np.array(sols), 6).tobytes()).hexdigest()[:12]


if __name__ == "__main__":
  print(f"panda_py EE offset fk -> ik: {EE_DZ * 1000:.3f} mm")
  q = solve(ik_pose(REF_Q))
  print(f"solve(ik_pose(REF_Q)) - REF_Q: {np.round(q - REF_Q, 9)}")
  print(f"fingerprint (compare between the two computers): {fingerprint()}")
