"""Checks the shared start-pose IK on the real robot. The arm does NOT move.

Run from ~/fr3_ws:
    python -m active_proppush.check_ik

1. franka_ik self-test and fingerprint: the fingerprint must be the same as
   `python franka_ik.py` prints on the sim computer (same panda-py behaviour).
2. Frame check (also the hand-mount check): libfranka's O_T_EE (with the Desk
   end-effector settings) against franka_ik.ik_pose(q) (panda-py kinematics with
   the default Franka Hand, which is also the simulation's hand frame + 0.1034 m).
   Both errors should be ~0 (< 0.5 mm, < 0.1 deg).
3. The IK posture for every push angle of consts MANUAL_A0, with the new rule
   ("ready") and the earlier one ("current", from where the arm is now).
"""
import numpy as np

import panda_py

from . import franka_ik
from .collect_multi_angle_data import MANUAL_A0, get_pose_from_actions, solve_ik_robust
from .consts import HOSTNAME


def main():
    print(f"panda_py EE offset fk -> ik: {franka_ik.EE_DZ * 1000:.3f} mm")
    print(f"fingerprint: {franka_ik.fingerprint()}  (compare with the sim computer)")

    panda = panda_py.Panda(HOSTNAME)
    st = panda.get_state()
    q = np.asarray(st.q, float)[:7]
    t_lf = np.asarray(st.O_T_EE, float).reshape(4, 4, order="F")
    t_pp = franka_ik.ik_pose(q)
    dp, dr = franka_ik.pose_error(t_lf, t_pp)
    print(f"\nq now {np.round(q, 3).tolist()}")
    print(f"O_T_EE (libfranka) vs franka_ik.ik_pose(q): {dp * 1000:.3f} mm, "
          f"{np.degrees(dr):.3f} deg  -> {'OK' if dp < 5e-4 and dr < np.radians(0.1) else 'CHECK Desk end-effector settings'}")

    print("\nangle  rule     q (rad)                                         |q - ready|")
    for a0 in MANUAL_A0:
        pose = get_pose_from_actions(a0, 0.0, -1)
        for ref in ("ready", "current"):
            s = solve_ik_robust(pose, q, ref)
            if s is None:
                print(f"{a0 * 180:+5.0f}  {ref:7s}  unreachable")
                continue
            s = s.ravel()
            print(f"{a0 * 180:+5.0f}  {ref:7s}  {np.round(s, 2).tolist()}  "
                  f"{np.linalg.norm(s - franka_ik.REF_Q):.2f}")


if __name__ == "__main__":
    main()
