# Sequential pushes: `collect_seq_push.py`

Collects several pushes of one object on the real robot, for SeqPhyPush and for active pushing later.
Settings: `consts_seq_push.py`. Data: `data_seq/`.

```
mark object -> measure pose and table -> check all 4 faces -> policy chooses -> you confirm (y)
     ^                                                                              |
     |                                                          creep + rest + push 1.0 s + retreat
     +---------- next push, or the episode ends  <---- save <---- measure pose again
```

## Run

    export FP_API_KEY=...            # the key of the FoundationPose server
    cd ~/fr3_ws/active_proppush
    python collect_seq_push.py --mass 1.011 --surface woodrough --dry_run     # plans, never pushes
    python collect_seq_push.py --mass 1.011 --surface woodrough

Without `--mass` / `--surface` the program asks. Use one run per object, mass and surface.

| Key | Action |
|---|---|
| `p` | plan the next push; then `y` push, `0`-`3` another face, other key cancel |
| `e` | end the episode |
| `r` | new first image (also ends the episode) |
| `g` | open / close the gripper; ends the episode |
| `q` | quit |

`GRIPPER` (or `--gripper`): `closed` (default) or `opened`. The simulated data and the models are for a closed gripper only.
The script checks the finger width after every command and before every push (at most 3 mm = closed), tries again, and stops if the
gripper is not in the selected state. The width is saved (`gripper_width_m`). If the printed width is wrong: `--home_gripper`.

`POLICY` (or `--policy`): `sim` = the rule of the simulated data (default), `random`, `least_pushed`, `ask`; see `consts_seq_push.py`.
With `sim` the choice has no chance in it (`propensity` = 1). For learning a push policy later, also collect sessions with `random`.

An episode also ends by itself: the object left the area (`left_area`, the only `terminal` end), `n_max` pushes,
moved by hand (more than 10 mm or 3 deg), no push possible, robot stopped, object not found again.

## Lost connection (`communication_constraints_violation`)

The robot stops when it misses too many control packets. This is not a collision. The script asks, clears the error, lifts the hand
and goes back to the capture pose. If the object was not touched, the episode goes on; else it ends (`connection_lost`). The push that
was interrupted is kept as `push_NN_aborted_<time>/` and is not in `pushes.csv`: do not use it as a push. After any other stop, for
example a collision, the script ends as before.

## Wrong size

Before a push the script compares the height in `OBJECTS` with the depth image. If they differ by more than 20 mm it asks before it
goes on: measure the object and correct `size`. A wrong height puts FoundationPose at a wrong height and tilts it.

## Files

| File | Content |
|---|---|
| `data_seq/pushes.csv` | one row per push of all sessions; `folder` leads to the files |
| `.../ep_*/episode.json` | object, true mass and friction, seed, policy, all settings, calibration, how the episode ended |
| `.../push_NN/push.json` | `before`, `candidates` (4 faces: possible or `reason`, contact, joints, distance to table), `decision` (policy, propensity), `action`, `after`, `result` |
| `.../push_NN/push.csv` | 100 steps of 10 ms of the push; `in_window` = 1: the 60 steps for the model; `v_local_z` = velocity along the push |
| `.../push_NN/signals.npz` | every step of creep, rest, push, retreat (`phase` 0-3): `q dq q_target tau_J tau_ext F_ext_base F_ext_ee T_ee J M coriolis gravity` |
| `.../push_NN/{before,after}_{color,depth}.png` | camera images; the depth unit (`depth_scale`) and `K` are in `episode.json` |

SeqPhyPush needs per push: `v_local_z` in the window, `alpha_deg`, and `p_x p_y p_z` (hand position at the push start).

Active pushing, per push: state = all pushes before and `before`; action = `alpha_deg`, `lateral_m`; valid actions = `candidates` with
`possible`; probability of the action = `propensity` (empty if you chose the face); next state = `after`; `terminal`.
The reward is not stored: compute it later from the estimates.

`F_ext_*` and `tau_ext` are libfranka's estimates from the joint torques, not a force sensor.
