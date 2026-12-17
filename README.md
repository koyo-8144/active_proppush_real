# active_pushing/ — when to stop pushing, and does choosing the angle help? (real data only)

Task spec: `claude/SESSION_HANDOFF_active_pushing.md` (project docs).
Inputs: the per-push estimate files `real_detailed_<variant>_from_data_cube_closed_gripper_multi_angle_mjx__noisy_<backend>.csv`
in `phypush/results/real_eval/manual_multi_angle/gripper_closed/`, for
`vel_only`, `vel_manip_cond`, `vel_dirmanip_cond` × `transformer` (PhyPush) / `diffusion` (ProPPush).
No simulation and no model inference: everything here works on the saved estimates.

## Run commands

```bash
cd ~/mujoco_playground_ap/active_pushing
source ../.venv/bin/activate          # torch is not needed; numpy/pandas/scipy/matplotlib are

python decompose_error.py             # step 1: bias vs scatter            -> results/decompose/
python replay_sessions.py             # step 2: replayed push sessions     -> results/replay/
python proppush_fusion.py             # step 3: ProPPush interval fusion   -> results/fusion/
python summary.py                     # step 4: one table + figure         -> results/summary/
python bias_band.py                   # step 6: is the bias-aware band honest? -> results/bias_band/ (~20 s)
python bias_band.py --split 5/4       # same, other calibration/test split sizes; --split none skips the splits
python stopping_sequences.py          # step 5: push-by-push stopping demo -> results/sequences/  (about 4 min per model)
#   python stopping_sequences.py --variant vel_manip_cond --backend transformer      # one model only
#   python stopping_sequences.py --config cube0.922-rubber_0.4334 --nseq 10          # chosen configurations
#   python stopping_sequences.py --tau-m 0.1 --tau-mu 0.15 --n0 3                     # own tau per quantity
#   python stopping_sequences.py --no-figures                                         # csv + report only (seconds)

# options shared by all scripts
#   --detail-dir DIR   folder with the real_detailed_*.csv files (default: ../phypush/results/real_eval/...)
#   --out DIR          results root (default: ./results)
# replay_sessions.py:  --R 200 (random orders per config)  --nboot 1000  --taus 0.05 0.1 0.15 0.2  --n0 3
# proppush_fusion.py:  --npz PATH  use the cached ProPPush samples (posterior_samples_n100.npz) instead of
#                      the CSV interval columns; the script prints the npz keys and stops if it cannot
#                      find a (push, sample, 2) array plus push identifiers.
```

## Files

| file | purpose |
|---|---|
| `ap_common.py` | Shared code. Paths; the input folder is found relative to this file (`../phypush/results/real_eval/manual_multi_angle/gripper_closed/`), so the repo root name (`mujoco_playground_ap`) does not matter; `load_detail(variant, backend)` → tidy frame with log estimates and log errors for mass `m`, friction `mu` and friction force `F = m·μ`; bad-push exclusion (`cube0.599-rubber_0.4334` at −126°); object/config parsing from the config name; bootstrap over whole objects; Spearman with object-bootstrap CI; text box for figures. Imports `../phypush/configs.py` only for `G` and the real-object ranges (`REAL_M_RANGE` 1.769 kg, `REAL_MU_RANGE` 0.2754, `REAL_FRIC_RANGE` 8.09 N); `nrmse_pct(q, log_est, log_true)` = 100·\|est − true\| / range, the same per-push "NRMSE" as `phypush/make_real_tables.py` (NRMSE_MODE=range). Does not import `latent_analysis/la_common.py`. |
| `decompose_error.py` | Handoff §3.1. For every variant × backend × quantity: √MSE, bias RMS `B`, scatter RMS `S`, share `B²/MSE`, plus a small-sample–corrected bias `B_adj² = B² − mean(σ_o²)/K` (the per-config mean still carries σ²/K of scatter). Per-config `b_o`, `σ_o`; per-angle `σ_a`, `β_a` with object-bootstrap CIs, and per-angle mean \|% error\| vs the true value (`mape`, `mpe` in `per_angle.csv`); `nrmse` column = make_real_tables NRMSE per angle; `angle_offsets.png` circles the best (green) and worst (red) angle by NRMSE and prints it; `report.txt` lists best/worst by NRMSE and by relative %. Writes `decompose_summary.csv`, `per_config.csv`, `per_angle.csv`, `report.txt`, `decompose.png`, `angle_offsets.png`. **Per configuration:** `per_config.csv` also has `nrmse_push_mean` (make_real_tables NRMSE over all pushes = `NRMSE_TOP_ONLY=0`), `nrmse_push_best` (= its Top-1 cell; needs the truth), `nrmse_avg_all` (estimate averaged over all pushes = bias floor), `bias_pct`; `per_config/<variant>_<backend>.png` = every push's signed % error per configuration with the all-push average. |
| `replay_sessions.py` | Handoff §3.2–3.5. Replays R random push orders per config (same orders for every policy). Policies: `random`; `lowscatter` (angles in order of training-object scatter σ_a, weighted mean w=1/σ_a²); `anglebias` (subtract training-object angle offset β_a); `masscorr` (mass only: log-space correction ln m = a + b ln m̂ + c ln μ̂ fitted on the other 8 objects, then averaged); `accfirst` (handoff 3.4 policy 4: angles in order of accuracy against the truth on the other 8 objects, r_a² = mean e², plain mean) and `accfirst_x` (r_a from other objects AND other surfaces). Policy 5 `topk`/`topk_x`: only the k most accurate angles, k chosen on the training objects; compared with all pushes and with random order at the same k → `topk.csv`, `topk_summary.csv`, a section in each `report.txt` and in `summary_report.txt`. All fits are leave-one-object-out. Takes about 3.5 min. Stopping: SE rule with finite-population factor (as in the handoff), the same rule without it (what a robot would use for new pushes), and joint (m, μ) rules "both precise" and "ellipse". Metrics: error curve E(n) vs floor B (each random-order point labelled with the make_real_tables NRMSE of the averaged estimate, column `nrmse_pct` in curves.csv; relative error 100·\|est/true − 1\| in `pct_abs`), E[n*], E*, coverage of ±2·SE, ρ(SE*, \|ē*\|), variant disagreement ρ(D_o, \|b_o\|). Writes `results/replay/<variant>_<backend>/` (curves.csv, stopping.csv, report.txt, figures) and `results/replay/disagreement.csv`. **Per configuration:** `per_config_curves.csv` (E, NRMSE, rel% after n pushes, 10–90 % over orders, every policy), `per_config_stopping.csv` (n*, error and coverage at the stop, every tau/rule), `per_config_report.txt`, `per_config_{m,mu,F}.png` (9 objects × 3 surfaces grid); all runs together in `results/replay/per_config_*_all.csv`.  |
| `proppush_fusion.py` | Handoff §3.3 ProPPush version and metric 4. Combines per-push ProPPush spreads as independent Gaussians in log space (precision-weighted). CSV mode: diagonal only (no m–μ covariance in the CSV), per-push log-sd from the delta method `sd/est`. Reports coverage of the fused 95 % interval vs n, the ratio S²/mean(per-push variance), and coverage when the fused variance is inflated by the bias floor B² measured on the other 8 objects. |
| `stopping_sequences.py` | Offline stopping-rule demo. For every configuration, N (default 10) random orders of its real pushes (each angle once; the same seeded orders as `replay_sessions.py`). After each push: NRMSE of the running estimate and of the single push, the single-push estimates with the truth, the running mean (log-space average) with ±2·SE and ±2·√(SE² + B_other²) bands (B_other = bias floor on the other 8 objects), the scatter s_n and the plain SE_n = s_n/√n with the τ line. Mass and μ stop separately (first n ≥ n0 with SE ≤ τ, else all pushes); the session ends when both have stopped and both keep updating until then. Writes `results/sequences/<variant>_<backend>/<config>/seq01..seqNN.png` (5 rows × mass/μ), `<config>/overview.png` (all sequences overlaid), `sequences.csv` (every push), `stops.csv` (one row per sequence: stop push, value and NRMSE at the session end, whether each band contains the truth), `report.txt`. |
| `bias_band.py` | Analysis of the bias-aware band estimate ± 2·√(SE² + B²) at the session end (same 200 orders, plain SE, both quantities stop; m, μ, m·μ). B_obj = bias floor on the other 8 objects; B_new = other objects AND other surfaces (a new material). Per run (`results/bias_band/<variant>_<backend>/`): `1_allowance_vs_bias.png` (each configuration's all-push bias against its ±2·B_obj), `2_coverage_per_config.png` (truth inside ±2·SE / bias-aware / new-surface band, per configuration), `3_coverage_vs_pushes.png` (coverage after n pushes, CI over objects), `4_coverage_vs_width.png` (coverage as the multiplier z grows, against band width), `per_config.csv`, `5_calibration_splits.png` + `calibration_splits.csv` (every split of the 9 objects into calibration and test objects, default 6/3 = 84 splits: B is learnt on the calibration objects only and coverage is scored on the test objects only; all surfaces of an object stay on one side). Across runs: `summary.png` (coverage bars plus the equations (1)–(7) behind them: error, session, stop rule, bands, measured coverage, the normal-model 95.4 % claim, width), `summary.csv`, `report.txt`, `per_config_all.csv`, `splits_summary.png` (box per run and band over the splits), `splits_report.txt`, `splits_all.csv`. |
| `online_estimation.py` | (robot + simulation, 2026-12-09) The post-push half of `collect_estimate.py`, moved out of it unchanged so `collect_estimate_sim.py` runs the same code: `OnlineEstimator(bank, data_dir, pair, m_gt, mu_gt, start_mode, gripper_dir, session, source, live, polar, intersection, hdr, alpha, vel_note)`; `__call__(result)` estimates, prints, appends the CSV (new last column `source` = real / sim), redraws the push-by-push PNG, saves the ProPPush samples npz and intersection figures; `finish(hold)` = summary + polar + end-of-session intersections + live-window hold. `EstimatePlot`, `live_enabled`. `collect_estimate.py` is now only its configuration and `main()`. |
| `analyze_contact_real.py` | (2026-12-09) Analysis of the contact-start online sessions (real or simulated, `--root`): error per session and estimator, estimate vs push angle, window speed ramp and arm channels vs estimate, ProPPush interval coverage, per-angle 90 % intersections; writes `report.txt`, CSVs and fig1-fig4 to `<root>/analysis/`. |
| `summary.py` | Collects decompose + replay + fusion into `results/summary/summary.csv`, `summary.png`, `summary_report.txt`. **Per configuration:** `per_config_summary.csv`, `per_config_report.txt` (NRMSE after 1 push / 3 / all, Top-1, bias, n*, coverage; mean of the 6 runs) and `per_config_floor.png` (heatmap configuration × run of the all-push NRMSE). |

## Notes / caveats

- 9 independent objects only; every CI is a bootstrap over whole objects. Per-configuration results have no CI (one object-surface pair each); their spread is over push orders only, and anything fitted is still fitted on the other 8 objects.
- Each angle is pushed once per config, so n ≤ 10 and orders are without replacement.
- ProPPush CSV columns (confirmed in `proppush/evaluate_real_diffusion.py`): `m_est`/`mu_est` = trimmed mean of the middle 95 % of 100 samples; `m_lo/m_hi` = 2.5th/97.5th percentiles (95 % interval); `m_std` = sample sd. The samples live in linear (kg, μ) space, so `s_m = m_std/m_est` in `ap_common.py` is a first-order log-space sd.
- In the ProPPush CSV, `m_tf`/`mu_tf` equal the PhyPush (`transformer`) estimates exactly.

## Simulation counterpart of the robot's online estimation (`collect_estimate_sim.py`)

Does what `collect_estimate.py` does, with MJX in place of the robot (updated 2026-12-09):
- start mode from `consts.START_MODE` (approach | contact); the PushConfig is built from the settings JSONs of that
  mode's TRAINING collection (`collected_data/<MODEL_TAG without __noisy>/*.settings_*.json`), so the simulated
  pushes are the training pushes; it stops if that PushConfig pushes in the other mode;
- same angles (`--angles`, the robot's `_MAG` sets), same 60-step window (approach: impact rule; contact: push start +
  window offset, checked against the robot's `CONTACT_WINDOW_OFFSET - 1`);
- the SAME post-push code as the robot: `online_estimation.OnlineEstimator` (PhyPush and / or ProPPush per variant,
  `ESTIMATOR_VARIANTS` / `ESTIMATOR_BACKENDS`, printed table, CSV, push-by-push PNG, ProPPush samples npz and
  intersection figures, polar charts), `source = sim` in every row;
- each push's channels in the robot's data layout, so `analyze_contact_real.py --root data_estimate_sim_contact`
  and `estimators.py <csv>` run on simulated sessions unchanged.

Layout (no package folder, no `__init__.py`):

```
~/mujoco_playground_ap/active_pushing/
    collect_estimate_sim.py
    consts.py  estimators.py  diffusion_estimators.py  estimate_intersection.py
    online_estimation.py  plot_estimate_polar.py        (copied from the robot, UNCHANGED; or --shared-dir)
~/mujoco_playground_ap/data_collection/phypush_mjx.py, phypush_mujoco.py      (simulator, --sim-dir)
~/mujoco_playground_ap/phypush/vel_noise_model[_contact].json                 (sigma_inject, --noise-model)
~/mujoco_playground_ap/phypush/results/checkpoints/<MODEL_TAG>/, proppush/results/diffusion/<MODEL_TAG>/
```

`PHYPUSH_REPO` defaults to `~/mujoco_playground_ap` in this script (on the robot it is `~/phypush_mujoco`), so the
model roots follow `consts.MODEL_TAG[START_MODE]` without setting `PHYPUSH_CKPT_ROOT`.

Commands (from `~/mujoco_playground_ap/active_pushing`):

```bash
SIM="uv run --with torch --with pandas python collect_estimate_sim.py"
$SIM --api-check                                    # simulator API + the push-mode PushConfig fields; stops
LIVE_PLOT=off $SIM                                  # consts.py's cube, START_MODE, variants, backends
LIVE_PLOT=off $SIM --angles fine9                   # the robot's 9-step 54..90 deg set (also: all, le90, four)
LIVE_PLOT=off $SIM --configs cube0.387-woodsmooth_0.3421 cube1.98-rubber_0.4334 --repeats 5
LIVE_PLOT=off ESTIMATOR_BACKENDS=phypush $SIM       # PhyPush only (fast)
LIVE_PLOT=off $SIM --vel-noise off                  # clean sim velocity
$SIM --polar-only --sessions latest                 # polar charts over saved sim sessions
uv run --with pandas python analyze_contact_real.py --root data_estimate_sim_contact   # same analysis as real
```

| Option | Meaning |
|---|---|
| `--configs` | cube configurations, e.g. `cube0.922-rubber_0.4334` (default: `consts.py`); non-cube refused |
| `--angles` | `all` (default, ±54..126), `le90`, `fine9`, `four`, `only54`, `only108`, or a0 magnitudes `0.3,0.6` |
| `--tag` | output-folder suffix: `--tag only108` -> `estimates/gripper_closed/<pair>_only108/` |
| `--obj-x X` | cube centre x in m (default 0.30); sets `phypush_mujoco.CUBE_XY` in memory |
| `--video off/push/session`, `--video-every`, `--video-size` | replay videos (needs imageio + imageio-ffmpeg) |
| `--repeats N`, `--noise-seed S` | N sessions per configuration with noise seeds S..S+N-1 |
| `--vel-noise on/off` | inject `sigma_inject` (default on); compared with the models' training sigma |
| `--noise-model` | default `../phypush/vel_noise_model.json` (approach) / `vel_noise_model_contact.json` (contact) |
| `--settings '<glob>'` | training collection settings (default: the START_MODE dataset's folder); stops if they disagree |
| `--sim-dir`, `--shared-dir`, `--menagerie`, `--torch-device` | as before |

Environment as on the robot: `LIVE_PLOT`, `LIVE_PLOT_HOLD`, `POLAR`, `INTERSECTION`, `INTERSECTION_HDR`,
`INTERSECTION_ALPHA`, `ESTIMATOR_VARIANTS`, `ESTIMATOR_BACKENDS`, `PHYPUSH_REPO`, `PHYPUSH_CKPT_ROOT`,
`PROPPUSH_CKPT_ROOT`, `ESTIMATE_DATA_DIR` (default `active_pushing/data_estimate_sim[_contact]`).

Outputs (same tree as the robot): `data_estimate_sim[_contact]/estimates/gripper_closed/<pair>/` with
`estimates_<session>.csv/.png/_samples.npz`, `intersection_<session>/`, `polar_<session>/`, `postures_<session>.csv`;
and `data_estimate_sim[_contact]/manual_multi_angle[_contact]/gripper_closed/<pair>/csv/trial<k>_<session>_{full,100steps}.csv`
+ `trial<k>_<session>_metadata.csv`. Sessions are named `<time>-sim-s<seed>`.

Assumptions to confirm with `--api-check`: `MjxPush.run(masses, mus, thetas)` takes degrees; `to_results` returns
one dict per push with full-push arrays of the six window columns; the start mode / anchor / window offset are
PushConfig fields recorded in the settings JSONs. Tested only with stand-in simulator and estimator modules.

## Estimation in a separate process, gripper reconnect (2026-12-10)

- `collect_estimate.py` runs the estimation in its own process by default (`ESTIMATE_PROCESS=worker`, at
  `nice +ESTIMATE_NICE`, default 10). It loads the models before the robot connects; the robot process
  then only hands each saved push over (< 1 ms) and goes on. Torch, matplotlib and the polar /
  intersection figures no longer run in the process that holds the libfranka connection. At the end
  it waits for the worker to finish the remaining pushes and the end-of-session figures. Ctrl-C stops
  the robot only; the pushes already handed over are still estimated. `ESTIMATE_PROCESS=inline` = the old way.
- After a lost connection the GRIPPER is reconnected too (`libfranka.Gripper` has its own connection,
  which went stale with the arm's: "TCP send bytes: Timeout" on the repeat). `set_gripper` no longer
  swallows a connection error. `CONNECTION_RETRIES` = 2.

## Push corrections: level push, held orientation and line (2026-12-10)

The first EE log showed the hand 1.9 deg tilted up at the push start, the command following that tilt (≈ 2.6 mm
rise over 80 mm), and the hand twisting ~1.8 deg and veering ~4.7 mm sideways while it took up the load.
`consts.py` (since 2026-12-11: `PUSH_LEVEL` on, both holds OFF, see "Holds off" below):
- `PUSH_LEVEL`: the push frame's z axis is the HORIZONTAL part of the hand's pointing direction (`level_frame`);
  the command, `v_local_z`, the arm channels' direction and the back-off all use it.
- `PUSH_HOLD_ORIENTATION`: angular velocity = `PUSH_K_ROT` (5 /s) × rotation from the current to the START
  orientation, ≤ `PUSH_W_MAX` (0.3 rad/s). The start tilt itself is kept (no jump at the push start); only
  further twisting is undone.
- `PUSH_HOLD_LINE`: linear correction = −`PUSH_K_LINE` (5 /s) × the offset from the straight line through the
  start point, sideways and vertical components only, ≤ `PUSH_V_CORR_MAX` (20 mm/s). The speed along the push
  is never corrected (it is the measured signal).
`PushTwist` computes the twist every tick (`run_velocity_phase(..., twist_fn=)`); the largest corrections used are
printed after the push and written to the metadata with the settings and the start pitch
(`PUSH_LEVEL`, `PUSH_HOLD_*`, `HAND_PITCH_AT_START_DEG`, `MAX_LINE_CORRECTION_MM_S`, `MAX_ANGULAR_CORRECTION_DEG_S`).
All three False = the push as before. Pushes recorded with and without the corrections are different
experiments; compare them only knowingly.

### Holds off (2026-12-11)
The sim test (`data_collection/compare_push_control.py`, `compare_window_speed.py`, FR3, closed, contact,
6 angles) ran the training command (no holds) and the same push with the holds:
- Without holds the sim hand drifts like the real one: ~4.1 mm sideways, ~1.8 mm up, ~1.1 deg at 1 s.
  About a quarter of the drift comes from the command itself (Jacobian at the measured joints); the rest is
  the arm lagging behind its joint target.
- With both holds the drift at 1 s is ~0.2 mm / 0.1 deg, but the early bump stays (max 2.6 mm sideways).
- Both holds change the window speed along the push by RMS 0.4–4.2 mm/s depending on the angle
  (−54 deg: 3.2 × the training noise sigma 1.334 mm/s). The models never saw that.
So `PUSH_HOLD_ORIENTATION = PUSH_HOLD_LINE = False`: the real command = the training command. `PUSH_LEVEL`
stays on (the sim push axis is level); the set phase is then levelled without holds (same code path).
Turn the holds on only together with models trained on a `_holdrot_holdline` dataset.

### Second log (gains 5 /s) and changes
With the corrections the end drift was gone (up −0.17 mm, sideways +0.13 mm, rotation 0.13 deg, against
+3.25 mm, +4.54 mm, 1.90 deg before), but inside the window the hand still twisted up to 1.47 deg and veered
3.85 mm (≈ 0.24 s) and rose 1.25 mm (≈ 0.46 s) before being pulled back; the 1.9 deg start tilt is kept by
design. Now: gains 15 /s (`PUSH_K_ROT`, `PUSH_K_LINE`); the SET PHASE gets the same corrections (it pushed
150 mm along the tilted axis before); and the hand's pitch and height are printed and saved
(`PITCH_DEG_*`, `Z_M_*` in the metadata) after Phase 1, after the set phase, after settling and after the
object is placed, to find where the 1.9 deg tilt comes from. If the hand oscillates, lower the gains to 10.

### Third log (gains 15 /s): oscillation, gains back to 5
With 15 /s the hand oscillated (sideways turning points at steps 25, 54, 80: period ≈ 0.55 s; up −1.5..+1.5 mm,
sideways −2.7..+4.5 mm), and the speed ALONG the push swung 51–110 mm/s (sd 18 mm/s after step 20, against
5 mm/s with 5 /s): the corrections fight the arm's own lag. Gains are back to 5 /s. The levelled, corrected SET
PHASE did help: the hand's pitch at the push start was 0.59 deg instead of 1.89 deg.

## EE trajectory log (2026-12-10)

Every push now also records the measured EE pose (libfranka `O_T_EE`) at each control step and writes
- `csv/<base>_ee_traj.csv`: per step the base-frame position, the displacement from the push start split into
  along the push / sideways / up [mm], the rotation from the start (total and about the start frame's x, y, z),
  the pitch of the push axis, the EE velocity components, and whether the step is in the 60-step window;
- `vis/<base>_ee_traj.png`: those curves;
- one row per push in `<pair>/ee_drift_summary.csv` (end / max / min up, sideways, rotation, pitch, up per 100 mm
  travelled), also printed after the push (`--- EE trajectory: ... ---`).
`collect_multi_angle_data.py`: `PushRecord.T`, `ee_pose`, `save_ee_trajectory`, `EE_COLS`.

## Loaded model folders (2026-12-10)

At start-up `load_estimators` prints a LOADED MODEL FOLDERS block: for every PhyPush estimator its run folder
and weight file; for every ProPPush estimator its diffusion run folder, checkpoint, and the PhyPush run inside it
(`estimators.loaded_folders(bank, gripper)`). `collect_estimate.py` also writes it to
`estimates/gripper_<mode>/<pair>/models_<session>.txt`.

## One figure per estimator (`SAVE_EACH_LINE`, 2026-12-10)

`consts.SAVE_EACH_LINE = True` (or `SAVE_EACH_LINE=1` in front of the command) keeps `estimates_<session>.png` with every
line and also writes one figure per variant, redrawn after every push:
`estimates/gripper_<mode>/<pair>/estimates_<session>_lines/<variant>.png`, with that variant's PhyPush line (circles)
and ProPPush line (squares + 95 % intervals) together. `False` (default): only the combined figure, as before. Same in
`collect_estimate_sim.py`. Implemented in `online_estimation.OnlineEstimator(save_each_line=...)`.

## Gripper state and the models (2026-12-10)

`consts.GRIPPER_MODE` now also picks the checkpoint set (`consts.model_tag(START_MODE, gripper)`):

| GRIPPER_MODE | PhyPush checkpoints / ProPPush diffusion runs loaded |
|---|---|
| `closed` | `MODEL_TAG[START_MODE]` (`data_cube_closed_gripper_..._contact__noisy`) |
| `opened` | `MODEL_TAG_OPENED[START_MODE]` (`data_cube_opened_gripper_multi_angle_mjx_imp10_pads_contact__noisy`) |
| `both` | both sets; each push is estimated with the models of its own gripper state |

- `estimators.ckpt_root(gripper)`, `diffusion_estimators.diff_root(gripper)`; `load_estimators(gripper=...)`.
  Overrides: `PHYPUSH_CKPT_ROOT` / `PROPPUSH_CKPT_ROOT` (closed), `..._OPENED` (opened).
- Every loaded run must have been trained on that gripper state (`gripper` in its config.json; absent =
  closed), so a closed model can never be used on an opened push by mistake.
- `[estimators] start mode: contact, gripper opened` and `[vel_only / PhyPush, contact, gripper opened]`
  at start-up show what was loaded; the `checkpoint` column of the estimates CSV names it per push.
- Opened-gripper models exist for contact only; `START_MODE = "approach"` with `GRIPPER_MODE = "opened"` stops
  with a message.
- `collect_estimate_sim.py` (MJX, closed gripper only) always loads the closed set.

## Contact-start pushing and the contact-mode models (2026-12-09)

`consts.START_MODE` switches the robot between the two kinds of push and, with it, the
models that are loaded. Everything else (angles, gripper, metadata, plots) is unchanged.

| | `"approach"` (as before) | `"contact"` |
|---|---|---|
| push | from the pushset, 12 cm off the object, 3 s, through the impact | after the set phase the robot stays where it is; you place the object against the closed gripper by hand (Enter, or `CONTACT_WAIT` s); `CONTACT_SETTLE` later it pushes from rest for `CONTACT_PUSH_DURATION`, then backs off `CONTACT_RETREAT` |
| 60-step window | 3 steps before the impact peak + 57 | push steps 1..60 (`CONTACT_WINDOW_OFFSET = 1`, see below) |
| data folder | `data/<manual\|rand>_multi_angle/...` | `data/<manual\|rand>_multi_angle_contact/...`, metadata `START_MODE=contact`, `CONTACT_SETUP=manual` |
| online estimates | `data_estimate/estimates/gripper_<GRIPPER_MODE>/<pair>/` | `data_estimate_contact/estimates/gripper_<GRIPPER_MODE>/<pair>/` |
| models | `MODEL_TAG["approach"]` | `MODEL_TAG["contact"]` = `..._imp10_pads_contact__noisy` |

The estimates folder follows `consts.GRIPPER_MODE`: `gripper_closed/`, `gripper_opened/`, or
`gripper_both/` for sessions that push with both states (their CSV and figure hold both).
`plot_estimate_polar.py` reads `estimates/gripper_<GRIPPER>/` (`GRIPPER` env, default
`GRIPPER_MODE`; `ESTIMATE_ROOT=...` for any other folder).

Settings in `consts.py`: `START_MODE`, `CONTACT_WAIT` (`"enter"`, or seconds),
`CONTACT_SETTLE` (1 s after Enter), `CONTACT_PUSH_DURATION` (1.2 s),
`CONTACT_WINDOW_OFFSET` (1), `PHYPUSH_REPO` (default `~/phypush_mujoco`), `MODEL_TAG`,
`CONTACT_RETREAT` / `_SPEED` / `_DELAY` (back-off after the push; 0 = off),
`ESTIMATOR_VARIANTS`, `ESTIMATOR_BACKENDS` (`both` | `phypush` | `proppush`),
`PROPPUSH_CKPT` (`last`), `PROPPUSH_N_Z` (100).

- **Window offset 1.** The real logger stores the state read *before* each 10 ms command;
  the simulator logs the state *after* the step. Real push step k+1 is therefore simulated
  step k, and the real window starts at push step 1 to match the simulated window
  (offset 0). Check it on the first real contact pushes.
- **Models.** `consts.ESTIMATOR_VARIANTS` (or the `ESTIMATOR_VARIANTS` env var) chooses
  the variants; each is loaded as PhyPush (`<variant>`) and / or ProPPush Diffusion on the
  same variant: `ESTIMATOR_BACKENDS = "both"` (default, pairs), `"phypush"` or `"proppush"`
  (env `ESTIMATOR_BACKENDS=...` for one run); ProPPush keys are `<variant>_diffusion`.
  `estimators.py` refuses any run whose `config.json` says another
  start mode. ProPPush (`diffusion_estimators.py`, self-contained like `estimators.py`): the
  frozen PhyPush Transformer of that run (found by name under the PhyPush root when its
  training-computer path does not exist here), EMA weights of `ckpt.pth`, 100 samples × 1000
  reverse steps, point estimate = trimmed mean, plus the 95 % interval
  (`m_lo/m_hi/mu_lo/mu_hi`) and the Transformer's own estimate (`m_tf/mu_tf`).
- **No noise at deployment.** Both feed the measured `v_local_z` as it is; the velocity
  noise was only part of training.
- `collect_estimate.py` prints and saves both halves of each pair; in the figure a pair
  shares its colour (PhyPush circles, ProPPush squares with the interval bar).
  `plot_estimate_polar.py` labels the ProPPush ones "ProPPush (...)".

- **ProPPush joint distributions and their intersection** (`estimate_intersection.py`, new).
  `collect_estimate.py` keeps the 100 diffusion samples of every ProPPush push and, after
  every push, writes per variant and gripper state
  `estimates/gripper_<mode>/<pair>/intersection_<session>/<variant>_diffusion_gripper_<state>_{log,linear}.png`:
  each push angle's 90 % (mass, μ) region (coloured, the legend says per angle whether it
  holds the truth), the intersection of all of them (red, hatched), the product of the
  densities and its 90 % region (grey / blue dashed), the ground truth (star) and the mass
  and μ range over the intersection (green box, also printed). The density and drawing
  code is `panda_phypush2/multipush_gain.py`'s, copied unchanged. The samples are also saved
  as `estimates_<session>_samples.npz` in multipush_gain.py's layout, so
  `python ../panda_phypush2/multipush_gain.py <that npz>` runs on a session too.
  Env: `INTERSECTION=push|end|off` (default push), `INTERSECTION_HDR` (0.90),
  `INTERSECTION_ALPHA` (1.0, tempering of the product), `GRID_PCT`, `GRID_CAP` (as in
  multipush_gain.py).

```bash
cd ~/panda-py
# 0. models load and read the right columns (no robot)
python -m active_proppush.estimators
# 1. contact pushes with online PhyPush + ProPPush estimates
#    (consts.py: START_MODE = "contact", OBJ / M_GT / SURFACE of the object)
python -m active_proppush.collect_estimate
ESTIMATOR_BACKENDS=phypush python -m active_proppush.collect_estimate    # PhyPush only
ESTIMATOR_BACKENDS=proppush python -m active_proppush.collect_estimate   # ProPPush only
#    plain collection, no estimates
python -m active_proppush.collect_multi_angle_data
# 2. estimates from saved contact pushes (no robot)
python -m active_proppush.estimators active_proppush/data/manual_multi_angle_contact/gripper_closed/<pair>/csv/trial1_*_100steps.csv
```

Not run on the robot or with torch yet (tested here with stand-in robot modules).

### Lost robot connection (`libfranka: UDP receive: Timeout`)

The PC stopped receiving the robot's state packets: a communication failure, not an
estimation error. After a timeout the old connection is dead (every later command times
out too), so the code reconnects (`CONNECTION_RETRIES`, `CONNECTION_WAIT` in
`collect_multi_angle_data.py`):
- a push trial is repeated from Phase 1 (contact mode: re-place the object if it moved);
- the lift-and-return before the sign change is repeated as "lift straight up from
  where the hand is, then neutral" (it never goes back down next to the object);
- a skipped trial's move to start and the final return to neutral are repeated.

Also: `estimators.py` caps PyTorch at `TORCH_THREADS` (default 2) CPU threads, and
`collect_estimate.py` prints `[time] estimation X s, everything after the push Y s`.
A session of 20261209 timed out with only 2.3 s of work after the push, so the
between-push computation is probably not the main cause. Things to check on the PC:
`uname -a` (a PREEMPT_RT kernel?), the CPU frequency governor (`performance`), a direct
cable to the robot rather than a shared switch, no Desk browser streaming over the same
link, and libfranka's `communication_test` example to measure packet loss.

## Line push and equal-lag gains (2026-12-14; tested on stubs only, NOT yet on the robot)

Why: panda-py's `IntegratedVelocity` is `tau = K (q_d − q) − D dq` (src/controllers/integrated_velocity.cpp).
Each joint lags its target by (D/K)·dq; the defaults give unequal D/K (0.083 0.083 0.083 0.033 0.080 0.133
0.200 s), which turns the hand off the push line. Sim: equal D/K removes most of the drift (project doc
`claude/FINDINGS_push_drift_sim.md`). The sim defaults are now the line target + these gains, so the real
collector matches them.

`consts.py`:
- `PUSH_TARGET_PATH = "line"` (default) | `"twist"` (pinv(J) v every tick, as before). `line` does not combine
  with the holds (startup error).
- `CTRL_STIFFNESS = 600 600 600 600 250 240 120`, `CTRL_DAMPING = 50 50 50 50 20.83 20 10` (equal D/K = 0.083 s,
  no damping lowered vs panda-py's defaults; wrist stiffness raised). Used by every `IntegratedVelocity` of the
  collector (`make_controller`). panda-py defaults: K 600 600 600 600 250 150 50, D 50 50 50 20 20 20 10.
- FIXED_Z: the sim now pushes at the cube's centre-of-mass height. Set FIXED_Z to the cube centre height in
  the base frame (measure it). The startup print reminds.

`collect_multi_angle_data.py`:
- `LinePlan`: before the push, the joint path for the straight levelled line (V_PUSH_SPEED, start orientation),
  Newton steps on `panda_py.fk(q)` × a tool transform fixed at the start (fk(q0)^-1 O_T_EE(q0)). Safety check
  BEFORE any motion: the fk Jacobian at q0 must match libfranka's `zero_jacobian(kEndEffector)` within 2e-3,
  else `RuntimeError` (then set `PUSH_TARGET_PATH = "twist"`). Prints `line plan: ... Jacobian difference ...`.
- `run_plan_phase`: each tick sends `(q_plan[k] − get_qd()) / DT`, so the integrated target follows the plan
  and a late tick does not add up.
- Logging (both modes): `PushRecord.qd` (get_qd) and `.dq`. `csv/<base>_ee_traj.csv` gets the sim's target
  columns `tgt_d_along_mm tgt_d_lateral_mm tgt_d_up_mm tgt_rot_deg lag_along_mm lag_lateral_mm lag_up_mm`;
  `csv/<base>_joint_lag.csv` has q, q_d, dq, lag = q_d − q and (D/K)·dq per joint and step; the push prints
  `[lag] ... T_fit (D/K)` (fitted lag time per joint over the window vs the law); `ee_drift_summary.csv` gets
  window speed, target-path and lag columns, `lag_T_fit_j1..7`, `target_path`, `gains`.
- Metadata: `PUSH_TARGET_PATH CTRL_STIFFNESS CTRL_DAMPING PLAN_JAC_ERR PLAN_ERR`.

First real test (low risk): a few pushes at ±54 / ±90 deg, watch and listen for wrist vibration, send the
`*_ee_traj.csv`, `*_joint_lag.csv` and `ee_drift_summary.csv`. Expected from the sim (FR3, closed, contact):
target sideways/up ≈ 0; EE sideways ≤ ~2 mm, rotation ≈ 0.2–0.3 deg; T_fit ≈ 0.083 s for joints that move.
Models: the current checkpoints are from the old command/gains/height; use them only for checks until the new
sim data (`_line_com_eqT`) is collected and trained.

## Push-set IK = the simulation's rule (`consts.IK_REF`, 2026-12-16)

`solve_ik_robust` now uses `franka_ik.solve` (new file, identical copy on the sim
computer): panda-py's analytic IK, the valid solution closest to the FIXED ready
pose. Before: closest to the arm's current q, so the posture depended on the
previous trial. `consts.IK_REF = "current"` restores the old rule. The lift over the
object before the angle-sign change keeps the old rule (`ref="current"`), so it
stays on the arm's current branch. From the ready pose both rules give the same
posture at all 10 angles of `MANUAL_A0` (checked offline).

```bash
cd ~/fr3_ws
python -m active_proppush.check_ik     # no motion: fingerprint, O_T_EE vs panda-py, postures
```
- The fingerprint must equal `python franka_ik.py` on the sim computer.
- `O_T_EE vs franka_ik.ik_pose(q)` must be < 0.5 mm / 0.1 deg; else the Desk
  end-effector settings differ from the default Franka Hand (and from the sim).
- First pushes with the new rule: watch the move to the push-set pose (other
  postures than before are possible); keep the user stop in hand.

## Sim-vs-real arm check (`sysid_real.py`, 2026-12-16)

> Newer path (2026-12-16): `~/fr3_ws/sysid_fr3v2/` (`python -m sysid_fr3v2.collect`)
> records excitation runs that the sim computer fits with `mujoco.sysid`
> (`~/mujoco_playground/active_proppush/sysid_fr3v2/`). See `sysid_fr3v2/README.md`.

Measures the real arm so the MuJoCo model can be compared with it (data_collection
`sysid_sim.py` replays the same tests, `sysid_compare.py` writes the report).

```bash
cd ~/fr3_ws
python -m active_proppush.sysid_real --gripper closed     # static + sweep + excite, ~8 min
python -m active_proppush.sysid_real --test sweep --joints 1 2 --speeds 0.1 0.2   # part only
```
- **static:** 7 postures; libfranka M(q), g(q), flange Jacobian, tau_J, tau_ext, Desk m_ee.
- **sweep:** one joint at a time, ±0.15 rad from the ready pose, 0.05/0.1/0.2/0.4 rad/s,
  same IntegratedVelocity gains as the pushes; gives dry friction Fc and viscous b per joint.
- **excite:** all joints, small sines (0.05 rad, ≤0.42 rad/s), 20 s.
- Output: `active_proppush/data/sysid/<date_time>/{meta,static,sweep,excite}.npz`.
- Safety: starts from Franka's ready pose; the static test also visits `PUSHSET_Q` (table
  must be empty). Joint limits in the file are FR3 datasheet values: check them.
