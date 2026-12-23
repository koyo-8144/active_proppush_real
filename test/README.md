# active_proppush/test

| File | Purpose |
|---|---|
| `test_get_aruco_pose.py` | Pose of an ArUco marker in the robot base frame (EE camera + `T_cam2ee_*.json`). |
| `test_get_object_pose_foundationpose.py` | Pose of an object without a marker: images from the EE RealSense → FoundationPose server → pose in the robot base frame, drawn live. Uses the calibration file and the robot motions of `test_get_aruco_pose.py`. |
| `test_face_push.py` | SeqPhyPush face pushes at the FoundationPose object pose (below). Uses the tracker of `test_get_object_pose_foundationpose.py` and the push controller of `../collect_multi_angle_data.py`. |
| `../episode_plan.py` | Push planner of the simulation (which face, lateral offset, box B). Copy of `seq_phypush/data_collection/episode_plan.py`; do not edit here. |
| `../foundationpose_client.py` | HTTP client of the server (copy of `~/FoundationPose/client/foundationpose_client.py` on the simulation computer). Needs numpy and Pillow. |

## Connection

Server (simulation computer, choose a key):

    cd ~/FoundationPose
    PATH="$HOME/.local/uv-new/bin:$PATH" ./run_foundationpose_server.sh --host 0.0.0.0 --api-key YOUR_KEY

Client (robot computer):

    export FP_API_KEY=YOUR_KEY
    export FP_URL=http://10.249.69.36:8010        # wlp4s0 address of the simulation computer; can change
    cd ~/fr3_ws/active_proppush
    python foundationpose_client.py --url $FP_URL --health
    python foundationpose_client.py --url $FP_URL --test      # synthetic box, no camera, no robot

If ping works but `--health` times out, port 8010 is blocked. Allow it on the simulation computer
(`sudo ufw status`, `sudo ufw allow 8010/tcp`), or use an SSH tunnel. The tunnel also encrypts the
images and the key; it needs an SSH server on the simulation computer:

    ssh -N -L 8010:127.0.0.1:8010 psxkf4@10.249.69.36         # robot computer, keep it open
    export FP_URL=http://127.0.0.1:8010                       # the server can then use --host 127.0.0.1

## Object pose

    cd ~/fr3_ws/active_proppush/test
    python test_get_object_pose_foundationpose.py --cube 0.15 --move          # moves the robot, asks first
    python test_get_object_pose_foundationpose.py --cube 0.15                 # robot stays where it is
    python test_get_object_pose_foundationpose.py --box 0.20 0.10 0.15        # x y z edges [m]
    python test_get_object_pose_foundationpose.py --cylinder 0.15 0.15        # diameter, height [m]
    python test_get_object_pose_foundationpose.py --mesh obj.obj --mesh-scale 0.001
    python test_get_object_pose_foundationpose.py --cube 0.15 --open_top 0.015 0.010     # hollow box, no lid: wall, floor [m]

Keys: SPACE first image → drag a rectangle, Enter → `y` accept the green mask (`w` whole rectangle,
other key: again). Then `s` measure over 15 images and save, `m` move the EE over the object, `r` new first image, `q` quit.
Output of `s`: `foundationpose_out/<time>/` with `pose.json`, `pose.png`, `color.png`, `depth.png`.

The position is the object centre. Shapes are symmetric: a cube's yaw is in -45..45 deg, a cylinder's
yaw has no meaning. Keep the robot still while it tracks.

Key `m`: measures the object, plans with `plan_hover()` of `test_get_aruco_pose.py`, shows the target, and
moves only after `y`. The EE goes down to `HOVER_HEIGHT` = 0.30 m above the TOP of the object (at the
present X, Y), sideways, then joint 7 turns the hand to the object's yaw (not for a cylinder). It refuses a
noisy pose (`MAX_SPREAD`), a tilted shape (`MAX_TILT`), and an unreachable target. Then it measures the same
object from the new view and prints the change: an error in the calibration shows up here.

## Face push (`test_face_push.py`)

    cd ~/fr3_ws/active_proppush/test
    python test_face_push.py --cube 0.15 --dry_run     # goes to the capture pose, shows the pushes, never pushes
    python test_face_push.py --cube 0.15               # with pushes; asks before each one
    python test_face_push.py --cube 0.15 --open_top 0.015 0.010     # the cube is a hollow box without a lid

Use `--open_top` for a box without a lid. Without it FoundationPose looks for a top face that is not there, and often puts
it on the inner floor (object about 14 cm too low). If something lies in the box, cover it with a flat lid and leave the option out.

Keys: SPACE, rectangle, `y` (mark the object) → `p` plan a push → `y` push, `n` next face, other key cancel.
`r` marks a new object and clears the face counts, `q` quits.

**Face numbers.** The image shows the number of each side face (0-3) on the top face, next to its edge. Face k has its
outward normal at yaw + 90 k deg; the hand pushes from that side. After `p` the colours mean: green = possible,
orange = possible, but the push moves the object centre out of the area (offered last; the sequence ends after it), red = the
arm cannot do it, or arm or camera would come too close to the table. The terminal gives the reason for each red face. The yellow
outline is the area: a push starts only if the object centre is inside it. After `r` the numbers can sit on other faces.

**Gripper.** `g` (before `p`) opens or closes the gripper; the bar above the image shows the state, and the `.json` stores it
(`gripper`). All training data are with a closed gripper. With an open gripper a face must be wide enough for both fingers.

**Pose check.** Each measurement is compared with the depth image: first with the pixels at the height of the top face, then
with the outline of everything above the table (both also work when the object is partly outside the image). If FoundationPose
is more than 20 mm (`POSE_Z_TOL`) off in height, or tilted by more than 10 deg, the depth image gives X, Y and yaw. If that does
not work either, X, Y of FoundationPose are used with a warning: check that the green box fits before you press `y`. When
something does not fit, `pose_check_<time>_{color,depth,pose}.png` and `.json` are saved in the session folder.

**Collision check.** Before a push is offered, every path is checked with points on the real surface of the arm
(`arm_surface_points.npz`, needed next to the script): at least 10 mm to the table (`CLEAR_TABLE`) and 20 mm to the object
(`CLEAR_OBJECT`). The camera is a D435 housing at
`T_cam2ee`, plus `CAMERA_EXTRA` = 15 mm for the bracket and cable below it. Measure this value once: how far does anything
hang below the housing during a push? A bad `FIXED_Z` is refused this way (0.07 m is). The table is not level in the base frame (about
1.4 deg up along +Y), so its height and slope are measured in the depth image before every push (`table_plane()`, printed as
`table at the object`, saved as `table_z` and `table_slope`), and all distances use the height below each part. The part closest to the
table and its distance are printed for every offered push.

**Down and up.** The hand goes down beside the object, and up after the push, in one motion on a vertical line (points every
5 mm, `vertical()`), at `DOWN_SPEED` = 0.1.

| Setting | Value | Simulation |
|---|---|---|
| Push height | `FIXED_Z` = 0.09 m (base frame; 0.103-0.112 m above the table by camera) | `realsetup_*` data: 0.098-0.122 m above the table, all objects |
| Speed, time | 0.08 m/s, 1.0 s, 10 ms steps, first 60 steps for the model | same |
| Controller | straight-line joint plan, eqT gains (`consts.py`) | same |
| Face, lateral offset | `../episode_plan.py` | same file |
| Area of the object centre (camera view) | `BOX`: x 0.35-0.725, y ±0.35 m, before each push | same in the `realsetup_*` data; first data: x 0.25-0.55, y ±0.20 m, hand included |
| Poke before the push | depends on the pose error; estimate printed and saved (`poke_estimate_m`) | `realsetup_*` data: random, 0-25 mm |
| Posture at contact | `franka_ik.solve()` | same |
| Contact | creep from 4 cm to 5 mm past the measured face (lag compensated), 1 s rest | starts at contact |

Output: `face_push_out/<session>/push_<k>.csv` (every 10 ms: velocity along the push, EE position, joints;
`in_window` = the 60 model steps), `.json` (alpha, start p, object pose before and after), `.png`.

Low objects: the hand pushes at least `TOP_MARGIN` = 10 mm below the top, else the face is refused. With `FIXED_Z` = 0.09 m an object
must be about 0.12 m high (the table is lower toward -Y, so there it must be a little higher).
