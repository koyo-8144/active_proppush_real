import time
import json
import math
import numpy as np
import cv2
import pyrealsense2 as rs
import panda_py
from panda_py import libfranka
import os
import sys

# Folders, found from this file's own location, so the script runs from any directory:
#   <workspace>/active_proppush/test/test_get_aruco_pose.py
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.dirname(TEST_DIR)        # active_proppush: consts.py, T_cam2ee_*.json
WORKSPACE_DIR = os.path.dirname(PACKAGE_DIR)   # fr3_ws
sys.path.insert(0, WORKSPACE_DIR)

from active_proppush.franka_ik import JOINT_LIMITS, ik_pose
from active_proppush.consts import HOSTNAME

# ==========================================
# 1. CONFIGURATION
# ==========================================
# The dictionary and the ID of the marker are found by scan_for_marker() at the start.
# One dictionary per family is enough: DICT_4X4_50 / _100 / _250 are the first 50 / 100 /
# 250 markers of DICT_4X4_1000, with the same IDs (the same holds for 5X5, 6X6, 7X7).
SCAN_DICTS = {
    "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
    "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
    "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
    "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}
SCAN_CONFIRM_FRAMES = 10   # frames in which a marker must be seen before it is accepted

# Side of the black square in m. The scan CANNOT find this: measure the printed marker.
# A wrong value scales the camera-to-marker distance, so X and Y are wrong too.
MARKER_LENGTH = 0.132

LOADED_T_CAM2EE = "T_cam2ee_20260921_150416.json"   # in active_proppush/


# Capture pose: where the camera looks for the marker, relative to the home pose
# (home EE: X 0.307, Z 0.487 m in the base frame).
Z_OFFSET = 0.25  # m, up
X_OFFSET = 0.15  # m, forward (away from the robot base)
# Reach limit: Z_OFFSET 0.20 -> X_OFFSET <= 0.20;  0.25 -> <= 0.15;  0.30 -> 0
SPEED = 0.2      # Speed factor for the movement

# Key 'm': move the end effector (EE, the point between the fingertips) over the marker.
HOVER_HEIGHT = 0.10     # m, EE height above the marker at the end of the move
TRAVEL_HEIGHT = 0.30    # m, EE height above the marker during the sideways step
MIN_EE_Z = 0.05         # m, base frame: a target below this height is refused
ALIGN_YAW = True        # turn the hand to the marker yaw (False = keep the hand orientation)
YAW_OFFSET_DEG = 0.0    # EE yaw = marker yaw + this. 0: EE x axis parallel to marker x axis
HOVER_SPEED = 0.1       # speed factor of this move
MAX_JOINT_CHANGE = 2.0  # rad per step: a larger joint motion is refused (not the wrist turn)
MEASURE_FRAMES = 15     # the marker position is the median over this many detections

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def go_home(panda):
    """Home pose and gripper closed, as in move_to_home.py. False if the arm did not get there."""
    print("Moving to Home (Start) Position...")
    if not panda.move_to_start():
        print("The robot did not reach the home pose. Stopping.")
        return False
    try:
        libfranka.Gripper(HOSTNAME).grasp(0.05, 0.2, 10, 0.04, 0.04)
    except Exception as e:                   # with nothing to grasp, libfranka can raise
        print(f"Gripper: {e}")
    return True

def move_to_capture_pose(panda, dx, dz):
    """From the home pose, move the EE dx forward and dz up; the hand orientation does not
    change. Returns False (and does not move) if the pose is out of reach."""
    T = panda.get_pose()
    goal = T[0:3, 3] + np.array([dx, 0.0, dz])
    print(f"Capture pose: X {goal[0]:.3f}, Y {goal[1]:.3f}, Z {goal[2]:.3f} m")
    q = follow_line(panda.get_state().q, T, goal)
    if q is None:
        print("Capture pose out of reach. Decrease X_OFFSET or Z_OFFSET.")
        return False
    if not panda.move_to_joint_position(q, speed_factor=SPEED):
        print("The robot did not reach the capture pose. Stopping.")
        return False
    return True

def yaw_of(T):
    """Yaw [rad] of a pose T (4x4): angle of its x axis about the base z axis."""
    return math.atan2(T[1, 0], T[0, 0])

def turn_wrist(q, T, yaw_goal):
    """Turn the hand to yaw_goal [rad] with joint 7 only. Its axis is the hand axis, which is
    vertical here, so the EE position does not change. Takes the shorter direction, or the
    longer one if joint 7 would pass its limit.
    Returns (joints (7,), turned pose (4x4)), or None if neither direction is possible."""
    delta = (yaw_goal - yaw_of(T) + np.pi) % (2 * np.pi) - np.pi
    for turn in (delta, delta - np.sign(delta) * 2 * np.pi):
        q_new = np.array(q, dtype=float)
        q_new[6] += turn * np.sign(T[2, 2])          # hand axis down: opposite sense to base z
        if JOINT_LIMITS[6, 0] < q_new[6] < JOINT_LIMITS[6, 1]:
            T_new = np.copy(T)
            T_new[0:3, 0:3] = cv2.Rodrigues(np.array([0.0, 0.0, turn]))[0] @ T[0:3, 0:3]
            return q_new, T_new
    return None

def measure_marker(pipeline, panda, T_cam2ee, camera_matrix, dist_coeffs, marker):
    """(position (3,) [m], yaw [rad]) of the marker in the base frame over MEASURE_FRAMES
    detections with the robot at rest: median position, circular mean of the yaw.
    None if the marker is seen in too few frames."""
    points, yaws = [], []
    for _ in range(3 * MEASURE_FRAMES):
        color_frame = pipeline.wait_for_frames().get_color_frame()
        if not color_frame:
            continue
        image = np.asanyarray(color_frame.get_data())
        T_marker2cam = get_marker_transform(image, camera_matrix, dist_coeffs, *marker)[0]
        if T_marker2cam is not None:
            T_marker2base = panda.get_pose() @ T_cam2ee @ T_marker2cam
            points.append(T_marker2base[0:3, 3])
            yaws.append(yaw_of(T_marker2base))
        if len(points) == MEASURE_FRAMES:
            return (np.median(points, axis=0),
                    math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws))))
    return None

def ik_error(T_goal, q):
    """(6,) error from the EE pose at q to T_goal: position [m], rotation vector [rad]."""
    T = ik_pose(q)
    rot = cv2.Rodrigues(T_goal[0:3, 0:3] @ T[0:3, 0:3].T)[0].ravel()
    return np.concatenate([T_goal[0:3, 3] - T[0:3, 3], rot])

def follow_line(q, T_start, goal, step=0.01):
    """Joints (7,) with the EE at goal (3,) and the orientation of T_start (4x4), or None.
    The target goes along the straight line in 1 cm steps, and Newton updates
    q += pinv(J) error follow it, so the arm keeps its posture and cannot jump to another
    IK solution. The analytic IK can: it swung joints 1 and 3 by 70-90 deg in the tests."""
    q = np.array(q, dtype=float)
    p0 = T_start[0:3, 3].copy()
    h = 1e-5                                 # rad, finite-difference step
    for s in np.linspace(0.0, 1.0, int(np.ceil(np.linalg.norm(goal - p0) / step)) + 1):
        T = np.copy(T_start)
        T[0:3, 3] = p0 + s * (goal - p0)
        for _ in range(20):
            e = ik_error(T, q)
            if np.abs(e).max() < 1e-6:
                break
            J = np.column_stack([(ik_error(T, q - h * d) - ik_error(T, q + h * d)) / (2 * h)
                                 for d in np.eye(7)])        # 6x7
            q = q + np.linalg.pinv(J, rcond=1e-3) @ e
        else:
            return None                      # out of reach
        if np.any(q < JOINT_LIMITS[:, 0]) or np.any(q > JOINT_LIMITS[:, 1]):
            return None
    return q

def plan_hover(panda, marker_pos, marker_yaw):
    """Joint waypoints that put the EE HOVER_HEIGHT above marker_pos: vertically to
    TRAVEL_HEIGHT, sideways at that height, turn the hand to the marker yaw (ALIGN_YAW),
    then straight down to HOVER_HEIGHT. (At the raised start height the arm is near its reach limit, and at the
    hover height it could hit objects on the table.) All are solved before any motion.
    Returns (target position, list of q), or None if the move is not possible."""
    T_now = panda.get_pose()
    goal = np.array([marker_pos[0], marker_pos[1], marker_pos[2] + HOVER_HEIGHT])
    if goal[2] < MIN_EE_Z:
        print(f"Move refused: target Z {goal[2]:.3f} m is below MIN_EE_Z = {MIN_EE_Z} m "
              f"(marker Z {marker_pos[2]:.3f} + HOVER_HEIGHT {HOVER_HEIGHT}).")
        return None
    travel_z = marker_pos[2] + max(TRAVEL_HEIGHT, HOVER_HEIGHT)
    waypoints = [np.array([T_now[0, 3], T_now[1, 3], travel_z]),
                 np.array([goal[0], goal[1], travel_z]), goal]

    q = np.asarray(panda.get_state().q, dtype=float)
    T = np.copy(T_now)                       # planned EE pose after each step
    path = []
    for i, point in enumerate(waypoints):
        if i == 2 and ALIGN_YAW:             # over the marker, before the descent
            turned = turn_wrist(q, T, marker_yaw + np.radians(YAW_OFFSET_DEG))
            if turned is None:
                print(f"Move refused: joint 7 cannot reach marker yaw "
                      f"{np.degrees(marker_yaw):.0f} deg. Turn the marker, or set YAW_OFFSET_DEG = 90 or -90.")
                return None
            if abs(turned[0][6] - q[6]) > np.radians(0.2):
                path.append(turned[0])
            q, T = turned
        if np.linalg.norm(point - T[0:3, 3]) < 1e-3:
            continue                         # already there
        q_next = follow_line(q, T, point)
        if q_next is None:
            print(f"Move refused: {np.round(point, 3)} m is out of reach or needs a joint "
                  f"beyond its limit.")
            return None
        if np.max(np.abs(q_next - q)) > MAX_JOINT_CHANGE:
            print(f"Move refused: a joint would turn "
                  f"{np.degrees(np.max(np.abs(q_next - q))):.0f} deg.")
            return None
        q = q_next
        T[0:3, 3] = point
        path.append(q)
    return goal, path

def move_over_marker(pipeline, panda, T_cam2ee, camera_matrix, dist_coeffs, marker):
    """Measure the marker, show the target, and move only after 'y' in the image window."""
    print("Measuring the marker...")
    measured = measure_marker(pipeline, panda, T_cam2ee, camera_matrix, dist_coeffs, marker)
    if measured is None:
        print("Move refused: the marker is not visible in enough frames.")
        return
    marker_pos, marker_yaw = measured
    plan = plan_hover(panda, marker_pos, marker_yaw)
    if plan is None:
        return
    goal, path = plan
    if not path:
        print("The EE is already over the marker.")
        return
    q_now = np.asarray(panda.get_state().q, dtype=float)
    max_change = np.max(np.abs(np.diff([q_now, *path], axis=0)))
    print(f"Marker at X {marker_pos[0]:.4f}, Y {marker_pos[1]:.4f}, Z {marker_pos[2]:.4f} m, "
          f"yaw {np.degrees(marker_yaw):.1f} deg")
    print(f"EE target X {goal[0]:.4f}, Y {goal[1]:.4f}, Z {goal[2]:.4f} m "
          f"({len(path)} step(s), largest joint change {np.degrees(max_change):.0f} deg)")
    if ALIGN_YAW:
        print(f"Hand yaw target {np.degrees(marker_yaw) + YAW_OFFSET_DEG:.1f} deg "
              f"(joint 7 goes from {np.degrees(q_now[6]):.0f} to {np.degrees(path[-1][6]):.0f} deg)")
        if abs(path[-1][6] - q_now[6]) > np.pi:
            print("WARNING: the wrist turns more than 180 deg. Check that the camera cable is "
                  "long enough, or cancel and set YAW_OFFSET_DEG = 90 or -90.")
    print(">>> THE ROBOT WILL MOVE. Press 'y' in the image window to go, any other key to cancel.")
    if cv2.waitKey(0) & 0xFF != ord('y'):
        print("Move cancelled.")
        return
    for q in path:
        if not panda.move_to_joint_position(q, speed_factor=HOVER_SPEED):
            print("Move stopped: the robot did not complete the motion.")
            return
    time.sleep(0.5)
    T_end = panda.get_pose()
    p = T_end[0:3, 3]
    print(f"Move complete. EE at X {p[0]:.4f}, Y {p[1]:.4f}, Z {p[2]:.4f} m, "
          f"yaw {np.degrees(yaw_of(T_end)):.1f} deg")
    print("Close to the marker, the camera can lose it ('Marker not visible'). "
          "To measure again, press 'q' and restart: the robot goes home first.")
    for _ in range(30):                      # drop images taken before / during the move
        pipeline.wait_for_frames()

def load_calibration(filename):
    filepath = os.path.join(PACKAGE_DIR, filename)
    
    with open(filepath, "r") as f:
        data = json.load(f)
    T_cam2ee = np.array(data["T_cam2ee"])
    print(f"Loaded Calibration Matrix from: {filepath}")
    return T_cam2ee

def init_realsense():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    
    print("Starting RealSense pipeline...")
    profile = pipeline.start(config)
    
    for _ in range(30):
        pipeline.wait_for_frames()
        
    stream = profile.get_stream(rs.stream.color)
    intrinsics = stream.as_video_stream_profile().get_intrinsics()
    
    camera_matrix = np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1]
    ], dtype=np.float64)
    
    dist_coeffs = np.array(intrinsics.coeffs, dtype=np.float64)
    return pipeline, camera_matrix, dist_coeffs

def scan_for_marker(pipeline):
    """Find which marker is in view. Tries every dictionary of SCAN_DICTS on each frame and
    accepts a (dictionary, ID) pair seen in SCAN_CONFIRM_FRAMES frames. If more than one
    marker is accepted, the largest in the image is used.

    Returns (dictionary name, marker ID), or None if 'q' is pressed."""
    parameters = cv2.aruco.DetectorParameters()
    parameters.errorCorrectionRate = 0.0     # exact codes only: no false match between families
    dictionaries = {name: cv2.aruco.getPredefinedDictionary(d) for name, d in SCAN_DICTS.items()}
    counts = {}
    t_report = time.monotonic()

    print("Scanning for a marker (any supported dictionary, any ID). Press 'q' to quit.")
    while True:
        color_frame = pipeline.wait_for_frames().get_color_frame()
        if not color_frame:
            continue
        image = np.asanyarray(color_frame.get_data()).copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        areas = {}                           # (name, id) -> size in this frame [px^2]
        n_squares = 0
        for name, dictionary in dictionaries.items():
            corners, ids, rejected = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
            n_found = 0 if ids is None else len(ids)
            n_squares = max(n_squares, n_found + len(rejected))
            if n_found:
                cv2.aruco.drawDetectedMarkers(image, corners, ids)
                for c, i in zip(corners, np.ravel(ids)):
                    key = (name, int(i))
                    areas[key] = max(areas.get(key, 0.0), float(cv2.contourArea(c)))
        for key in areas:
            counts[key] = counts.get(key, 0) + 1

        accepted = [k for k in areas if counts[k] >= SCAN_CONFIRM_FRAMES]
        if accepted:
            best = max(accepted, key=lambda k: areas[k])
            if len(accepted) > 1:
                print(f"More than one marker in view: {accepted}. Using the largest.")
            print(f"Marker registered: {best[0]}, ID {best[1]} "
                  f"(side {areas[best] ** 0.5:.0f} px; MARKER_LENGTH = {MARKER_LENGTH} m)")
            return best

        if time.monotonic() - t_report > 2.0:
            t_report = time.monotonic()
            print(f"Scanning: no marker confirmed yet ({n_squares} square outlines in view)")
        cv2.putText(image, "Scanning for markers...", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("ArUco", image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None

def get_marker_transform(image, camera_matrix, dist_coeffs, dict_name, marker_id):
    dictionary = cv2.aruco.getPredefinedDictionary(SCAN_DICTS[dict_name])
    parameters = cv2.aruco.DetectorParameters()
    corners, ids, rejected = cv2.aruco.detectMarkers(image, dictionary, parameters=parameters)
    
    if ids is not None:
        for i in range(len(ids)):
            if np.ravel(ids)[i] == marker_id:
                half_size = MARKER_LENGTH / 2.0
                obj_points = np.array([
                    [-half_size,  half_size, 0],
                    [ half_size,  half_size, 0],
                    [ half_size, -half_size, 0],
                    [-half_size, -half_size, 0]
                ], dtype=np.float32)
                
                success, rvec, tvec = cv2.solvePnP(
                    obj_points, corners[i][0], camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
                )
                if success:
                    R_marker2cam, _ = cv2.Rodrigues(rvec)
                    T_marker2cam = np.eye(4)
                    T_marker2cam[0:3, 0:3] = R_marker2cam
                    T_marker2cam[0:3, 3] = tvec.flatten()
                    return T_marker2cam, corners[i], rvec, tvec
    return None, None, None, None



# ==========================================
# 3. MAIN LOOP
# ==========================================
def get_aruco_2d_pose(panda):
    T_cam2ee = load_calibration(LOADED_T_CAM2EE)
    
    pipeline, camera_matrix, dist_coeffs = init_realsense()

    try:
        marker = scan_for_marker(pipeline)
        if marker is None:
            return
        print("Tracking the marker. Keys in the image window: "
              "'m' = move the EE over the marker, 'r' = scan again, 'q' = quit.")
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
                
            image = np.asanyarray(color_frame.get_data())
            T_marker2cam, corner, rvec, tvec = get_marker_transform(
                image, camera_matrix, dist_coeffs, *marker)

            
            if T_marker2cam is not None:
                # 1. Get current robot pose
                T_ee2base = panda.get_pose()
                
                # 2. Chain transforms
                T_marker2base = T_ee2base @ T_cam2ee @ T_marker2cam
                
                # 3. Extract 2D Position (X, Y)
                x = T_marker2base[0, 3]
                y = T_marker2base[1, 3]
                
                # 4. Extract Yaw (Rotation around Z-axis)
                yaw_rad = yaw_of(T_marker2base)
                yaw_deg = math.degrees(yaw_rad)
                
                print(f"Marker found - X: {x:.4f}m, Y: {y:.4f}m, Yaw: {yaw_deg:.2f} deg")
                # --- visualization ---
                cv2.aruco.drawDetectedMarkers(image, [corner], np.array([[marker[1]]]))
                cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, rvec, tvec, MARKER_LENGTH * 0.5)
                cv2.putText(image, f"X:{x:.3f} Y:{y:.3f} Yaw:{yaw_deg:.1f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            else:
                print("Marker not visible.")
                cv2.putText(image, "Marker not visible", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("ArUco", image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('m'):
                move_over_marker(pipeline, panda, T_cam2ee, camera_matrix, dist_coeffs, marker)
            if key == ord('r'):
                marker = scan_for_marker(pipeline)
                if marker is None:
                    break

            time.sleep(0.1) # Small delay to prevent flooding standard output

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    print(f"Connecting to Robot ({HOSTNAME})...")
    panda = panda_py.Panda(HOSTNAME)
    if go_home(panda) and move_to_capture_pose(panda, X_OFFSET, Z_OFFSET):
        get_aruco_2d_pose(panda)