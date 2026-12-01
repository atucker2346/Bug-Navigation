import time
import numpy as np
from mbot_bridge.api import MBot

# ---- State machine ----
GO_TO_GOAL, FOLLOW_WALL, ALIGN, DONE = 0, 1, 2, 3
STATE_NAMES = {GO_TO_GOAL: "GO_TO_GOAL", FOLLOW_WALL: "FOLLOW_WALL",
               ALIGN: "ALIGN", DONE: "DONE"}

# ---- Tunable parameters ----
POS_TOL = 0.05           # m   : at the goal position
ANG_TOL = 0.05           # rad : at the goal heading
MAX_V = 0.35             # m/s
MAX_W = 1.0              # rad/s
MIN_W = 0.15             # rad/s : floor so ALIGN doesn't stall short of the heading
KP_LIN = 1.0
KP_ANG = 1.5
OBSTACLE_DIST = 0.40     # m   : obstacle toward goal closer than this -> avoid
SLICE_HALF_WIDTH = 0.5   # rad : half-width of the slice checked toward the goal
WALL_DIST = 0.35         # m   : desired distance from the wall while following
KP_WALL = 1.5
WALL_SPEED = 0.2         # m/s : speed along the wall
LEAVE_MARGIN = 0.05      # m   : must be this much closer than the hit point to leave
FOLLOW_LEFT = True       # wall on the left (True) or right (False)
LOOP_DT = 0.05           # s
TIMEOUT = 180.0          # s   : give up if the goal isn't reached in this time
ODOM_RETRIES = 20        # attempts to get valid sensor data at startup


def wrap_angle(angle):
    """Wrap an angle (scalar or array) to [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def read_pose(robot):
    """Return odometry as (x, y, theta), or raise if the bridge gives nothing."""
    odom = robot.read_odometry()
    if odom is None or len(odom) != 3:
        raise RuntimeError(
            "No odometry from MBot bridge. Check that the MBot services are "
            "running and that the bridge client/server versions match."
        )
    return float(odom[0]), float(odom[1]), float(odom[2])


def read_scan(robot):
    """Return the lidar scan as (ranges, thetas) arrays, or raise if empty."""
    scan = robot.read_lidar()
    # With no data the bridge can return an empty result that can't be unpacked.
    if scan is None or len(scan) != 2:
        raise RuntimeError("No lidar data from MBot bridge.")
    ranges, thetas = scan
    if ranges is None or thetas is None or len(ranges) == 0 or len(ranges) != len(thetas):
        raise RuntimeError("No lidar data from MBot bridge.")
    return np.asarray(ranges, dtype=float), np.asarray(thetas, dtype=float)


def wait_for_sensors(robot, retries=ODOM_RETRIES):
    """Block until both odometry and lidar return valid data, or raise."""
    for _ in range(retries):
        try:
            read_pose(robot)
            read_scan(robot)
            return
        except RuntimeError:
            time.sleep(0.1)
    read_pose(robot)   # raise with a clear message
    read_scan(robot)


def wait_for_reset(robot, timeout=3.0, tol=0.05):
    """After reset_odometry(), the old pose can still be reported for a moment.
    Wait until odometry reads near zero before driving."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            x, y, _ = read_pose(robot)
            if abs(x) < tol and abs(y) < tol:
                return
        except RuntimeError:
            pass
        time.sleep(0.05)
    print("Warning: odometry did not read zero after reset; check the pose printed.")


def find_min_ray_in_slice(ranges, thetas, target_angle, slice_size):
    """Index of the shortest valid ray within slice_size rad of target_angle,
    or -1 if there is none."""
    valid = (ranges > 0.0) & (np.abs(wrap_angle(thetas - target_angle)) <= slice_size)
    if not np.any(valid):
        return -1
    masked = np.where(valid, ranges, np.inf)
    return int(np.argmin(masked))


def find_min_ray(ranges):
    """Index of the shortest valid ray in the whole scan, or -1."""
    valid = ranges > 0.0
    if not np.any(valid):
        return -1
    masked = np.where(valid, ranges, np.inf)
    return int(np.argmin(masked))


def goal_geometry(pose, goal):
    """Distance to the goal and the goal's direction in the robot frame."""
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    return np.hypot(dx, dy), wrap_angle(np.arctan2(dy, dx) - pose[2])


def path_blocked(ranges, thetas, goal_angle, dist_to_goal):
    """True if an obstacle lies between the robot and the goal, within
    OBSTACLE_DIST, in the slice toward the goal. Obstacles beyond the goal
    are ignored, so a goal next to a wall doesn't trigger wall following."""
    idx = find_min_ray_in_slice(ranges, thetas, goal_angle, SLICE_HALF_WIDTH)
    return idx != -1 and ranges[idx] < min(OBSTACLE_DIST, dist_to_goal)


def limit_speed(vx, vy):
    speed = np.hypot(vx, vy)
    if speed > MAX_V:
        return vx * MAX_V / speed, vy * MAX_V / speed
    return vx, vy


def follow_wall_cmd(ranges, thetas):
    """Move along the nearest obstacle while holding WALL_DIST from it.
    Returns None if no wall is visible (lost the wall)."""
    idx = find_min_ray(ranges)
    if idx == -1:
        return None
    d, a = ranges[idx], thetas[idx]  # a = direction toward the closest wall point
    # Travel perpendicular to the wall direction (forward when wall is at +90 deg).
    tangent = a - np.pi / 2 if FOLLOW_LEFT else a + np.pi / 2
    err = KP_WALL * (d - WALL_DIST)  # >0 too far: move toward wall; <0 too close: back off
    vx = WALL_SPEED * np.cos(tangent) + err * np.cos(a)
    vy = WALL_SPEED * np.sin(tangent) + err * np.sin(a)
    return limit_speed(vx, vy)


def main():
    robot = MBot()

    # Ask for the goal first, THEN reset odometry, so the odometry frame is the
    # robot's pose at the moment it starts moving (not when the script launched).
    goal_x = float(input("Goal x (m): "))
    goal_y = float(input("Goal y (m): "))
    goal_theta = float(input("Goal theta (rad): "))
    goal = (goal_x, goal_y, goal_theta)

    state = GO_TO_GOAL
    prev_state = None
    hit_dist = None  # distance to goal when we last hit an obstacle
    warned = False   # whether the 'waiting for sensors' message was printed

    try:
        robot.reset_odometry()
        wait_for_sensors(robot)
        wait_for_reset(robot)
        t0 = time.time()

        while state != DONE:
            if time.time() - t0 > TIMEOUT:
                print(f"Timeout after {TIMEOUT:.0f}s; goal not reached.")
                break

            try:
                pose = read_pose(robot)            # (x, y, theta)
                ranges, thetas = read_scan(robot)
            except RuntimeError as e:
                if not warned:
                    print(f"Waiting for sensor data: {e}")
                    warned = True
                robot.stop()   # don't keep driving on a stale command
                time.sleep(LOOP_DT)
                continue
            warned = False
            dist, goal_angle = goal_geometry(pose, goal)
            blocked = path_blocked(ranges, thetas, goal_angle, dist)
            wall_cmd = follow_wall_cmd(ranges, thetas)  # None if no wall visible

            # ---------- State transitions ----------
            if state == GO_TO_GOAL:
                if dist < POS_TOL:
                    state = ALIGN
                elif blocked:
                    hit_dist = dist
                    state = FOLLOW_WALL
            elif state == FOLLOW_WALL:
                if dist < POS_TOL:
                    state = ALIGN
                # Leave when the way is clear AND we're closer than at the hit
                # point, or when the wall is lost (nothing in range to follow).
                elif wall_cmd is None or (not blocked and dist < hit_dist - LEAVE_MARGIN):
                    state = GO_TO_GOAL
            elif state == ALIGN:
                if abs(wrap_angle(goal_theta - pose[2])) < ANG_TOL:
                    state = DONE

            # ---------- P2.3: print the state whenever it changes ----------
            if state != prev_state:
                print(f"[state] {STATE_NAMES[state]}  pose=({pose[0]:.2f}, {pose[1]:.2f}, "
                      f"{pose[2]:.2f})  dist_to_goal={dist:.2f}")
                prev_state = state

            # ---------- Actions ----------
            vx, vy, wz = 0.0, 0.0, 0.0
            if state == GO_TO_GOAL:
                speed = min(MAX_V, KP_LIN * dist)
                vx, vy = speed * np.cos(goal_angle), speed * np.sin(goal_angle)
            elif state == FOLLOW_WALL:
                vx, vy = wall_cmd if wall_cmd is not None else (0.0, 0.0)
            elif state == ALIGN:
                dtheta = wrap_angle(goal_theta - pose[2])
                wz = float(np.clip(KP_ANG * dtheta, -MAX_W, MAX_W))
                if abs(wz) < MIN_W:
                    wz = float(np.sign(dtheta)) * MIN_W

            robot.drive(float(vx), float(vy), float(wz))
            time.sleep(LOOP_DT)
    except KeyboardInterrupt:
        pass
    finally:
        # Always stop the robot before exiting.
        try:
            robot.stop()
        except Exception as e:
            print(f"Warning: could not stop robot cleanly: {e}")

    # Print out the robot's final odometry before exiting.
    try:
        fx, fy, fth = read_pose(robot)
        print(f"Final odometry: x={fx:.3f}, y={fy:.3f}, theta={fth:.3f}")
    except RuntimeError as e:
        print(f"Final odometry unavailable: {e}")


if __name__ == "__main__":
    main()