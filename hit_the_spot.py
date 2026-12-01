
import time
import numpy as np
from mbot_bridge.api import MBot

# ---- Tunable parameters ----
POS_TOL = 0.03     # m     : close enough to the goal position
ANG_TOL = 0.05     # rad   : close enough to the goal heading
KP_LIN = 1.0       # proportional gain, position
KP_ANG = 1.5       # proportional gain, heading
MAX_V = 0.4        # m/s   : translational speed cap
MIN_V = 0.05       # m/s   : floor so the robot doesn't stall short of the goal
MAX_W = 1.2        # rad/s : rotational speed cap
MIN_W = 0.15       # rad/s : floor for rotation
MAX_ACC_V = 0.8    # m/s^2   : slew limit on vx, vy
MAX_ACC_W = 3.0    # rad/s^2 : slew limit on wz
LOOP_DT = 0.05     # s
TIMEOUT = 15.0     # s per goal
ODOM_RETRIES = 20  # attempts to get a valid odometry reading at startup
PAUSE_SECS = 1.0   # pause after reaching each goal
def wrap_angle(angle):
    """Wrap an angle to [-pi, pi]."""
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


def wait_for_odometry(robot, retries=ODOM_RETRIES):
    """Block until a valid odometry reading arrives, or raise after `retries`."""
    for _ in range(retries):
        try:
            return read_pose(robot)
        except RuntimeError:
            time.sleep(0.1)
    return read_pose(robot)  # raises with a clear message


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


def slew(current, target, max_delta):
    """Move `current` toward `target` by at most `max_delta`."""
    return current + float(np.clip(target - current, -max_delta, max_delta))


def drive_to_pose(goal_x, goal_y, goal_theta, robot, timeout=TIMEOUT):
    """(P2.1) Drive to the goal pose, [goal_x, goal_y, goal_theta].

    Uses robot.read_odometry(), which returns [x, y, theta]. The odometry
    frame is the pose the robot is in at the start of this script.
    Blocks until the goal is reached or `timeout` seconds pass, then
    returns the final odometry as [x, y, theta]."""
    t0 = time.time()
    cmd_vx = cmd_vy = cmd_wz = 0.0  # last commanded velocities, for slew limiting

    while True:
        x, y, theta = read_pose(robot)

        # Error in the odometry (world) frame.
        dx = goal_x - x
        dy = goal_y - y
        dist = np.hypot(dx, dy)
        dtheta = wrap_angle(goal_theta - theta)

        # Done when both position and heading are within tolerance.
        if dist < POS_TOL and abs(dtheta) < ANG_TOL:
            robot.stop()
            return [x, y, theta]

        if time.time() - t0 > timeout:
            robot.stop()
            print(f"  Timeout after {timeout:.0f}s: dist={dist:.3f} m, "
                  f"dtheta={dtheta:.3f} rad")
            return [x, y, theta]

        # Rotate the position error into the robot frame (the MBot-Omni
        # takes velocity commands in its own frame).
        ex = np.cos(theta) * dx + np.sin(theta) * dy
        ey = -np.sin(theta) * dx + np.cos(theta) * dy

        vx, vy = KP_LIN * ex, KP_LIN * ey
        speed = np.hypot(vx, vy)
        if speed > MAX_V:                                   # cap translational speed
            vx, vy = vx * MAX_V / speed, vy * MAX_V / speed
        elif dist >= POS_TOL and 0 < speed < MIN_V:         # keep moving near the goal
            vx, vy = vx * MIN_V / speed, vy * MIN_V / speed
        elif dist < POS_TOL:                                # position done: only rotate
            vx = vy = 0.0

        wz = float(np.clip(KP_ANG * dtheta, -MAX_W, MAX_W))
        if abs(dtheta) >= ANG_TOL and abs(wz) < MIN_W:      # keep rotating near the goal
            wz = float(np.sign(dtheta)) * MIN_W
        elif abs(dtheta) < ANG_TOL:                         # heading done: only translate
            wz = 0.0

        # Limit acceleration so the wheels don't slip on start.
        cmd_vx = slew(cmd_vx, vx, MAX_ACC_V * LOOP_DT)
        cmd_vy = slew(cmd_vy, vy, MAX_ACC_V * LOOP_DT)
        cmd_wz = slew(cmd_wz, wz, MAX_ACC_W * LOOP_DT)

        robot.drive(cmd_vx, cmd_vy, cmd_wz)
        time.sleep(LOOP_DT)


def prompt_goal():
    """Ask the user for a goal pose. Returns (x, y, theta), or None if the
    user presses Enter at the x prompt (meaning: no more goals)."""
    while True:
        raw = input("Goal x (m) [Enter to finish]: ").strip()
        if raw == "":
            return None
        try:
            gx = float(raw)
            gy = float(input("Goal y (m): "))
            gth = float(input("Goal theta (rad): "))
            return gx, gy, gth
        except ValueError:
            print("Please enter numbers only.")


def main():
    robot = MBot()
    try:
        goal = prompt_goal()
        if goal is not None:
            # Reset odometry once the first goal is entered, so the odometry
            # frame is the pose the robot starts moving from.
            robot.reset_odometry()
            wait_for_odometry(robot)
            wait_for_reset(robot)

        while goal is not None:
            gx, gy, gth = goal
            print(f"Driving to goal: x={gx:.2f}, y={gy:.2f}, theta={gth:.2f}")
            pose = drive_to_pose(gx, gy, gth, robot)
            print(f"  Done. Pose: x={pose[0]:.3f}, y={pose[1]:.3f}, "
                  f"theta={pose[2]:.3f}")
            time.sleep(PAUSE_SECS)
            goal = prompt_goal()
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
