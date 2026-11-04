import time
import numpy as np
from mbot_bridge.api import MBot

# ---- Tunable parameters ----
POS_TOL = 0.03    # m   : close enough to the goal position
ANG_TOL = 0.05    # rad : close enough to the goal heading
KP_LIN = 1.0      # proportional gain, position
KP_ANG = 1.5      # proportional gain, heading
MAX_V = 0.4       # m/s
MAX_W = 1.2       # rad/s
LOOP_DT = 0.05    # s


def wrap_angle(angle):
    """Wrap an angle to [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def drive_to_pose(goal_x, goal_y, goal_theta, robot):
    """(P2.1) Drive to the goal pose, [goal_x, goal_y, goal_theta].

    Uses robot.read_odometry(), which returns [x, y, theta]. The odometry
    frame is the pose the robot is in at the start of this script.
    Blocks until the goal is reached, then returns the final odometry."""
    while True:
        x, y, theta = robot.read_odometry()

        # Error in the odometry (world) frame.
        dx = goal_x - x
        dy = goal_y - y
        dist = np.hypot(dx, dy)
        dtheta = wrap_angle(goal_theta - theta)

        # Done when both position and heading are within tolerance.
        if dist < POS_TOL and abs(dtheta) < ANG_TOL:
            robot.stop()
            return [x, y, theta]

        # Rotate the position error into the robot frame (the MBot-Omni
        # takes velocity commands in its own frame).
        ex = np.cos(theta) * dx + np.sin(theta) * dy
        ey = -np.sin(theta) * dx + np.cos(theta) * dy

        vx, vy = KP_LIN * ex, KP_LIN * ey
        speed = np.hypot(vx, vy)
        if speed > MAX_V:                       # cap the translational speed
            vx, vy = vx * MAX_V / speed, vy * MAX_V / speed
        wz = float(np.clip(KP_ANG * dtheta, -MAX_W, MAX_W))

        robot.drive(vx, vy, wz)
        time.sleep(LOOP_DT)


robot = MBot()
# Goals to visit: (x, y, theta). Replace with the goals given by course staff.
goals = [
    (1.0, 0.0, 0.0),
    (1.0, 1.0, np.pi / 2),
    (0.0, 0.0, 0.0),
]
PAUSE_SECS = 1.0  # pause after reaching each goal

# Reset the robot odometry to zero at the beginning of the run.
robot.reset_odometry()

try:
    for gx, gy, gth in goals:
        print(f"Driving to goal: x={gx:.2f}, y={gy:.2f}, theta={gth:.2f}")
        pose = drive_to_pose(gx, gy, gth, robot)
        print(f"  Reached. Pose: x={pose[0]:.3f}, y={pose[1]:.3f}, theta={pose[2]:.3f}")
        time.sleep(PAUSE_SECS)
except KeyboardInterrupt:
    pass
finally:
    # Stop the robot before exiting.
    robot.stop()

# Print out the robot's final odometry before exiting.
final = robot.read_odometry()
print(f"Final odometry: x={final[0]:.3f}, y={final[1]:.3f}, theta={final[2]:.3f}")