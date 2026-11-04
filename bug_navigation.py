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
KP_LIN = 1.0
KP_ANG = 1.5
OBSTACLE_DIST = 0.45     # m   : obstacle toward goal closer than this -> avoid
SLICE_HALF_WIDTH = 0.5   # rad : half-width of the slice checked toward the goal
WALL_DIST = 0.50         # m   : desired distance from the wall while following
KP_WALL = 1.5
WALL_SPEED = 0.2         # m/s : speed along the wall
LEAVE_MARGIN = 0.05      # m   : must be this much closer than the hit point to leave
FOLLOW_LEFT = True       # wall on the left (True) or right (False)
LOOP_DT = 0.05           # s


def wrap_angle(angle):
    """Wrap an angle to [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def find_min_ray_in_slice(ranges, thetas, target_angle, slice_size):
    """Index of the shortest valid ray within slice_size rad of target_angle,
    or -1 if there is none."""
    best_idx, best_r = -1, float("inf")
    for i in range(len(ranges)):
        if ranges[i] <= 0.0:  # invalid reading
            continue
        if abs(wrap_angle(thetas[i] - target_angle)) <= slice_size and ranges[i] < best_r:
            best_idx, best_r = i, ranges[i]
    return best_idx


def find_min_ray(ranges):
    """Index of the shortest valid ray in the whole scan, or -1."""
    best_idx, best_r = -1, float("inf")
    for i in range(len(ranges)):
        if 0.0 < ranges[i] < best_r:
            best_idx, best_r = i, ranges[i]
    return best_idx


def goal_geometry(pose, goal):
    """Distance to the goal and the goal's direction in the robot frame."""
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    return np.hypot(dx, dy), wrap_angle(np.arctan2(dy, dx) - pose[2])


def path_blocked(ranges, thetas, goal_angle):
    """True if an obstacle is within OBSTACLE_DIST in the slice toward the goal."""
    idx = find_min_ray_in_slice(ranges, thetas, goal_angle, SLICE_HALF_WIDTH)
    return idx != -1 and ranges[idx] < OBSTACLE_DIST


def limit_speed(vx, vy):
    speed = np.hypot(vx, vy)
    if speed > MAX_V:
        return vx * MAX_V / speed, vy * MAX_V / speed
    return vx, vy


def follow_wall_cmd(ranges, thetas):
    """Move along the nearest obstacle while holding WALL_DIST from it."""
    idx = find_min_ray(ranges)
    if idx == -1:
        return 0.0, 0.0
    d, a = ranges[idx], thetas[idx]  # a = direction toward the closest wall point
    # Travel perpendicular to the wall direction (forward when wall is at +90 deg).
    tangent = a - np.pi / 2 if FOLLOW_LEFT else a + np.pi / 2
    err = KP_WALL * (d - WALL_DIST)  # >0 too far: move toward wall; <0 too close: back off
    vx = WALL_SPEED * np.cos(tangent) + err * np.cos(a)
    vy = WALL_SPEED * np.sin(tangent) + err * np.sin(a)
    return limit_speed(vx, vy)


robot = MBot()
state = GO_TO_GOAL
prev_state = None
hit_dist = None  # distance to goal when we last hit an obstacle

# Reset the robot odometry to zero at the beginning of the run.
robot.reset_odometry()

# Ask the user for a goal pose (x and y position and angle).
goal_x = float(input("Goal x (m): "))
goal_y = float(input("Goal y (m): "))
goal_theta = float(input("Goal theta (rad): "))
goal = (goal_x, goal_y, goal_theta)

try:
    while state != DONE:
        pose = robot.read_odometry()           # [x, y, theta]
        ranges, thetas = robot.read_lidar()
        dist, goal_angle = goal_geometry(pose, goal)
        blocked = path_blocked(ranges, thetas, goal_angle)

        # ---------- State transitions ----------
        if state == GO_TO_GOAL:
            if dist < POS_TOL:
                state = ALIGN
            elif blocked:
                hit_dist = dist
                state = FOLLOW_WALL
        elif state == FOLLOW_WALL:
            # Leave only when the way is clear AND we're closer than at the hit point.
            if not blocked and dist < hit_dist - LEAVE_MARGIN:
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
            vx, vy = follow_wall_cmd(ranges, thetas)
        elif state == ALIGN:
            wz = float(np.clip(KP_ANG * wrap_angle(goal_theta - pose[2]), -MAX_W, MAX_W))

        robot.drive(vx, vy, wz)
        time.sleep(LOOP_DT)
except KeyboardInterrupt:
    pass
finally:
    # Stop the robot before exiting.
    robot.stop()

# Print out the robot's final odometry before exiting.
final = robot.read_odometry()
print(f"Final odometry: x={final[0]:.3f}, y={final[1]:.3f}, theta={final[2]:.3f}")