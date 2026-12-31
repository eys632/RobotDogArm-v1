"""Go2 mission experiment: PD gait, simulated range rays and CSV logging."""
import argparse
import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np
from go2_demo import STAND, gait

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "vendor/mujoco_menagerie/unitree_go2/mission_scene.xml"
parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--duration", type=float, default=20.0)
parser.add_argument("--turn", type=float, default=0.0)
parser.add_argument("--out", default="results/mission_test.csv")
parser.add_argument("--navigate", action="store_true")
parser.add_argument("--ros", action="store_true", help="Use ROS2 command topic")
args = parser.parse_args()
ros_cmd = {"speed": 0.0, "turn": 0.0, "stamp": 0.0}
if args.ros:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray
    from geometry_msgs.msg import Twist
    args.navigate = True
    rclpy.init()
    node = Node("go2_mujoco")
    pub = node.create_publisher(Float32MultiArray, "/go2/observation", 10)
    def on_cmd(msg):
        if math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z):
            ros_cmd.update(speed=float(np.clip(msg.linear.x, 0, 0.5)), turn=float(np.clip(msg.angular.z, -0.5, 0.5)), stamp=time.monotonic())
    sub = node.create_subscription(Twist, "/go2/cmd_vel", on_cmd, 10)
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
if model.nkey:
    mujoco.mj_resetDataKeyframe(model, data, 0)
else:
    data.qpos[2] = 0.30
    data.qpos[7:19] = STAND
mujoco.mj_forward(model, data)
group = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)
geom_id = np.zeros(1, dtype=np.int32)
obstacle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")
hit_obstacle = False
rows = []
waypoints = [(0.65, 0.75), (1.9, 0.75), (3.1, 0.0)]
wp = 0
viewer_context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model, data)
start = time.monotonic()
with viewer_context as viewer:
    if viewer is not None:
        viewer.opt.geomgroup[4] = 1
        viewer.cam.lookat[:] = [1.5, 0.0, 0.0]
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -45
    step = 0
    while data.time < args.duration and (viewer is None or viewer.is_running()):
        w, x, y, z = data.qpos[3:7]
        yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        origin = np.array([data.qpos[0], data.qpos[1], 0.25], dtype=float)
        ranges = []
        for angle in (0.55, 0.0, -0.55):
            direction = np.array([math.cos(yaw + angle), math.sin(yaw + angle), 0.0])
            distance = mujoco.mj_ray(model, data, origin, direction, group, 1, -1, geom_id)
            ranges.append(distance if distance >= 0 else 5.0)
        if args.ros and step % 10 == 0: rclpy.spin_once(node, timeout_sec=0.0); pub.publish(Float32MultiArray(data=[float(data.time), *map(float, data.qpos[:3]), float(yaw), *map(float, ranges)]))
        turn = args.turn
        reached = False
        if args.navigate and not args.ros:
            dx = waypoints[wp][0] - data.qpos[0]
            dy = waypoints[wp][1] - data.qpos[1]
            if math.hypot(dx, dy) < 0.30 and wp < len(waypoints) - 1:
                wp += 1
                dx = waypoints[wp][0] - data.qpos[0]
                dy = waypoints[wp][1] - data.qpos[1]
            reached = wp == len(waypoints) - 1 and math.hypot(dx, dy) < 0.25
            error = math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))
            turn = float(np.clip(error, -0.5, 0.5))
            if ranges[1] < 0.65:
                turn = 0.5 if ranges[0] > ranges[2] else -0.5
        speed = 0.5 if not args.ros else (ros_cmd["speed"] if time.monotonic() - ros_cmd["stamp"] < 1.0 else 0.0)
        turn = turn if not args.ros else (ros_cmd["turn"] if time.monotonic() - ros_cmd["stamp"] < 1.0 else 0.0)
        target = STAND if data.time < 3 or reached or speed <= 0.01 else gait(data.time - 3, vx=speed, turn=turn)
        torque = 80.0 * (target - data.qpos[7:19]) - 2.0 * data.qvel[6:18]
        data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)
        hit_obstacle = hit_obstacle or any(obstacle_id in (c.geom1, c.geom2) for c in data.contact[:data.ncon])
        if step % 10 == 0:
            rows.append([data.time, *data.qpos[:3], yaw, *ranges, turn, wp, reached, hit_obstacle])
            if viewer is not None:
                viewer.sync()
        if viewer is not None or args.ros:
            delay = start + data.time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        step += 1
out = ROOT / args.out
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["time", "x", "y", "z", "yaw", "left", "front", "right", "turn", "waypoint", "reached", "hit_obstacle"])
    writer.writerows(rows)
print("samples:", len(rows), "final:", rows[-1] if rows else None, "saved:", out)