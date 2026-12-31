"""Contact-only grasp/lift smoke test; cube initialized on a narrow support."""
import csv, time, argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import nullcontext
import mujoco
from ik_wrist import solve
import mujoco.viewer
import numpy as np
from arm_demo import STAND, gait
root = Path(__file__).resolve().parent
folder = root / "model" / "unitree_go2"
scene = ET.parse(folder / "wrist_scene.xml")
world = ET.SubElement(scene.getroot(), "worldbody")
body = ET.SubElement(world, "body", name="support_body", mocap="true", pos="0 0 0.1")
ET.SubElement(body, "geom", name="test_support", type="box", size="0.03 0.014 0.005", rgba="0.4 0.4 0.4 1")
ET.SubElement(world, "geom", name="target_support", type="box", size="0.03 0.014 0.005", pos="1.165 0.596 0.391", quat="0.833 0 0 0.553", rgba="0.2 0.4 0.8 1")
scene.write(folder / "wrist_test_scene.xml", encoding="unicode")
m = mujoco.MjModel.from_xml_path(str(folder / "wrist_test_scene.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
for name, pos in (("arm_yaw", 0.8), ("arm_shoulder", -0.4), ("arm_elbow", 0.4)):
    d.qpos[m.joint(name).qposadr[0]] = pos
d.ctrl[12:17] = [0.8, -0.4, 0.4, 0, 0]
mujoco.mj_forward(m, d)
cube_adr = m.joint("cube_free").qposadr[0]
cube_vel = m.joint("cube_free").dofadr[0]
site = m.site("grasp_center").id
support = m.body("support_body").mocapid[0]
cube = m.geom("cube_geom").id
left = m.geom("left_pad").id
right = m.geom("right_pad").id
support_geom = m.geom("test_support").id
target_geom = m.geom("target_support").id
place_stats = dict(first_time=None, first_speed=None, pre_release=False, robot_hit=False, hit_names=None)
robot_root = m.body_rootid[m.body("base").id]
robot_geoms = set(np.flatnonzero(m.body_rootid[m.geom_bodyid] == robot_root))
ap = argparse.ArgumentParser()
ap.add_argument("--gui", action="store_true")
args = ap.parse_args()
view = mujoco.viewer.launch_passive(m, d) if args.gui else nullcontext()
rows = []
placed = False
target_q = np.array([0.8, 0.0, 0.0, 0.0])
checked_grasp = False
missing_steps = 0
abort_reason = None
release_checked = False
place_plan = None
start_z = None
walk_start_x = None
stats = dict(steps=0, both=0, max_error=0.0, min_height=float("inf"), support_hit=False)
start = time.monotonic()
with view as viewer:
    while d.time < 26.0 and (viewer is None or viewer.is_running()):
        if d.time >= 2.0 and not placed:
            probe = mujoco.MjData(m)
            probe.qpos[:] = d.qpos
            for name in ("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist"):
                probe.qpos[m.joint(name).qposadr[0]] = 0
            probe.qpos[m.joint("arm_yaw").qposadr[0]] = 0.8
            mujoco.mj_forward(m, probe)
            p = probe.site_xpos[site].copy() + np.array([float(x) for x in __import__("os").environ.get("PICK_OFFSET","0,0,0").split(",")])
            target_q, ik_error = solve(m, probe, p)
            print("IK solution", target_q, "error", ik_error, flush=True)
            if target_q is None:
                raise SystemExit("IK target not solved; simulation stopped")
            d.qpos[cube_adr:cube_adr+3] = p
            mujoco.mju_mat2Quat(d.qpos[cube_adr+3:cube_adr+7], probe.site_xmat[site])
            d.qvel[cube_vel:cube_vel+6] = 0
            d.mocap_pos[support] = p + [0, 0, -0.025]
            d.mocap_quat[support] = d.qpos[cube_adr+3:cube_adr+7]
            mujoco.mj_forward(m, d)
            start_z = p[2]
            placed = True
        if d.time >= 7.5 and walk_start_x is None:
            walk_start_x = float(d.qpos[0])
        target = STAND if d.time < 7.5 or d.time >= 13.5 else gait(d.time - 7.5)
        torque = 80.0 * (target - d.qpos[7:19]) - 2.0 * d.qvel[6:18]
        d.ctrl[:12] = np.clip(torque, m.actuator_ctrlrange[:12,0], m.actuator_ctrlrange[:12,1])
        lower = np.clip((d.time - 2.0) / 1.5, 0, 1)
        lift = np.clip((d.time - 4.6) / 1.5, 0, 1)
        angle = 0.4 * (1 - lower) + 0.7 * lift + 0.14 * lower * (1 - lift)
        if d.time >= 16.5:
            angle = 0.7 - 0.56 * np.clip((d.time - 16.5) / 2, 0, 1) + 0.56 * np.clip((d.time - 21.0) / 1.5, 0, 1)

        if d.time >= 16.5 and place_plan is None:
            offset = d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site]
            center = d.geom_xpos[target_geom].copy() + np.array([0.0, 0.0, 0.025])
            high = center + np.array([0.0, 0.0, 0.02]) - offset
            low = center - offset
            qh, eh = solve(m, d, high)
            ql, el = solve(m, d, low)
            print("PLACE IK", high, low, eh, el, flush=True)
            if qh is None or ql is None:
                abort_reason = "placement IK unreachable"
                print("ABORT", round(d.time, 3), abort_reason, flush=True)
                break
            names = ("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist")
            q0 = np.array([d.qpos[m.joint(n).qposadr[0]] for n in names])
            place_plan = (q0, qh, ql)
        if d.time >= 21.0 and not release_checked:
            release_checked = True
            touching = any({cube, target_geom} == {c.geom1, c.geom2} for c in d.contact[:d.ncon])
            speed_now = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))
            xy_error = float(np.linalg.norm(d.qpos[cube_adr:cube_adr+2] - d.geom_xpos[target_geom][:2]))
            local = d.geom_xmat[target_geom].reshape(3, 3).T @ (d.qpos[cube_adr:cube_adr+3] - d.geom_xpos[target_geom])
            print("RELEASE", touching, speed_now, xy_error, local, m.geom_size[target_geom], flush=True)
            if not touching or speed_now > 0.1 or xy_error > 0.04 or np.any(np.abs(local[:2]) > m.geom_size[target_geom, :2] - 0.003):
                abort_reason = "release precondition failed"
                print("ABORT", round(d.time, 3), abort_reason, touching, speed_now, xy_error, flush=True)
                break
        if d.time >= 21.0:
            for name in ("finger_left_joint", "finger_right_joint"):
                m.jnt_range[m.joint(name).id, 0] = -0.02
            for name in ("finger_left_motor", "finger_right_motor"):
                m.actuator_ctrlrange[m.actuator(name).id, 0] = -0.02
        close = 0.026 if 3.7 <= d.time < 21.0 else (-0.02 if d.time >= 21.0 else 0)
        if d.time < 16.5:
            approach = target_q + np.array([0.0, -0.14, 0.14, 0.0])
            carry = np.array([0.8, -0.7, 0.7, 0.0])
            arm_cmd = np.array([0.8, -0.4, 0.4, 0.0]) * (1 - lower) + approach * lower * (1 - lift) + carry * lift
        else:
            q0, qh, ql = place_plan
            if d.time < 18.0:
                a = np.clip((d.time - 16.5) / 1.5, 0, 1)
                arm_cmd = (1 - a) * q0 + a * qh
            elif d.time < 20.5:
                a = np.clip((d.time - 18.0) / 2.5, 0, 1)
                arm_cmd = (1 - a) * qh + a * ql
            elif d.time < 22.0:
                arm_cmd = ql
            else:
                a = np.clip((d.time - 22.0) / 2.0, 0, 1)
                arm_cmd = (1 - a) * ql + a * qh
        d.ctrl[12:17] = [*arm_cmd[:3], close, close]
        d.ctrl[17] = arm_cmd[3]
        mujoco.mj_step(m, d)
        contacts = [{c.geom1, c.geom2} for c in d.contact[:d.ncon]]

        # Simulation-only fail-fast checks. No hardware interface.
        pairs = {tuple(sorted((c.geom1, c.geom2))) for c in d.contact[:d.ncon]}
        bilateral = tuple(sorted((left, cube))) in pairs and tuple(sorted((right, cube))) in pairs
        err_now = float(np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site]))
        if placed and d.time >= 7.5 and not checked_grasp:
            checked_grasp = True
            if not bilateral or err_now > 0.05:
                abort_reason = "grasp not established before walking"
        if checked_grasp and abort_reason is None and 7.5 <= d.time < 21.0:
            missing_steps = 0 if bilateral else missing_steps + 1
            if err_now > 0.05 or missing_steps * m.opt.timestep > 0.2:
                abort_reason = "grasp lost"
            if d.qpos[2] < 0.2:
                abort_reason = "base too low"
        if 7.5 <= d.time < 13.5 and any(support_geom in pair and pair & robot_geoms for pair in map(set, pairs)):
            stats["support_hit"] = True
            abort_reason = "pickup support collision"
        if any(target_geom in pair and pair & robot_geoms for pair in map(set, pairs)):
            place_stats["robot_hit"] = True
            hit = next(pair for pair in map(set, pairs) if target_geom in pair and pair & robot_geoms)
            place_stats["hit_names"] = [(m.geom(i).name, int(i)) for i in hit]
            abort_reason = "target collision"
        if abort_reason:
            print("ABORT", round(d.time, 3), abort_reason, "center error", err_now, flush=True)
            break
        if {cube, target_geom} in contacts:
            if place_stats["first_time"] is None:
                place_stats["first_time"] = float(d.time)
                place_stats["first_speed"] = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))
            if d.time < 21.0:
                place_stats["pre_release"] = True
        hits = [pair for pair in contacts if target_geom in pair and pair & robot_geoms]
        if hits and not place_stats["robot_hit"]:
            place_stats["robot_hit"] = True
            place_stats["hit_names"] = [(m.geom(i).name, int(i)) for i in hits[0]]
        lc = {left, cube} in contacts
        rc = {right, cube} in contacts
        if 7.5 < d.time < 13.5:
            stats["steps"] += 1
            stats["both"] += int(lc and rc)
            err = np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site])
            stats["max_error"] = max(stats["max_error"], float(err))
            stats["min_height"] = min(stats["min_height"], float(d.qpos[2]))
            hits = [pair for pair in contacts if support_geom in pair and pair & robot_geoms]
            if hits and not stats["support_hit"]:
                print("First support collision at", round(d.time, 3), [(m.geom(i).name, int(i)) for i in hits[0]])
            stats["support_hit"] |= bool(hits)
        if placed:
            rows.append([d.time, *d.qpos[cube_adr:cube_adr+3], *d.site_xpos[site], int(lc), int(rc), *d.qpos[:3]])
        if viewer is not None:
            viewer.cam.lookat[:] = [d.qpos[0] + 0.2, d.qpos[1], 0.3]
            viewer.sync()
            delay = start + d.time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
out = root / "results" / "feedback_wide_after.csv"
out.parent.mkdir(exist_ok=True)
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time", "cube_x", "cube_y", "cube_z", "site_x", "site_y", "site_z", "left_contact", "right_contact", "base_x", "base_y", "base_z"])
    w.writerows(rows)
if not rows:
    raise RuntimeError("Test ended before setup")
last = rows[-1]
rise = last[3] - start_z
distance = np.linalg.norm(np.array(last[1:4]) - np.array(last[4:7]))
dx = float(d.qpos[0]) - walk_start_x if walk_start_x is not None else 0
fraction = stats["both"] / max(1, stats["steps"])
success = dx > 0.3 and stats["min_height"] > 0.2 and stats["max_error"] < 0.05 and fraction > 0.7 and not stats["support_hit"]
print(f"walk max error={stats['max_error']:.4f}m, min base height={stats['min_height']:.4f}m, bilateral fraction={fraction:.3f}, support collision={stats['support_hit']}")
print(f"base dx={dx:.4f}m, base height={d.qpos[2]:.4f}m")
print(f"cube rise={rise:.4f}m, center error={distance:.4f}m, final L/R contacts={last[7:9]}, walk criterion={success}")
print(f"Saved {len(rows)} samples to {out}; known-pose setup; scripted approach and open-loop gait, no visual perception.")
target_geom = m.geom("target_support").id
pairs = [{c.geom1, c.geom2} for c in d.contact[:d.ncon]]
on_target = {cube, target_geom} in pairs
finger_contact = any({cube, finger} in pairs for finger in (left, right))
speed = np.linalg.norm(d.qvel[cube_vel:cube_vel+3])
pos = d.qpos[cube_adr:cube_adr+3].copy()
place_ok = on_target and not finger_contact and speed < 0.03 and np.linalg.norm(pos[:2] - [1.165, 0.596]) < 0.04 and place_stats["pre_release"] and not place_stats["robot_hit"]
print("PLACE", "position", pos, "speed", speed, "on target", on_target, "finger contact", finger_contact, "PASS", place_ok)

print("PLACEMENT TRACE", place_stats)

import sys
print('GUARD:', abort_reason or 'completed')
sys.exit(0 if success and place_ok and abort_reason is None else 1)
