"""Contact-only grasp/lift smoke test; cube initialized on a narrow support."""
import csv, time, argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import nullcontext
import mujoco
import mujoco.viewer
import numpy as np
from arm_demo import STAND, gait
from ik_wrist import solve
from wrist_path_plan import plan
root = Path(__file__).resolve().parent
folder = root / "model" / "unitree_go2"
scene = ET.parse(folder / "wrist_scene.xml")
world = ET.SubElement(scene.getroot(), "worldbody")
body = ET.SubElement(world, "body", name="support_body", mocap="true", pos="0 0 0.1")
ET.SubElement(body, "geom", name="test_support", type="box", size="0.03 0.014 0.005", rgba="0.4 0.4 0.4 1")
ET.SubElement(world, "geom", name="target_support", type="box", size="0.03 0.014 0.005", pos="1.066 0.478 0.394", quat="0.833 0 0 0.553", rgba="0.2 0.4 0.8 1")
scene.write(folder / "wrist_path_test_scene.xml", encoding="unicode")
m = mujoco.MjModel.from_xml_path(str(folder / "wrist_path_test_scene.xml"))
m.opt.timestep = 0.001
m.geom_margin[[m.geom("left_pad").id, m.geom("right_pad").id]] = 0.0
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
for name, pos in (("arm_yaw", 0.8), ("arm_shoulder", -1.3), ("arm_elbow", 1.3)):
    d.qpos[m.joint(name).qposadr[0]] = pos
d.ctrl[12:17] = [0.8, -1.3, 1.3, 0, 0]
d.ctrl[17] = 0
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
ap.add_argument("--stage", choices=("pick", "carry", "place"), default="place")
args = ap.parse_args()
end_time = {"pick": 8.5, "carry": 15.5, "place": 62.0}[args.stage]
calib = mujoco.MjData(m)
calib.qpos[:] = d.qpos
calib.qvel[:] = d.qvel
calib.ctrl[:] = d.ctrl
calib.mocap_pos[:] = d.mocap_pos
calib.mocap_quat[:] = d.mocap_quat
mujoco.mj_forward(m, calib)
while calib.time < 2.0:
    torque = 80.0 * (STAND - calib.qpos[7:19]) - 2.0 * calib.qvel[6:18]
    calib.ctrl[:12] = np.clip(torque, m.actuator_ctrlrange[:12, 0], m.actuator_ctrlrange[:12, 1])
    calib.ctrl[12:17] = [0.8, -1.3, 1.3, 0, 0]
    calib.ctrl[17] = 0
    mujoco.mj_step(m, calib)
probe = mujoco.MjData(m)
probe.qpos[:] = calib.qpos
for name in ("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist"):
    probe.qpos[m.joint(name).qposadr[0]] = 0
probe.qpos[m.joint("arm_yaw").qposadr[0]] = 0.8
probe.qpos[m.joint("arm_shoulder").qposadr[0]] = -0.7
probe.qpos[m.joint("arm_elbow").qposadr[0]] = 0.7
mujoco.mj_forward(m, probe)
p = probe.site_xpos[site].copy() + np.array([float(x) for x in __import__("os").environ.get("PICK_OFFSET","0,0,0").split(",")])
q_arm, ik_error = solve(m, probe, p)
if q_arm is None or abs(q_arm[1] + q_arm[2] + q_arm[3]) > 0.12:
    raise SystemExit(f"experimental IK rejected: {ik_error}")
print("known-pose IK", q_arm, ik_error, flush=True)
d.qpos[cube_adr:cube_adr+3] = p
mujoco.mju_mat2Quat(d.qpos[cube_adr+3:cube_adr+7], probe.site_xmat[site])
d.qvel[cube_vel:cube_vel+6] = 0
d.mocap_pos[support] = p + [0, 0, -0.025]
d.mocap_quat[support] = d.qpos[cube_adr+3:cube_adr+7]
mujoco.mj_forward(m, d)
start_z = p[2]
placed = True
view = mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) if args.gui else nullcontext()
rows = []
placed = True
checked_grasp = False
missing_steps = 0
abort_reason = None
arm_ids = [m.joint(n).id for n in ("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist")]
arm_v = [int(m.jnt_dofadr[i]) for i in arm_ids]
arm_q = [int(m.jnt_qposadr[i]) for i in arm_ids]
q_cmd = np.array([0.8, -1.3, 1.3, 0.0])
approach_path = None
place_path = None
track_bad = 0
reposition_path = None
mid_path = None
held_path = None
near_reported = False
reposition_clearance = None
track_bad_pos = 0
mid_track_bad = 0
frozen = None
alignment_checked = False
release_checked = False
start_z = p[2]
walk_start_x = None
stats = dict(steps=0, both=0, max_error=0.0, min_height=float("inf"), support_hit=False)
start = time.monotonic()
integral = np.zeros(4)
cube_hit_reported = False
cube_moved_reported = False
def rel_state(d, site, cube_adr):
    rs = d.site_xmat[site].reshape(3, 3)
    rc = np.empty(9)
    mujoco.mju_quat2Mat(rc, d.qpos[cube_adr+3:cube_adr+7])
    return rs.T @ (d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site]), rs.T @ rc.reshape(3, 3)

with view as viewer:
    while d.time < end_time and (viewer is None or viewer.is_running()):
        if d.time >= 8.5 and walk_start_x is None:
            walk_start_x = float(d.qpos[0])
        target = STAND if d.time < 8.5 or d.time >= 13.5 else gait(d.time - 8.5)
        torque = 80.0 * (target - d.qpos[7:19]) - 2.0 * d.qvel[6:18]
        d.ctrl[:12] = np.clip(torque, m.actuator_ctrlrange[:12,0], m.actuator_ctrlrange[:12,1])
        lower = np.clip((d.time - 2.0) / 1.5, 0, 1)
        lift = np.clip((d.time - 5.6) / 1.5, 0, 1)
        angle = 0.4 * (1 - lower) + 0.7 * lift + 0.14 * lower * (1 - lift)
        if d.time >= 16.5:
            angle = 0.7 - 0.56 * np.clip((d.time - 16.5) / 2, 0, 1) + 0.56 * np.clip((d.time - 21.0) / 1.5, 0, 1)

        if d.time >= 70.0 and not release_checked:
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
        close = 0.026 if 4.7 <= d.time < 70.0 else 0
        if d.time >= 2.0 and approach_path is None:
            approach_path, why = plan(m, d, cube_adr, support_geom, cube, robot_geoms)
            if approach_path is None:
                abort_reason = "preflight: " + why
                print("ABORT", round(d.time, 3), abort_reason, flush=True)
                break
            print("PREFLIGHT sampled path only; no clearance guarantee", flush=True)
        if approach_path is not None:
            u = np.clip((d.time - 2.0) / 2.7, 0, 1) * (len(approach_path) - 1)
            i = min(int(u), len(approach_path) - 2)
            f = float(u - i)
            q_cmd = approach_path[i] * (1 - f) + approach_path[i+1] * f
        if d.time >= 4.7 and not alignment_checked:
            alignment_checked = True
            err = np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site])
            pitch = float(np.sum(d.qpos[arm_q[1:]]))
            print("alignment", d.time, err, pitch, flush=True)
            if err > 0.01 or abs(pitch) > 0.15:
                abort_reason = "alignment not reached"
                print("ABORT", abort_reason, flush=True)
                break
        arm_target = q_cmd + [0, -0.46 * lift, 0.46 * lift, 0]
        if args.stage == "place" and d.time >= 15.0:
            if place_path is None:
                from place_path_plan import probe
                place_path, clearance = probe(m, d, arm_q, cube_adr, cube, target_geom, robot_geoms, site)
                if place_path is None:
                    abort_reason = "place preflight failed"
                    break
                integral[:] = 0
                print("HIGH PLAN", clearance, flush=True)
            if d.time >= 21.0:
                if reposition_path is None:
                    from place_path_offset import probe as probe_offset
                    reposition_path, reposition_clearance = probe_offset(m, d, arm_q, cube_adr, cube, target_geom, robot_geoms, site, (-0.002, -0.002))
                    if reposition_path is None:
                        abort_reason = "reposition preflight failed"
                        break
                    print("REPOSITION PLAN", reposition_clearance, flush=True)
                    frozen = np.r_[d.ctrl[12:15], d.ctrl[17]]
                if d.time >= 26.0 and mid_path is None:
                    mid_path, mid_clearance = probe_offset(m, d, arm_q, cube_adr, cube, target_geom, robot_geoms, site, (-0.002, -0.002))
                    if mid_path is None:
                        abort_reason = "mid preflight failed"
                        break
                    print("MID PLAN", mid_clearance, flush=True)
                    print("MID REL START", rel_state(d, site, cube_adr), flush=True)
                if d.time >= 32.0 and held_path is None:
                    print("HOLD REL END", rel_state(d, site, cube_adr), flush=True)
                    from place_path_offset_low_debug import probe as held_probe
                    held_path, held_clearance = held_probe(m, d, arm_q, cube_adr, cube, target_geom, robot_geoms, site, (-0.002, -0.002))
                    print("HOLD REPLAN", held_path is not None, held_clearance, flush=True)
                    if held_path is None:
                        abort_reason = "held replan failed"
                        break
                if d.time >= 60.0:
                    abort_reason = "contact diagnostic timeout"
                    print("TIMEOUT", round(d.time, 3), flush=True)
                    break
                if d.time >= 43.0:
                    u5 = np.clip((d.time - 43.0) / 15.0, 0, 1)
                    arm_target = (1-u5) * held_path[2] + u5 * held_path[3]
                elif d.time >= 41.0:
                    arm_target = held_path[2]
                elif d.time >= 33.0:
                    u4 = np.clip((d.time - 33.0) / 8.0, 0, 1)
                    u4 = u4 * u4 * (3 - 2 * u4)
                    arm_target = (1-u4) * held_path[1] + u4 * held_path[2]
                elif d.time >= 32.0:
                    u4 = np.clip(d.time - 32.0, 0, 1)
                    arm_target = (1-u4) * held_path[0] + u4 * held_path[1]
                elif d.time >= 29.0:
                    arm_target = mid_path[1]
                elif d.time >= 26.0:
                    u3 = np.clip((d.time - 26.0) / 3.0, 0, 1)
                    arm_target = (1-u3) * mid_path[0] + u3 * mid_path[1]
                else:
                    u2 = np.clip((d.time - 21.0) / 3.0, 0, 1)
                    arm_target = (1-u2) * reposition_path[0] + u2 * reposition_path[1]
            else:
                u = np.clip((d.time - 15.0) / 4.0, 0, 1)
                arm_target = (1-u) * place_path[0] + u * place_path[1]
        track_err = arm_target - d.qpos[arm_q]
        if args.stage == "place" and d.time >= 29.0:
            if m.geom_type[cube] != mujoco.mjtGeom.mjGEOM_BOX or m.geom_type[target_geom] != mujoco.mjtGeom.mjGEOM_BOX:
                abort_reason = "clearance geometry unsupported"
                break
            rt = d.geom_xmat[target_geom].reshape(3, 3)
            rc = d.geom_xmat[cube].reshape(3, 3)
            center = rt.T @ (d.geom_xpos[cube] - d.geom_xpos[target_geom])
            half = float(np.dot(np.abs(rt[:, 2] @ rc), m.geom_size[cube, :3]))
            gap = float(center[2] - m.geom_size[target_geom, 2] - half)
            if gap <= 0.003:
                speed = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))
                forces = []
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if cube in (c.geom1, c.geom2):
                        f = np.zeros(6)
                        mujoco.mj_contactForce(m, d, ci, f)
                        forces.append((m.geom(c.geom1).name, m.geom(c.geom2).name, float(c.dist), f.tolist()))
                print("GRIPTRACE", round(d.time, 3), d.joint("finger_left_joint").qpos.copy(), d.joint("finger_right_joint").qpos.copy(), d.joint("finger_left_joint").qvel.copy(), d.joint("finger_right_joint").qvel.copy(), d.ctrl[15:17].copy(), d.actuator_force[15:17].copy(), forces, flush=True)
                print("NEARTRACE", round(d.time, 3), gap, speed, d.qvel[cube_vel:cube_vel+6].copy(), d.qacc[cube_vel:cube_vel+6].copy(), d.qfrc_constraint[cube_vel:cube_vel+6].copy(), [(m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name, float(c.dist)) for c in d.contact[:d.ncon] if cube in (c.geom1, c.geom2)], flush=True)
                inset = m.geom_size[target_geom, :2] - 0.003
                bad = d.time < 34.0 or speed > 0.004 or np.any(inset <= 0) or np.any(np.abs(center[:2]) > inset) or gap < -0.0002
                if bad:
                    abort_reason = "near approach limit"
                    print("ABORT", round(d.time, 3), abort_reason, gap, speed, center[:2], flush=True)
                    break
                if not near_reported:
                    print("NEAR ENTER", round(d.time, 3), gap, speed, center[:2], flush=True)
                    near_reported = True
        if args.stage == "place" and d.time >= 29.0:
            mid_track_bad = mid_track_bad + 1 if np.max(np.abs(track_err)) > 0.005 else 0
            if mid_track_bad * m.opt.timestep > 0.25:
                abort_reason = "mid tracking error"
                print("ABORT", round(d.time, 3), abort_reason, track_err, flush=True)
                break
        if args.stage == "place" and reposition_path is not None:
            track_bad_pos = track_bad_pos + 1 if np.max(np.abs(track_err)) > 0.03 else 0
            if track_bad_pos * m.opt.timestep > 0.25:
                abort_reason = "reposition tracking error"
                print("ABORT", round(d.time, 3), abort_reason, track_err, flush=True)
                break
        if args.stage == "place" and place_path is not None and d.time >= 15.0:
            track_bad = track_bad + 1 if np.max(np.abs(track_err)) > 0.15 else 0
            if track_bad * m.opt.timestep > 0.25:
                abort_reason = "high tracking error"
                print("ABORT", round(d.time, 3), abort_reason, track_err, flush=True)
                break
        integral = np.clip(integral + 2.0 * m.opt.timestep * track_err, -0.12, 0.12)
        arm_target = arm_target + np.clip(track_err + integral, -0.15, 0.15)
        d.ctrl[12:17] = np.r_[np.clip(arm_target[:3], m.actuator_ctrlrange[12:15, 0], m.actuator_ctrlrange[12:15, 1]), close, close]
        d.ctrl[17] = np.clip(arm_target[3], m.actuator_ctrlrange[17, 0], m.actuator_ctrlrange[17, 1])
        mujoco.mj_step(m, d)
        if d.time < 4.7 and not cube_hit_reported:
            hits = [(int(c.geom1), m.body(m.geom_bodyid[c.geom1]).name, m.geom(c.geom1).name, int(c.geom2), m.body(m.geom_bodyid[c.geom2]).name, m.geom(c.geom2).name, float(c.dist)) for c in d.contact[:d.ncon] if cube in (c.geom1, c.geom2) and ({int(c.geom1), int(c.geom2)} & robot_geoms)]
            if hits:
                print("EARLY CUBE ROBOT", d.time, hits, flush=True)
                abort_reason = "early cube contact"
                break
        if d.time < 4.7 and not cube_moved_reported and np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - p) > 0.01:
            print("EARLY CUBE MOVED", d.time, d.qpos[cube_adr:cube_adr+3] - p, flush=True)
            abort_reason = "early cube displacement"
            break
        contacts = [{c.geom1, c.geom2} for c in d.contact[:d.ncon]]

        # Simulation-only fail-fast checks. No hardware interface.
        pairs = {tuple(sorted((c.geom1, c.geom2))) for c in d.contact[:d.ncon]}
        bilateral = tuple(sorted((left, cube))) in pairs and tuple(sorted((right, cube))) in pairs
        err_now = float(np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site]))
        if placed and d.time >= 8.5 and not checked_grasp:
            checked_grasp = True
            if not bilateral or err_now > 0.05:
                abort_reason = "grasp not established before walking"
        if checked_grasp and abort_reason is None and 8.5 <= d.time < 70.0:
            missing_steps = 0 if bilateral else missing_steps + 1
            if err_now > 0.05 or missing_steps * m.opt.timestep > 0.2:
                abort_reason = "grasp lost"
            if d.qpos[2] < 0.2:
                abort_reason = "base too low"
        if any(support_geom in pair and pair & robot_geoms for pair in map(set, pairs)):
            stats["support_hit"] = True
            abort_reason = "pickup support collision"
            print("HIT", [(int(c.geom1), m.body(m.geom_bodyid[c.geom1]).name, m.geom(c.geom1).name, int(c.geom2), m.body(m.geom_bodyid[c.geom2]).name, m.geom(c.geom2).name, float(c.dist)) for c in d.contact[:d.ncon] if support_geom in (c.geom1, c.geom2)], "q", d.qpos[arm_q], "cmd", q_cmd, flush=True)
        if any(target_geom in pair and pair & robot_geoms for pair in map(set, pairs)):
            place_stats["robot_hit"] = True
            hit = next(pair for pair in map(set, pairs) if target_geom in pair and pair & robot_geoms)
            place_stats["hit_names"] = [(m.geom(i).name, int(i)) for i in hit]
            abort_reason = "target collision"
        if args.stage == "place" and d.time >= 15.0 and tuple(sorted((cube, target_geom))) in pairs:
            print("CONTACT POST STEP", round(d.time, 3), float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3])), [(float(c.dist), c.pos.copy()) for c in d.contact[:d.ncon] if {c.geom1, c.geom2} == {cube, target_geom}], flush=True)
            abort_reason = "premature target-cube contact"
        if abort_reason:
            print("ABORT", round(d.time, 3), abort_reason, "center error", err_now, flush=True)
            break
        if {cube, target_geom} in contacts:
            if place_stats["first_time"] is None:
                place_stats["first_time"] = float(d.time)
                place_stats["first_speed"] = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))
            if d.time < 70.0:
                place_stats["pre_release"] = True
        hits = [pair for pair in contacts if target_geom in pair and pair & robot_geoms]
        if hits and not place_stats["robot_hit"]:
            place_stats["robot_hit"] = True
            place_stats["hit_names"] = [(m.geom(i).name, int(i)) for i in hits[0]]
        lc = {left, cube} in contacts
        rc = {right, cube} in contacts
        if 8.5 < d.time < 13.5:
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
            u = np.clip((d.time - 15.0) / 3.0, 0, 1) if args.stage == "place" else 0.0
            overview = np.array([0.5 * (d.qpos[0] + d.qpos[cube_adr]), 0.5 * (d.qpos[1] + d.qpos[cube_adr + 1]), 0.36])
            viewer.cam.lookat[:] = (1 - u) * overview + u * d.qpos[cube_adr:cube_adr+3]
            v = np.clip((d.time - 20.0) / 2.0, 0, 1) if args.stage == "place" else 0.0
            viewer.cam.azimuth = 135 + 180 * v
            viewer.cam.elevation = -25 - 25 * u + 30 * v
            viewer.cam.distance = 1.6 - 0.9 * u
            viewer.sync()
            delay = start + d.time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    if viewer is not None and viewer.is_running():
        until = time.monotonic() + 3.0
        while viewer.is_running() and time.monotonic() < until:
            viewer.sync()
            time.sleep(0.05)
out = root / "results" / f"mission_contact_trial_{args.stage}.csv"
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
place_ok = on_target and not finger_contact and speed < 0.03 and np.linalg.norm(pos[:2] - d.geom_xpos[target_geom, :2]) < 0.04 and place_stats["pre_release"] and not place_stats["robot_hit"] and place_stats["first_speed"] is not None and place_stats["first_speed"] < 0.05
if args.stage == "place": print("PLACE", "position", pos, "speed", speed, "on target", on_target, "finger contact", finger_contact, "PASS", place_ok)

if args.stage == "place": print("PLACEMENT TRACE", place_stats)

import sys
print('GUARD:', abort_reason or 'completed')
completed = d.time >= end_time - 0.01
holding = rise > 0.04 and distance < 0.05 and bool(last[7]) and bool(last[8]) and d.qpos[2] > 0.2
stage_ok = (args.stage == "pick" and holding) or (args.stage == "carry" and holding and success) or (args.stage == "place" and success and place_ok)
passed = completed and stage_ok and abort_reason is None
print("STAGE", args.stage, "completed", completed, "holding", holding, "PASS", passed, flush=True)
sys.exit(0 if completed and stage_ok and abort_reason is None else 1)
