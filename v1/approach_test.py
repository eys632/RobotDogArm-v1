"""Contact-only grasp/lift smoke test; cube initialized on a narrow support."""
import csv, time, argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import nullcontext
import mujoco
import mujoco.viewer
import numpy as np
from arm_demo import STAND
root = Path(__file__).resolve().parent
folder = root / "model" / "unitree_go2"
scene = ET.parse(folder / "gripper_scene.xml")
world = ET.SubElement(scene.getroot(), "worldbody")
body = ET.SubElement(world, "body", name="support_body", mocap="true", pos="0 0 0.1")
ET.SubElement(body, "geom", name="test_support", type="box", size="0.03 0.014 0.005", rgba="0.4 0.4 0.4 1")
scene.write(folder / "grasp_test_scene.xml", encoding="unicode")
m = mujoco.MjModel.from_xml_path(str(folder / "grasp_test_scene.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
for name, pos in (("arm_yaw", 0), ("arm_shoulder", -0.4), ("arm_elbow", 0.4)):
    d.qpos[m.joint(name).qposadr[0]] = pos
d.ctrl[12:17] = [0, -0.4, 0.4, 0, 0]
mujoco.mj_forward(m, d)
cube_adr = m.joint("cube_free").qposadr[0]
cube_vel = m.joint("cube_free").dofadr[0]
site = m.site("grasp_center").id
support = m.body("support_body").mocapid[0]
cube = m.geom("cube_geom").id
left = m.geom("left_pad").id
right = m.geom("right_pad").id
ap = argparse.ArgumentParser()
ap.add_argument("--gui", action="store_true")
args = ap.parse_args()
view = mujoco.viewer.launch_passive(m, d) if args.gui else nullcontext()
rows = []
placed = False
start_z = None
start = time.monotonic()
with view as viewer:
    while d.time < 7.5 and (viewer is None or viewer.is_running()):
        if d.time >= 2.0 and not placed:
            probe = mujoco.MjData(m)
            probe.qpos[:] = d.qpos
            for name in ("arm_yaw", "arm_shoulder", "arm_elbow"):
                probe.qpos[m.joint(name).qposadr[0]] = 0
            mujoco.mj_forward(m, probe)
            p = probe.site_xpos[site].copy()
            d.qpos[cube_adr:cube_adr+3] = p
            mujoco.mju_mat2Quat(d.qpos[cube_adr+3:cube_adr+7], probe.site_xmat[site])
            d.qvel[cube_vel:cube_vel+6] = 0
            d.mocap_pos[support] = p + [0, 0, -0.025]
            mujoco.mj_forward(m, d)
            start_z = p[2]
            placed = True
        torque = 80.0 * (STAND - d.qpos[7:19]) - 2.0 * d.qvel[6:18]
        d.ctrl[:12] = np.clip(torque, m.actuator_ctrlrange[:12,0], m.actuator_ctrlrange[:12,1])
        lower = np.clip((d.time - 2.0) / 1.5, 0, 1)
        lift = np.clip((d.time - 4.6) / 1.5, 0, 1)
        angle = 0.4 * (1 - lower + lift) + 0.14 * lower * (1 - lift)
        close = 0.026 if d.time >= 3.7 else 0
        d.ctrl[12:17] = [0, -angle, angle, close, close]
        mujoco.mj_step(m, d)
        contacts = [{c.geom1, c.geom2} for c in d.contact[:d.ncon]]
        lc = {left, cube} in contacts
        rc = {right, cube} in contacts
        if placed:
            rows.append([d.time, *d.qpos[cube_adr:cube_adr+3], *d.site_xpos[site], int(lc), int(rc)])
        if viewer is not None:
            viewer.sync()
            delay = start + d.time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
out = root / "results" / "approach_test.csv"
out.parent.mkdir(exist_ok=True)
with out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time", "cube_x", "cube_y", "cube_z", "site_x", "site_y", "site_z", "left_contact", "right_contact"])
    w.writerows(rows)
if not rows:
    raise RuntimeError("Test ended before setup")
last = rows[-1]
rise = last[3] - start_z
distance = np.linalg.norm(np.array(last[1:4]) - np.array(last[4:7]))
success = rise > 0.04 and distance < 0.04 and bool(last[7]) and bool(last[8])
print(f"cube rise={rise:.4f}m, center error={distance:.4f}m, final L/R contacts={last[7:9]}, PASS={success}")
print(f"Saved {len(rows)} samples to {out}; known-pose setup; scripted approach, no visual perception.")
