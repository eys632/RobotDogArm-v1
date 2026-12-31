"""Offline sampled approach probe only; not a controller or safety proof."""
from pathlib import Path
import numpy as np
import mujoco
from arm_demo import STAND
from ik_wrist import solve, NAMES
root = Path(__file__).resolve().parent
m = mujoco.MjModel.from_xml_path(str(root / "model" / "unitree_go2" / "wrist_test_scene.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
qa = [int(m.joint(n).qposadr[0]) for n in NAMES]
d.qpos[qa] = [0.8, -1.1, 1.1, 0]
d.ctrl[12:17] = [0.8, -1.1, 1.1, 0, 0]
d.ctrl[17] = 0
while d.time < 2.0:
    torque = 80.0 * (STAND - d.qpos[7:19]) - 2.0 * d.qvel[6:18]
    d.ctrl[:12] = np.clip(torque, m.actuator_ctrlrange[:12, 0], m.actuator_ctrlrange[:12, 1])
    mujoco.mj_step(m, d)
qstart = d.qpos[qa].copy()
ref = mujoco.MjData(m)
ref.qpos[:] = d.qpos
ref.qpos[qa] = [0.8, -0.7, 0.7, 0]
mujoco.mj_forward(m, ref)
site = m.site("grasp_center").id
center = ref.site_xpos[site].copy()
quat = np.empty(4)
mujoco.mju_mat2Quat(quat, ref.site_xmat[site])
cube_adr = int(m.joint("cube_free").qposadr[0])
support_mocap = int(m.body("support_body").mocapid[0])
obstacles = [m.geom("test_support").id, m.geom("cube_geom").id]
robot_root = m.body_rootid[m.body("base").id]
robot_geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == robot_root]
cases = [("nominal", (0, 0, 0)), ("px", (0.01, 0, 0)), ("nx", (-0.01, 0, 0)), ("py", (0, 0.01, 0)), ("ny", (0, -0.01, 0)), ("pz", (0, 0, 0.01)), ("nz", (0, 0, -0.01))]
for name, offset in cases:
    trial = mujoco.MjData(m)
    trial.qpos[:] = d.qpos
    trial.mocap_pos[:] = d.mocap_pos
    trial.mocap_quat[:] = d.mocap_quat
    target = center + np.array(offset)
    trial.qpos[cube_adr:cube_adr+3] = target
    trial.qpos[cube_adr+3:cube_adr+7] = quat
    trial.mocap_pos[support_mocap] = target + [0, 0, -0.025]
    trial.mocap_quat[support_mocap] = quat
    mujoco.mj_forward(m, trial)
    waypoints = [qstart.copy()]
    for height in np.linspace(0.06, 0.0, 7):
        trial.qpos[qa] = waypoints[-1]
        q, err = solve(m, trial, target + [0, 0, height])
        if q is None:
            print(name, "IK_FAIL", height, err, flush=True)
            break
        waypoints.append(q)
    if len(waypoints) != 8:
        continue
    best = {obs: (0.2, "", -1, 0.0) for obs in obstacles}
    first = {}
    for segment, (a, b) in enumerate(zip(waypoints[:-1], waypoints[1:])):
        for t in np.linspace(0, 1, 61 if segment == 0 else 13):
            trial.qpos[qa] = a * (1 - t) + b * t
            mujoco.mj_forward(m, trial)
            for c in trial.contact[:trial.ncon]:
                for obs in obstacles:
                    if obs in (c.geom1, c.geom2):
                        other = c.geom2 if c.geom1 == obs else c.geom1
                        if other in robot_geoms and obs not in first:
                            first[obs] = (m.geom(other).name, segment, float(t), float(c.dist))
            for obs in obstacles:
                for g in robot_geoms:
                    if not ((m.geom_contype[g] & m.geom_conaffinity[obs]) or (m.geom_contype[obs] & m.geom_conaffinity[g])):
                        continue
                    distance = mujoco.mj_geomDistance(m, trial, g, obs, 0.2, np.zeros(6))
                    if distance < best[obs][0]:
                        best[obs] = (distance, m.geom(g).name, segment, t)
    print(name, "support", best[obstacles[0]], "cube", best[obstacles[1]], "contacts", first, flush=True)
# Positive control: intentionally place support inside the palm.
trial.qpos[qa] = qstart
mujoco.mj_forward(m, trial)
palm = m.geom("palm").id
trial.mocap_pos[support_mocap] = trial.geom_xpos[palm]
trial.mocap_quat[support_mocap] = [1, 0, 0, 0]
mujoco.mj_forward(m, trial)
hits = [(m.geom(c.geom1).name, m.geom(c.geom2).name, float(c.dist)) for c in trial.contact[:trial.ncon] if obstacles[0] in (c.geom1, c.geom2)]
print("POSITIVE_CONTROL", hits, "distance", mujoco.mj_geomDistance(m, trial, palm, obstacles[0], 0.2, np.zeros(6)), flush=True)
