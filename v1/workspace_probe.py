from pathlib import Path
import numpy as np
import mujoco
from ik_solver import solve_xyz, NAMES
m = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "model" / "unitree_go2" / "gripper_scene.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
qa = [m.jnt_qposadr[m.joint(n).id] for n in NAMES]
site = m.site("grasp_center").id
offsets = [(0,0,0), (0.01,0,0), (-0.01,0,0), (0,0.01,0), (0,-0.01,0), (0,0,0.01), (0,0,-0.01)]
for bend in (0.0, 0.4, 0.7):
    d.qpos[qa] = [0.8, -bend, bend]
    mujoco.mj_forward(m, d)
    center = d.site_xpos[site].copy()
    for offset in offsets:
        q, err = solve_xyz(m, d, center + np.array(offset), tol=0.001)
        print(bend, offset, "q", q, "pitch", None if q is None else q[1] + q[2], "error", err)

