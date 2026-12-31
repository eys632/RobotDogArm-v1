"""Experimental sampled preflight; not a continuous collision or safety guarantee."""
import numpy as np
import mujoco
from ik_wrist import solve, NAMES
def plan(m, live, cube_adr, support_geom, cube_geom, robot_geoms):
    qa = [int(m.joint(n).qposadr[0]) for n in NAMES]
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = live.qpos
    scratch.mocap_pos[:] = live.mocap_pos
    scratch.mocap_quat[:] = live.mocap_quat
    target = live.qpos[cube_adr:cube_adr+3].copy()
    path = [live.qpos[qa].copy()]
    for height in np.linspace(0.04, 0.0, 5):
        scratch.qpos[qa] = path[-1]
        q, err = solve(m, scratch, target + [0, 0, height])
        if q is None and height > 0.039:
            scratch.qpos[qa] = [0.8, -0.7, 0.7, 0.0]
            q, err = solve(m, scratch, target + [0, 0, height])
            print("FALLBACK SEED", height, q is not None, err, flush=True)
        if q is None:
            return None, f"IK failed at height {height:.3f}: {err}"
        path.append(q)
    for segment, (a, b) in enumerate(zip(path[:-1], path[1:])):
        for t in np.linspace(0, 1, 61 if segment == 0 else 13):
            scratch.qpos[qa] = a * (1 - t) + b * t
            mujoco.mj_forward(m, scratch)
            for c in scratch.contact[:scratch.ncon]:
                pair = {int(c.geom1), int(c.geom2)}
                if pair & {support_geom, cube_geom} and pair & robot_geoms:
                    names = (m.geom(c.geom1).name, m.geom(c.geom2).name)
                    return None, f"sampled obstacle contact at {segment}:{t:.3f} {names}"
    return path, None
