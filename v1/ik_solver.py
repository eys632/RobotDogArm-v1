"""Simulation-only XYZ inverse kinematics for the simplified arm.
It does not constrain orientation, check collisions, or command a robot.
"""
from pathlib import Path
import numpy as np
import mujoco
NAMES = ("arm_yaw", "arm_shoulder", "arm_elbow")
def solve_xyz(model, reference, target, tol=0.002):
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("target must be finite XYZ")
    ids = [model.joint(n).id for n in NAMES]
    qa = [int(model.jnt_qposadr[i]) for i in ids]
    va = [int(model.jnt_dofadr[i]) for i in ids]
    limits = model.jnt_range[ids]
    site = model.site("grasp_center").id
    seeds = [reference.qpos[qa].copy(), np.array([0.8, -0.35, 0.7]), np.array([0.8, 0.35, -0.7])]
    best_q, best_err = None, float("inf")
    for seed in seeds:
        d = mujoco.MjData(model)
        d.qpos[:] = reference.qpos
        d.qpos[qa] = np.clip(seed, limits[:, 0], limits[:, 1])
        for _ in range(200):
            mujoco.mj_forward(model, d)
            error = target - d.site_xpos[site]
            err = float(np.linalg.norm(error))
            if err < best_err:
                best_q, best_err = d.qpos[qa].copy(), err
            if err <= tol:
                return best_q, best_err
            jp = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, d, jp, None, site)
            j = jp[:, va]
            dq = j.T @ np.linalg.solve(j @ j.T + 0.01**2 * np.eye(3), error)
            d.qpos[qa] = np.clip(d.qpos[qa] + np.clip(dq, -0.15, 0.15), limits[:, 0], limits[:, 1])
    return None, best_err
if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "model" / "unitree_go2"
    model = mujoco.MjModel.from_xml_path(str(root / "gripper_scene.xml"))
    ref = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, ref, 0)
    ids = [model.joint(n).id for n in NAMES]
    qa = [int(model.jnt_qposadr[i]) for i in ids]
    site = model.site("grasp_center").id
    for q in ([0.65, -0.5, 0.85], [1.0, -0.65, 1.1], [0.3, 0.35, -0.7]):
        sample = mujoco.MjData(model)
        sample.qpos[:] = ref.qpos
        sample.qpos[qa] = q
        mujoco.mj_forward(model, sample)
        target = sample.site_xpos[site].copy()
        solution, error = solve_xyz(model, ref, target)
        print("reachable", q, "solution", solution, "error", error)
        assert solution is not None and error <= 0.002
    solution, error = solve_xyz(model, ref, target + [2, 0, 0])
    print("unreachable", solution, "error", error)
    assert solution is None
