"""Experimental position + relative pitch IK for wrist model; not hardware."""
from pathlib import Path
import numpy as np
import mujoco
NAMES = ("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist")
def solve(model, reference, target, pitch=0.0):
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all() or not np.isfinite(pitch):
        raise ValueError("target and pitch must be finite")
    ids = [model.joint(n).id for n in NAMES]
    qa = [int(model.jnt_qposadr[j]) for j in ids]
    va = [int(model.jnt_dofadr[j]) for j in ids]
    limits = model.jnt_range[ids]
    site = model.site("grasp_center").id
    seeds = [reference.qpos[qa].copy(), np.array([0.8, -0.35, 0.7, -0.35]), np.array([0.8, 0.35, -0.7, 0.35])]
    seeds += [np.array([reference.qpos[qa][0], a, b, pitch-a-b]) for a in (-1.4,-0.7,0.0,0.7) for b in (-1.4,-0.7,0.0,0.7,1.4)]
    best_score = float("inf")
    best_errors = (float("inf"), float("inf"))
    for seed in seeds:
        d = mujoco.MjData(model)
        d.qpos[:] = reference.qpos
        d.qpos[qa] = np.clip(seed, limits[:, 0], limits[:, 1])
        for _ in range(800):
            mujoco.mj_forward(model, d)
            delta = target - d.site_xpos[site]
            angle = pitch - float(np.sum(d.qpos[qa[1:]]))
            pe, ae = float(np.linalg.norm(delta)), abs(angle)
            score = pe + 0.1 * ae
            if score < best_score:
                best_score, best_errors = score, (pe, ae)
            if pe < 0.002 and ae < 0.02:
                return d.qpos[qa].copy(), (pe, ae)
            jp = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, d, jp, None, site)
            j = np.vstack((jp[:, va], [0, 0.1, 0.1, 0.1]))
            residual = np.r_[delta, 0.1 * angle]
            dq = j.T @ np.linalg.solve(j @ j.T + 0.01**2 * np.eye(4), residual)
            d.qpos[qa] = np.clip(d.qpos[qa] + np.clip(dq, -0.15, 0.15), limits[:, 0], limits[:, 1])
    return None, best_errors
if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "model" / "unitree_go2"
    m = mujoco.MjModel.from_xml_path(str(root / "wrist_scene.xml"))
    ref = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, ref, 0)
    qa = [int(m.jnt_qposadr[m.joint(n).id]) for n in NAMES]
    ref.qpos[qa] = [0.8, 0, 0, 0]
    mujoco.mj_forward(m, ref)
    target = ref.site_xpos[m.site("grasp_center").id].copy()
    for offset in ([0,0,0], [0.03,0,0], [-0.03,0,0], [0,0.03,0], [0,-0.03,0], [0,0,0.03], [0,0,-0.03], [2,0,0]):
        q, errors = solve(m, ref, target + offset)
        print("offset", offset, "solution", q, "errors", errors, flush=True)
        if q is not None:
            check = mujoco.MjData(m)
            check.qpos[:] = ref.qpos
            check.qpos[qa] = q
            mujoco.mj_forward(m, check)
            assert np.linalg.norm(check.site_xpos[m.site("grasp_center").id] - target - offset) < 0.002
            assert abs(sum(q[1:])) < 0.02
        if offset == [0,0,0]:
            assert q is not None
        if offset == [2,0,0]:
            assert q is None
