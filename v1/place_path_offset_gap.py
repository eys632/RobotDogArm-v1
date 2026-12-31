"""Diagnostic sampled target checks with a rigid carried cube; not a safety guarantee."""
import numpy as np
import mujoco
from ik_wrist import solve
def probe(m, live, arm_q, cube_adr, cube_geom, target_geom, robot_geoms, site, offset):
    s = mujoco.MjData(m)
    s.qpos[:] = live.qpos
    s.mocap_pos[:] = live.mocap_pos
    s.mocap_quat[:] = live.mocap_quat
    mujoco.mj_forward(m, s)
    r0 = s.site_xmat[site].reshape(3, 3).copy()
    c0 = s.qpos[cube_adr:cube_adr+3].copy()
    relpos = r0.T @ (c0 - s.site_xpos[site])
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, s.qpos[cube_adr+3:cube_adr+7])
    relrot = r0.T @ mat.reshape(3, 3)
    cube_goal = live.geom_xpos[target_geom].copy() + np.array([offset[0], offset[1], 0.0255])
    site_goal = cube_goal - (c0 - live.site_xpos[site])
    print("PATH GOAL", cube_goal, site_goal, flush=True)
    for clearance in (0.03, 0.02, 0.01):
        s.qpos[:] = live.qpos
        path = [s.qpos[arm_q].copy()]
        failure = None
        for height in (clearance, clearance / 2, 0.0):
            s.qpos[arm_q] = path[-1]
            q, err = solve(m, s, site_goal + [0, 0, height], 0.0)
            if q is None:
                failure = ("IK", height, err)
                break
            path.append(q.copy())
        if failure is None:
            for seg, (a, b) in enumerate(zip(path[:-1], path[1:])):
                for t in np.linspace(0, 1, 61):
                    s.qpos[arm_q] = a * (1 - t) + b * t
                    mujoco.mj_forward(m, s)
                    r = s.site_xmat[site].reshape(3, 3).copy()
                    s.qpos[cube_adr:cube_adr+3] = s.site_xpos[site] + r @ relpos
                    quat = np.empty(4)
                    mujoco.mju_mat2Quat(quat, (r @ relrot).reshape(9))
                    s.qpos[cube_adr+3:cube_adr+7] = quat
                    mujoco.mj_forward(m, s)
                    final = seg == len(path) - 2 and t == 1
                    for contact in s.contact[:s.ncon]:
                        pair = {int(contact.geom1), int(contact.geom2)}
                        if target_geom in pair and pair & robot_geoms:
                            failure = ("target-robot", seg, float(t), tuple(m.geom(i).name for i in pair))
                            break
                        if target_geom in pair and cube_geom in pair and not final:
                            failure = ("early target-cube", seg, float(t), float(contact.dist))
                            break
                    if failure is not None:
                        break
                if failure is not None:
                    break
        if failure is None:
            error = float(np.linalg.norm(s.qpos[cube_adr:cube_adr+3] - cube_goal))
            if error > 0.003:
                failure = ("final cube error", error)
        print("PATH candidate", clearance, "failure", failure, flush=True)
        if failure is None:
            print("WAYPOINTS", np.asarray(path), flush=True)
            print("JOINT JUMPS", np.max(np.abs(np.diff(np.asarray(path), axis=0)), axis=1), flush=True)
            local = s.geom_xmat[target_geom].reshape(3,3).T @ (s.qpos[cube_adr:cube_adr+3] - s.geom_xpos[target_geom])
            print("FINAL LOCAL CUBE", local, "QUAT", s.qpos[cube_adr+3:cube_adr+7], flush=True)
            print("FINAL SUPPORT CONTACT", [(float(c.dist), c.pos.copy()) for c in s.contact[:s.ncon] if target_geom in (c.geom1,c.geom2) and cube_geom in (c.geom1,c.geom2)], flush=True)
            # Scratch-only geometric counterfactual; never command this pose.
            assert m.geom_type[cube_geom] == mujoco.mjtGeom.mjGEOM_BOX and m.geom_type[target_geom] == mujoco.mjtGeom.mjGEOM_BOX
            target_R = s.geom_xmat[target_geom].reshape(3, 3)
            cube_R = s.geom_xmat[cube_geom].reshape(3, 3)
            center = target_R.T @ (s.geom_xpos[cube_geom] - s.geom_xpos[target_geom])
            half = float(np.dot(np.abs(target_R[:, 2] @ cube_R), m.geom_size[cube_geom, :3]))
            gap = float(center[2] - m.geom_size[target_geom, 2] - half)
            print("FINAL PLANE GAP", gap, "HALF EXTENT", half, flush=True)
            s.qpos[cube_adr:cube_adr+3] -= target_R[:, 2] * (gap + 0.0001)
            mujoco.mj_forward(m, s)
            print("COUNTERFACTUAL CONTACT", [(float(c.dist), c.pos.copy()) for c in s.contact[:s.ncon] if {int(c.geom1), int(c.geom2)} == {target_geom, cube_geom}], flush=True)
            return path, clearance
    return None, None
