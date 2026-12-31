"""Diagnostic sampled target checks with a rigid carried cube; not a safety guarantee."""
import numpy as np
import mujoco
from ik_wrist import solve
def probe(m, live, arm_q, cube_adr, cube_geom, target_geom, robot_geoms, site, scene, folder):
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
    cube_goal = live.geom_xpos[target_geom].copy() + np.array([0, 0, 0.0255])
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
            pos = live.geom_xpos[m.geom("left_pad").id] + np.array([0, 0, 0.027])
            scene.find(".//geom[@name=\"target_support\"]").set("pos", " ".join(map(str, pos)))
            test_xml = folder / "wrist_robot_positive_scene.xml"
            scene.write(test_xml, encoding="unicode")
            m = mujoco.MjModel.from_xml_path(str(test_xml))
            s = mujoco.MjData(m)
            s.qpos[:] = live.qpos
            s.mocap_pos[:] = live.mocap_pos
            s.mocap_quat[:] = live.mocap_quat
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
            return path, clearance
    return None, None
