from pathlib import Path
s = Path("servo_pick.py").read_text()
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)
rep('from ik_solver import solve_xyz', 'from ik_wrist import solve\nfrom wrist_path_plan import plan')
rep('"gripper_scene.xml"', '"wrist_scene.xml"')
rep('"grasp_test_scene.xml"', '"wrist_path_test_scene.xml"', 2)
rep('d.ctrl[12:17] = [0.8, -1.1, 1.1, 0, 0]', 'd.ctrl[12:17] = [0.8, -1.1, 1.1, 0, 0]\nd.ctrl[17] = 0')
rep('calib.ctrl[12:17] = [0.8, -1.1, 1.1, 0, 0]', 'calib.ctrl[12:17] = [0.8, -1.1, 1.1, 0, 0]\n    calib.ctrl[17] = 0')
rep('("arm_yaw", "arm_shoulder", "arm_elbow")', '("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist")', 2)
rep('solve_xyz(m, probe, p, tol=0.001)', 'solve(m, probe, p)')
rep('abs(q_arm[1] + q_arm[2])', 'abs(q_arm[1] + q_arm[2] + q_arm[3])')
rep('q_cmd = np.array([0.8, -1.1, 1.1])', 'q_cmd = np.array([0.8, -1.1, 1.1, 0.0])\napproach_path = None')
assert s.count('7.5') >= 5
s = s.replace('7.5', '8.5')
rep('d.time - 4.6', 'd.time - 5.6')
rep('close = 0.026 if 3.7 <= d.time', 'close = 0.026 if 4.7 <= d.time')
rep('servo_pick_', 'wrist_path_pick_')
start = s.index('        if 2.0 <= d.time < 3.7:')
end = s.index('        mujoco.mj_step(m, d)', start)
block = '''        if d.time >= 2.0 and approach_path is None:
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
        d.ctrl[12:17] = np.r_[np.clip(arm_target[:3], m.actuator_ctrlrange[12:15, 0], m.actuator_ctrlrange[12:15, 1]), close, close]
        d.ctrl[17] = np.clip(arm_target[3], m.actuator_ctrlrange[17, 0], m.actuator_ctrlrange[17, 1])
'''
s = s[:start] + block + s[end:]
Path("wrist_path_pick.py").write_text(s)
