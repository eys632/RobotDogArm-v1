from pathlib import Path
src = Path("bent_pick.py").read_text()
def repl(old, new):
    global src
    assert src.count(old) == 1, (old, src.count(old))
    src = src.replace(old, new)
repl('abort_reason = None', 'abort_reason = None\narm_ids = [m.joint(n).id for n in ("arm_yaw", "arm_shoulder", "arm_elbow")]\narm_v = [int(m.jnt_dofadr[i]) for i in arm_ids]\narm_q = [int(m.jnt_qposadr[i]) for i in arm_ids]\nq_cmd = np.array([0.8, -1.1, 1.1])\nalignment_checked = False')
old = 'extra = 0.4 * (1 - lower) + 0.14 * lower * (1 - lift) + 0.6 * lift\n        d.ctrl[12:17] = np.r_[q_arm + [0, -extra, extra], close, close]'
new = '''if 2.0 <= d.time < 3.7:
            desired = d.qpos[cube_adr:cube_adr+3].copy() + [0, 0, 0.03 * (1 - lower)]
            jac = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jac, None, site)
            j = jac[:, arm_v]
            delta = j.T @ np.linalg.solve(j @ j.T + 0.0025 * np.eye(3), desired - d.site_xpos[site])
            q_cmd = np.clip(q_cmd + np.clip(0.015 * delta, -0.002, 0.002), m.actuator_ctrlrange[12:15, 0], m.actuator_ctrlrange[12:15, 1])
        if d.time >= 3.7 and not alignment_checked:
            alignment_checked = True
            err = np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site])
            pitch = d.qpos[arm_q[1]] + d.qpos[arm_q[2]]
            print("alignment", d.time, err, pitch, flush=True)
            if err > 0.01 or abs(pitch) > 0.15:
                abort_reason = "alignment not reached"
                print("ABORT", abort_reason, flush=True)
                break
        arm_target = q_cmd + [0, -0.46 * lift, 0.46 * lift]
        d.ctrl[12:17] = np.r_[np.clip(arm_target, m.actuator_ctrlrange[12:15, 0], m.actuator_ctrlrange[12:15, 1]), close, close]'''
repl(old, new)
repl('f"bent_pick_{args.stage}.csv"', 'f"servo_pick_{args.stage}.csv"')
Path("servo_pick.py").write_text(src)

