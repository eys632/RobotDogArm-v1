from pathlib import Path
src = Path("mission_sim.py").read_text()
def replace_once(old, new):
    global src
    assert src.count(old) == 1, (old, src.count(old))
    src = src.replace(old, new)
replace_once("from arm_demo import STAND, gait", "from arm_demo import STAND, gait\nfrom ik_solver import solve_xyz")
replace_once('("arm_shoulder", -0.4), ("arm_elbow", 0.4)', '("arm_shoulder", -1.1), ("arm_elbow", 1.1)')
assert src.count("[0.8, -0.4, 0.4, 0, 0]") == 2
src = src.replace("[0.8, -0.4, 0.4, 0, 0]", "[0.8, -1.1, 1.1, 0, 0]")
replace_once('args = ap.parse_args()', 'args = ap.parse_args()\nif args.stage != "pick":\n    raise SystemExit("experimental bent-pick only")')
replace_once('probe.qpos[m.joint("arm_yaw").qposadr[0]] = 0.8', 'probe.qpos[m.joint("arm_yaw").qposadr[0]] = 0.8\nprobe.qpos[m.joint("arm_shoulder").qposadr[0]] = -0.7\nprobe.qpos[m.joint("arm_elbow").qposadr[0]] = 0.7')
replace_once('d.qpos[cube_adr:cube_adr+3] = p', 'q_arm, ik_error = solve_xyz(m, probe, p, tol=0.001)\nif q_arm is None or abs(q_arm[1] + q_arm[2]) > 0.12:\n    raise SystemExit(f"experimental IK rejected: {ik_error}")\nprint("known-pose IK", q_arm, ik_error, flush=True)\nd.qpos[cube_adr:cube_adr+3] = p')
replace_once('d.ctrl[12:17] = [0.8, -angle, angle, close, close]', 'extra = 0.4 * (1 - lower) + 0.14 * lower * (1 - lift) + 0.6 * lift\n        d.ctrl[12:17] = np.r_[q_arm + [0, -extra, extra], close, close]')
replace_once('f"mission_sim_{args.stage}.csv"', 'f"bent_pick_{args.stage}.csv"')
Path("bent_pick.py").write_text(src)

