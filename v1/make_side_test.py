from pathlib import Path
s = Path("carry_test.py").read_text()
def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
replace('("arm_yaw", 0), ("arm_shoulder", -0.4)', '("arm_yaw", 0.8), ("arm_shoulder", -0.4)')
replace('d.ctrl[12:17] = [0, -0.4, 0.4, 0, 0]', 'd.ctrl[12:17] = [0.8, -0.4, 0.4, 0, 0]')
replace('mujoco.mj_forward(m, probe)', 'probe.qpos[m.joint("arm_yaw").qposadr[0]] = 0.8\n            mujoco.mj_forward(m, probe)')
replace('d.mocap_pos[support] = p + [0, 0, -0.025]', 'd.mocap_pos[support] = p + [0, 0, -0.025]\n            d.mocap_quat[support] = d.qpos[cube_adr+3:cube_adr+7]')
replace('d.ctrl[12:17] = [0, -angle, angle, close, close]', 'd.ctrl[12:17] = [0.8, -angle, angle, close, close]')
replace('"carry_test.csv"', '"carry_side_test.csv"')
Path("carry_side_test.py").write_text(s)
print("Created carry_side_test.py")
