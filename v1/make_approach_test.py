from pathlib import Path
s = Path("grasp_test.py").read_text()
def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
replace('for name in ("arm_yaw", "arm_shoulder", "arm_elbow"):\n    d.qpos[m.joint(name).qposadr[0]] = 0', 'for name, pos in (("arm_yaw", 0), ("arm_shoulder", -0.4), ("arm_elbow", 0.4)):\n    d.qpos[m.joint(name).qposadr[0]] = pos')
replace('d.ctrl[12:17] = 0', 'd.ctrl[12:17] = [0, -0.4, 0.4, 0, 0]')
replace('while d.time < 6.5', 'while d.time < 7.5')
replace('p = d.site_xpos[site].copy()', 'probe = mujoco.MjData(m)\n            probe.qpos[:] = d.qpos\n            for name in ("arm_yaw", "arm_shoulder", "arm_elbow"):\n                probe.qpos[m.joint(name).qposadr[0]] = 0\n            mujoco.mj_forward(m, probe)\n            p = probe.site_xpos[site].copy()')
replace('d.site_xmat[site])', 'probe.site_xmat[site])')
replace('lift = np.clip((d.time - 3.5) / 1.5, 0, 1)\n        d.ctrl[12:17] = [0, -0.4 * lift, 0.4 * lift, 0.026 if placed else 0, 0.026 if placed else 0]', 'lower = np.clip((d.time - 2.0) / 1.5, 0, 1)\n        lift = np.clip((d.time - 4.6) / 1.5, 0, 1)\n        angle = 0.4 * (1 - lower + lift) + 0.14 * lower * (1 - lift)\n        close = 0.026 if d.time >= 3.7 else 0\n        d.ctrl[12:17] = [0, -angle, angle, close, close]')
replace('"grasp_test.csv"', '"approach_test.csv"')
replace('initial cube placement is scripted, not autonomous perception.', 'known-pose setup; scripted approach, no visual perception.')
Path("approach_test.py").write_text(s)
print("Created approach_test.py")
