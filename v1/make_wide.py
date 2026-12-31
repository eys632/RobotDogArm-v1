from pathlib import Path
p = Path("feedback_place.py").read_text()
old = "d = mujoco.MjData(m)"
new = 'for name in ("finger_left_joint", "finger_right_joint"):\n    m.jnt_range[m.joint(name).id, 0] = -0.02\nfor name in ("finger_left_motor", "finger_right_motor"):\n    m.actuator_ctrlrange[m.actuator(name).id, 0] = -0.02\nd = mujoco.MjData(m)'
assert p.count(old) == 1
p = p.replace(old, new)
old = "close = 0.026 if 3.7 <= d.time < 21.0 else 0"
new = "close = 0.026 if 3.7 <= d.time < 21.0 else (-0.02 if d.time >= 21.0 else 0)"
assert p.count(old) == 1
p = p.replace(old, new).replace("feedback_place.csv", "feedback_wide.csv")
Path("feedback_wide.py").write_text(p)
