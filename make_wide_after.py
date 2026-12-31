from pathlib import Path
p = Path("feedback_place.py").read_text()
old = "        close = 0.026 if 3.7 <= d.time < 21.0 else 0"
new = '        if d.time >= 21.0:\n            for name in ("finger_left_joint", "finger_right_joint"):\n                m.jnt_range[m.joint(name).id, 0] = -0.02\n            for name in ("finger_left_motor", "finger_right_motor"):\n                m.actuator_ctrlrange[m.actuator(name).id, 0] = -0.02\n        close = 0.026 if 3.7 <= d.time < 21.0 else (-0.02 if d.time >= 21.0 else 0)'
assert p.count(old) == 1
p = p.replace(old, new).replace("feedback_place.csv", "feedback_wide_after.csv")
Path("feedback_wide_after.py").write_text(p)
