from pathlib import Path
s = Path("approach_test.py").read_text()
def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
replace('from arm_demo import STAND', 'from arm_demo import STAND, gait')
replace('start_z = None', 'start_z = None\nwalk_start_x = None')
replace('while d.time < 7.5', 'while d.time < 13.5')
replace('torque = 80.0 * (STAND - d.qpos[7:19])', 'if d.time >= 7.5 and walk_start_x is None:\n            walk_start_x = float(d.qpos[0])\n        target = STAND if d.time < 7.5 else gait(d.time - 7.5)\n        torque = 80.0 * (target - d.qpos[7:19])')
replace('"approach_test.csv"', '"carry_test.csv"')
replace('success = rise > 0.04 and distance < 0.04 and bool(last[7]) and bool(last[8])', 'dx = float(d.qpos[0]) - walk_start_x if walk_start_x is not None else 0\nsuccess = dx > 0.3 and d.qpos[2] > 0.2 and distance < 0.04 and bool(last[7]) and bool(last[8])\nprint(f"base dx={dx:.4f}m, base height={d.qpos[2]:.4f}m")')
replace('known-pose setup; scripted approach, no visual perception.', 'known-pose setup; scripted approach and open-loop gait, no visual perception.')
Path("carry_test.py").write_text(s)
print("Created carry_test.py")
