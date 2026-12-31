from pathlib import Path
p = Path("feedback_place.py").read_text()
old = '            else:\n                a = np.clip((d.time - 22.0) / 2.0, 0, 1)\n                arm_cmd = (1 - a) * ql + a * qh'
new = '            elif d.time < 24.0:\n                a = np.clip((d.time - 22.0) / 2.0, 0, 1)\n                arm_cmd = (1 - a) * ql + a * qh\n            else:\n                a = np.clip((d.time - 24.0) / 3.0, 0, 1)\n                arm_cmd = (1 - a) * qh + a * np.array([0.8, -0.7, 0.7, 0.0])'
assert p.count(old) == 1
p = p.replace(old, new).replace("d.time < 26.0", "d.time < 30.0").replace("feedback_place.csv", "feedback_retreat.csv")
Path("feedback_retreat.py").write_text(p)
