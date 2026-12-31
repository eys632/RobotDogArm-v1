from pathlib import Path
s = Path("place_probe.py").read_text().split("\nprobe = mujoco.MjData(m)")[0]
def replace(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)
replace('scene.write(folder / "grasp_test_scene.xml", encoding="unicode")', 'ET.SubElement(world, "geom", name="target_support", type="box", size="0.03 0.014 0.005", pos="1.165 0.596 0.391", quat="0.833 0 0 0.553", rgba="0.2 0.4 0.8 1")\nscene.write(folder / "grasp_test_scene.xml", encoding="unicode")')
replace("d.time < 16.5", "d.time < 23.0")
replace("if d.time >= 7.5:", "if 7.5 < d.time < 13.5:")
replace("        close = 0.026 if d.time >= 3.7 else 0", "        if d.time >= 16.5:\n            angle = 0.7 - 0.56 * np.clip((d.time - 16.5) / 2, 0, 1) + 0.56 * np.clip((d.time - 21.0) / 1.5, 0, 1)\n        close = 0.026 if 3.7 <= d.time < 19.5 else 0")
replace("place_probe.csv", "place_test.csv")
s += '''\ntarget_geom = m.geom("target_support").id
pairs = [{c.geom1, c.geom2} for c in d.contact[:d.ncon]]
on_target = {cube, target_geom} in pairs
finger_contact = any({cube, finger} in pairs for finger in (left, right))
speed = np.linalg.norm(d.qvel[cube_vel:cube_vel+3])
pos = d.qpos[cube_adr:cube_adr+3].copy()
place_ok = on_target and not finger_contact and speed < 0.03 and np.linalg.norm(pos[:2] - [1.165, 0.596]) < 0.04
print("PLACE", "position", pos, "speed", speed, "on target", on_target, "finger contact", finger_contact, "PASS", place_ok)
'''
Path("place_test.py").write_text(s)
