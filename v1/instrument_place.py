from pathlib import Path
p = Path("place_test.py")
s = p.read_text()
def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)
rep('support_geom = m.geom("test_support").id', 'support_geom = m.geom("test_support").id\ntarget_geom = m.geom("target_support").id\nplace_stats = dict(first_time=None, first_speed=None, pre_release=False, robot_hit=False, hit_names=None)')
rep('        contacts = [{c.geom1, c.geom2} for c in d.contact[:d.ncon]]', '        contacts = [{c.geom1, c.geom2} for c in d.contact[:d.ncon]]\n        if {cube, target_geom} in contacts:\n            if place_stats["first_time"] is None:\n                place_stats["first_time"] = float(d.time)\n                place_stats["first_speed"] = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))\n            if d.time < 19.5:\n                place_stats["pre_release"] = True\n        hits = [pair for pair in contacts if target_geom in pair and pair & robot_geoms]\n        if hits and not place_stats["robot_hit"]:\n            place_stats["robot_hit"] = True\n            place_stats["hit_names"] = [(m.geom(i).name, int(i)) for i in hits[0]]')
rep('PASS={success}', 'walk criterion={success}')
rep('place_ok = on_target and not finger_contact and speed < 0.03 and np.linalg.norm(pos[:2] - [1.165, 0.596]) < 0.04', 'place_ok = on_target and not finger_contact and speed < 0.03 and np.linalg.norm(pos[:2] - [1.165, 0.596]) < 0.04 and place_stats["pre_release"] and not place_stats["robot_hit"]')
s += '\nprint("PLACEMENT TRACE", place_stats)\n'
s += "\nimport sys\nsys.exit(0 if success and place_ok else 1)\n"
p.write_text(s)
