from pathlib import Path
p = Path("make_guarded.py")
s = p.read_text()
old = "if checked_grasp and 7.5 <= d.time < 19.5:"
assert s.count(old) == 1
s = s.replace(old, "if checked_grasp and abort_reason is None and 7.5 <= d.time < 19.5:")
old = '            abort_reason = "pickup support collision"'
assert s.count(old) == 1
s = s.replace(old, '            stats["support_hit"] = True\n' + old)
old = '            abort_reason = "target collision"'
assert s.count(old) == 1
s = s.replace(old, '            place_stats["robot_hit"] = True\n            hit = next(pair for pair in map(set, pairs) if target_geom in pair and pair & robot_geoms)\n            place_stats["hit_names"] = [(m.geom(i).name, int(i)) for i in hit]\n' + old)
p.write_text(s)
