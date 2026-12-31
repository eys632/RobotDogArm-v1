from pathlib import Path
path = Path("carry_test.py")
s = path.read_text()
def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
replace('right = m.geom("right_pad").id', 'right = m.geom("right_pad").id\nsupport_geom = m.geom("test_support").id\nrobot_root = m.body_rootid[m.body("base").id]\nrobot_geoms = set(np.flatnonzero(m.body_rootid[m.geom_bodyid] == robot_root))')
replace('walk_start_x = None', 'walk_start_x = None\nstats = dict(steps=0, both=0, max_error=0.0, min_height=float("inf"), support_hit=False)')
replace('rc = {right, cube} in contacts', 'rc = {right, cube} in contacts\n        if d.time >= 7.5:\n            stats["steps"] += 1\n            stats["both"] += int(lc and rc)\n            err = np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site])\n            stats["max_error"] = max(stats["max_error"], float(err))\n            stats["min_height"] = min(stats["min_height"], float(d.qpos[2]))\n            stats["support_hit"] |= any(support_geom in pair and bool(pair & robot_geoms) for pair in contacts)')
replace('int(lc), int(rc)])', 'int(lc), int(rc), *d.qpos[:3]])')
replace('"left_contact", "right_contact"]', '"left_contact", "right_contact", "base_x", "base_y", "base_z"]')
replace('success = dx > 0.3 and d.qpos[2] > 0.2 and distance < 0.04 and bool(last[7]) and bool(last[8])', 'fraction = stats["both"] / max(1, stats["steps"])\nsuccess = dx > 0.3 and stats["min_height"] > 0.2 and stats["max_error"] < 0.05 and fraction > 0.7 and not stats["support_hit"]\nprint(f"walk max error={stats[\'max_error\']:.4f}m, min base height={stats[\'min_height\']:.4f}m, bilateral fraction={fraction:.3f}, support collision={stats[\'support_hit\']}")')
replace('viewer.sync()', 'viewer.cam.lookat[:] = [d.qpos[0] + 0.2, d.qpos[1], 0.3]\n            viewer.sync()')
path.write_text(s)
print("Instrumented carry_test.py")
