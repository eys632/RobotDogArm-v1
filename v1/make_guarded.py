from pathlib import Path
s = Path("perturb_place.py").read_text()
def replace_once(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
replace_once("placed = False\n", "placed = False\nchecked_grasp = False\nmissing_steps = 0\nabort_reason = None\n")
guard = """
        # Simulation-only fail-fast checks. No hardware interface.
        pairs = {tuple(sorted((c.geom1, c.geom2))) for c in d.contact[:d.ncon]}
        bilateral = tuple(sorted((left, cube))) in pairs and tuple(sorted((right, cube))) in pairs
        err_now = float(np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site]))
        if placed and d.time >= 7.5 and not checked_grasp:
            checked_grasp = True
            if not bilateral or err_now > 0.05:
                abort_reason = "grasp not established before walking"
        if checked_grasp and abort_reason is None and 7.5 <= d.time < 19.5:
            missing_steps = 0 if bilateral else missing_steps + 1
            if err_now > 0.05 or missing_steps * m.opt.timestep > 0.2:
                abort_reason = "grasp lost"
            if d.qpos[2] < 0.2:
                abort_reason = "base too low"
        if 7.5 <= d.time < 13.5 and any(support_geom in pair and pair & robot_geoms for pair in map(set, pairs)):
            stats["support_hit"] = True
            abort_reason = "pickup support collision"
        if any(target_geom in pair and pair & robot_geoms for pair in map(set, pairs)):
            place_stats["robot_hit"] = True
            hit = next(pair for pair in map(set, pairs) if target_geom in pair and pair & robot_geoms)
            place_stats["hit_names"] = [(m.geom(i).name, int(i)) for i in hit]
            abort_reason = "target collision"
        if abort_reason:
            print("ABORT", round(d.time, 3), abort_reason, "center error", err_now, flush=True)
            break
"""
replace_once("        if {cube, target_geom} in contacts:\n", guard + "        if {cube, target_geom} in contacts:\n")
replace_once("sys.exit(0 if success and place_ok else 1)", "print('GUARD:', abort_reason or 'completed')\nsys.exit(0 if success and place_ok and abort_reason is None else 1)")
replace_once('"perturb_place.csv"', '"guarded_place.csv"')
Path("guarded_place.py").write_text(s)
