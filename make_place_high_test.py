from pathlib import Path
s = Path("place_path_probe.py").read_text()
marker = "approach_path = None\n"
assert s.count(marker) == 1
s = s.replace(marker, marker + "place_path = None\ntrack_bad = 0\n", 1)
a = s.index("        if d.time >= 15.0:\n")
b = s.index("        track_err = arm_target - d.qpos[arm_q]\n", a)
block = '''        arm_target = q_cmd + [0, -0.46 * lift, 0.46 * lift, 0]
        if args.stage == "place" and d.time >= 15.0:
            if place_path is None:
                from place_path_plan import probe
                place_path, clearance = probe(m, d, arm_q, cube_adr, cube, target_geom, robot_geoms, site)
                if place_path is None:
                    abort_reason = "place preflight failed"
                    break
                integral[:] = 0
                print("HIGH PLAN", clearance, flush=True)
            if d.time >= 19.0:
                goal = d.geom_xpos[target_geom] + np.array([0, 0, 0.0255 + clearance])
                joint_error = float(np.max(np.abs(place_path[1] - d.qpos[arm_q])))
                cube_error = float(np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - goal))
                print("HIGH RESULT", joint_error, cube_error, d.qpos[cube_adr:cube_adr+3], flush=True)
                abort_reason = "high diagnostic stop"
                break
            u = np.clip((d.time - 15.0) / 4.0, 0, 1)
            arm_target = (1 - u) * place_path[0] + u * place_path[1]
'''
s = s[:a] + block + s[b:]
marker = "        track_err = arm_target - d.qpos[arm_q]\n"
assert s.count(marker) == 1
guard = '''        if args.stage == "place" and place_path is not None and d.time >= 15.0:
            track_bad = track_bad + 1 if np.max(np.abs(track_err)) > 0.15 else 0
            if track_bad * m.opt.timestep > 0.25:
                abort_reason = "high tracking error"
                print("ABORT", round(d.time, 3), abort_reason, track_err, flush=True)
                break
'''
s = s.replace(marker, marker + guard, 1)
marker = '        if abort_reason:\n            print("ABORT", round(d.time, 3), abort_reason, "center error", err_now, flush=True)'
assert s.count(marker) == 1
guard = '''        if args.stage == "place" and d.time >= 15.0 and tuple(sorted((cube, target_geom))) in pairs:
            abort_reason = "premature target-cube contact"
'''
s = s.replace(marker, guard + marker, 1)
s = s.replace("place_path_probe_{args.stage}.csv", "place_high_test_{args.stage}.csv")
Path("place_high_test.py").open("x").write(s)
