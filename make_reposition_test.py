from pathlib import Path
s = Path("place_high_hold.py").read_text()
marker = "place_path = None\ntrack_bad = 0\n"
assert s.count(marker) == 1 and s.count("21.5") == 4
s = s.replace(marker, marker + "reposition_path = None\nreposition_clearance = None\ntrack_bad_pos = 0\nfrozen = None\n", 1)
assert s.count('"place": 23.0') == 1
s = s.replace('"place": 23.0', '"place": 28.0').replace("21.5", "27.0")
a = s.index("            if d.time >= 21.0:\n")
b = s.index("        track_err = arm_target - d.qpos[arm_q]\n", a)
block = '''            if d.time >= 21.0:
                if reposition_path is None:
                    from place_path_offset import probe as probe_offset
                    reposition_path, reposition_clearance = probe_offset(m, d, arm_q, cube_adr, cube, target_geom, robot_geoms, site, (-0.002, -0.002))
                    if reposition_path is None:
                        abort_reason = "reposition preflight failed"
                        break
                    print("REPOSITION PLAN", reposition_clearance, flush=True)
                    frozen = d.qpos[arm_q].copy()
                    integral[:] = 0
                if d.time >= 26.0:
                    goal = d.geom_xpos[target_geom] + np.array([-0.002, -0.002, 0.0255 + reposition_clearance])
                    joint_error = float(np.max(np.abs(reposition_path[1] - d.qpos[arm_q])))
                    cube_error = float(np.linalg.norm(d.qpos[cube_adr:cube_adr+3] - goal))
                    speed = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))
                    print("REPOSITION RESULT", joint_error, cube_error, speed, d.qpos[cube_adr:cube_adr+3], flush=True)
                    abort_reason = "reposition diagnostic stop"
                    break
                u2 = np.clip((d.time - 21.0) / 3.0, 0, 1)
                arm_target = (1-u2) * reposition_path[0] + u2 * reposition_path[1]
            else:
                u = np.clip((d.time - 15.0) / 4.0, 0, 1)
                arm_target = (1-u) * place_path[0] + u * place_path[1]
'''
s = s[:a] + block + s[b:]
marker = "        track_err = arm_target - d.qpos[arm_q]\n"
assert s.count(marker) == 1
guard = '''        if args.stage == "place" and reposition_path is not None:
            track_bad_pos = track_bad_pos + 1 if np.max(np.abs(track_err)) > 0.03 else 0
            if track_bad_pos * m.opt.timestep > 0.25:
                abort_reason = "reposition tracking error"
                print("ABORT", round(d.time, 3), abort_reason, track_err, flush=True)
                break
'''
s = s.replace(marker, marker + guard, 1)
s = s.replace("place_high_hold_{args.stage}.csv", "place_reposition_test_{args.stage}.csv")
marker = "        d.ctrl[17] = np.clip(arm_target[3], m.actuator_ctrlrange[17, 0], m.actuator_ctrlrange[17, 1])\n"
assert s.count(marker) == 1
jam = s.replace(marker, marker + "        if reposition_path is not None:\n            d.ctrl[12:15] = frozen[:3]\n            d.ctrl[17] = frozen[3]\n", 1)
jam = jam.replace("place_reposition_test_{args.stage}.csv", "place_reposition_jam_{args.stage}.csv")
assert not Path("place_reposition_test.py").exists() and not Path("place_reposition_jam.py").exists()
Path("place_reposition_test.py").open("x").write(s)
Path("place_reposition_jam.py").open("x").write(jam)
