from pathlib import Path
src = Path("place_hold_low_probe.py").read_text()
tested = Path("place_mid_gap_guard.py").read_text()
anchor = '        track_err = arm_target - d.qpos[arm_q]\n'
marker = '        if args.stage == "place" and d.time >= 29.0:\n            mid_track_bad'
ga = tested.index(anchor) + len(anchor)
gb = tested.index(marker, ga)
guard = tested[ga:gb]
assert "plane clearance guard" in guard
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + guard, 1)
assert src.count("mid_path = None\n") == 1
src = src.replace("mid_path = None\n", "mid_path = None\nheld_path = None\n", 1)
a = src.index('            if d.time >= 32.0:\n')
b = src.index('            elif d.time >= 26.0:\n', a)
new = '''            if d.time >= 32.0 and held_path is None:
                print("HOLD REL END", rel_state(d, site, cube_adr), flush=True)
                from place_path_offset_low_debug import probe as held_probe
                held_path, held_clearance = held_probe(m, d, arm_q, cube_adr, cube, target_geom, robot_geoms, site, (-0.002, -0.002))
                print("HOLD REPLAN", held_path is not None, held_clearance, flush=True)
                if held_path is None:
                    abort_reason = "held replan failed"
                    break
            if d.time >= 35.0:
                print("HELD MID RESULT", float(np.max(np.abs(held_path[2] - d.qpos[arm_q]))), d.qpos[cube_adr:cube_adr+3], flush=True)
                abort_reason = "held mid diagnostic stop"
                break
            if d.time >= 33.0:
                u4 = np.clip((d.time - 33.0) / 2.0, 0, 1)
                arm_target = (1-u4) * held_path[1] + u4 * held_path[2]
            elif d.time >= 32.0:
                u4 = np.clip(d.time - 32.0, 0, 1)
                arm_target = (1-u4) * held_path[0] + u4 * held_path[1]
            elif d.time >= 29.0:
                arm_target = mid_path[1]
'''
assert src[a-4:a] == "    " and src[b-4:b] == "    "
a -= 4
b -= 4
new = "".join("    " + line for line in new.splitlines(keepends=True))
src = src[:a] + new + src[b:]
src = src.replace("place_hold_low_probe_", "place_hold_mid_guard_")
out = Path("place_hold_mid_guard.py")
assert out.exists()
out.write_text(src)
