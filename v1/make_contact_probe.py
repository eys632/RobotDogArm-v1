from pathlib import Path
from textwrap import indent
src = Path("place_hold_mid_guard.py").read_text()
assert src.count('held_path = None\n') == 1
src = src.replace('held_path = None\n', 'held_path = None\nnear_reported = False\n', 1)
assert src.count('"place": 37.0') == 1
src = src.replace('"place": 37.0', '"place": 45.0', 1)
src = src.replace('36.0', '50.0')
a = src.index('                if d.time >= 35.0:\n')
marker = '                if d.time >= 33.0:\n'
b = src.index(marker, a)
new = indent('''if d.time >= 44.0:
    abort_reason = "contact diagnostic timeout"
    print("TIMEOUT", round(d.time, 3), flush=True)
    break
if d.time >= 37.0:
    u5 = np.clip((d.time - 37.0) / 6.0, 0, 1)
    arm_target = (1-u5) * held_path[2] + u5 * held_path[3]
elif d.time >= 35.0:
    arm_target = held_path[2]
elif d.time >= 33.0:
''', ' '*16)
src = src[:a] + new + src[b+len(marker):]
a = src.index('            if gap <= 0.003:\n')
marker = '        if args.stage == "place" and d.time >= 29.0:\n            mid_track_bad'
b = src.index(marker, a)
new = indent('''if gap <= 0.003:
    speed = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))
    inset = m.geom_size[target_geom, :2] - 0.003
    bad = d.time < 34.0 or speed > 0.004 or np.any(inset <= 0) or np.any(np.abs(center[:2]) > inset) or gap < -0.0002
    if bad:
        abort_reason = "near approach limit"
        print("ABORT", round(d.time, 3), abort_reason, gap, speed, center[:2], flush=True)
        break
    if not near_reported:
        print("NEAR ENTER", round(d.time, 3), gap, speed, center[:2], flush=True)
        near_reported = True
''', ' '*12)
src = src[:a] + new + src[b:]
old = '            abort_reason = "premature target-cube contact"\n'
assert src.count(old) == 1
report = '            print("CONTACT POST STEP", round(d.time, 3), float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3])), [(float(c.dist), c.pos.copy()) for c in d.contact[:d.ncon] if {c.geom1, c.geom2} == {cube, target_geom}], flush=True)\n'
src = src.replace(old, report + old, 1)
src = src.replace("place_hold_mid_guard_", "place_contact_probe_")
out = Path("place_contact_probe.py")
fault = Path("place_contact_speed_fault.py")
assert out.exists() and fault.exists()
assert src.count("speed > 0.004") == 1
out.write_text(src)
fault.write_text(src.replace("speed > 0.004", "speed > 0.0").replace("place_contact_probe_", "place_contact_speed_fault_"))
