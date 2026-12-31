from pathlib import Path
p = Path("wrist_place.py").read_text()
p = p.replace("release_checked = False\n", "release_checked = False\nplace_plan = None\n", 1)
needle = "    if d.time >= 19.5 and not release_checked:"
block = '''    if d.time >= 16.5 and place_plan is None:
        offset = d.qpos[cube_adr:cube_adr+3] - d.site_xpos[site]
        center = d.geom_xpos[target_geom].copy() + np.array([0.0, 0.0, 0.025])
        high = center + np.array([0.0, 0.0, 0.02]) - offset
        low = center - offset
        qh, eh = solve(m, d, high)
        ql, el = solve(m, d, low)
        print("PLACE IK", high, low, eh, el, flush=True)
        if qh is None or ql is None:
            abort_reason = "placement IK unreachable"
            print("ABORT", round(d.time, 3), abort_reason, flush=True)
            break
        names = ("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist")
        q0 = np.array([d.qpos[m.joint(n).qposadr[0]] for n in names])
        place_plan = (q0, qh, ql)
'''
import textwrap
needle = "    " + needle
block = textwrap.indent(block, "    ")
assert needle in p
p = p.replace(needle, block + needle, 1)
old = "    else:\n        arm_cmd = np.array([0.8, -angle, angle, 0.0])"
new = '''    else:
        q0, qh, ql = place_plan
        if d.time < 18.0:
            a = np.clip((d.time - 16.5) / 1.5, 0, 1)
            arm_cmd = (1 - a) * q0 + a * qh
        elif d.time < 20.5:
            a = np.clip((d.time - 18.0) / 2.5, 0, 1)
            arm_cmd = (1 - a) * qh + a * ql
        elif d.time < 22.0:
            arm_cmd = ql
        else:
            a = np.clip((d.time - 22.0) / 2.0, 0, 1)
            arm_cmd = (1 - a) * ql + a * qh'''
old = textwrap.indent(old, "    ")
new = textwrap.indent(new, "    ")
assert old in p
p = p.replace(old, new, 1).replace("19.5", "21.0")
p = p.replace("d.time < 23.0", "d.time < 26.0")
p = p.replace("wrist_place.csv", "feedback_place.csv")
Path("feedback_place.py").write_text(p)

