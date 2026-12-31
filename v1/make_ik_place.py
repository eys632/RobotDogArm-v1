from pathlib import Path
s = Path("guarded_place.py").read_text()
def replace_once(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
replace_once("import mujoco\n", "import mujoco\nfrom ik_solver import solve_xyz\n")
replace_once("placed = False\n", "placed = False\ntarget_q = np.array([0.8, 0.0, 0.0])\n")
old = "            d.qpos[cube_adr:cube_adr+3] = p\n"
new = """            target_q, ik_error = solve_xyz(m, probe, p)
            print("IK solution", target_q, "error", ik_error, flush=True)
            if target_q is None:
                raise SystemExit("IK target not solved; simulation stopped")
            d.qpos[cube_adr:cube_adr+3] = p
"""
replace_once(old, new)
old = "        d.ctrl[12:17] = [0.8, -angle, angle, close, close]\n"
new = """        if d.time < 16.5:
            approach = target_q + np.array([0.0, -0.14, 0.14])
            carry = np.array([0.8, -0.7, 0.7])
            arm_cmd = np.array([0.8, -0.4, 0.4]) * (1 - lower) + approach * lower * (1 - lift) + carry * lift
        else:
            arm_cmd = np.array([0.8, -angle, angle])
        d.ctrl[12:17] = [*arm_cmd, close, close]
"""
replace_once(old, new)
replace_once('"guarded_place.csv"', '"ik_place.csv"')
Path("ik_place.py").write_text(s)
