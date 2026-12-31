from pathlib import Path
s = Path("place_smooth_hold.py").read_text()
marker = "            if gap <= 0.003:\n                speed = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))"
trace = 'print("NEARTRACE", round(d.time, 3), gap, speed, d.qvel[cube_vel:cube_vel+6].copy(), d.qacc[cube_vel:cube_vel+6].copy(), d.qfrc_constraint[cube_vel:cube_vel+6].copy(), [(m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name, float(c.dist)) for c in d.contact[:d.ncon] if cube in (c.geom1, c.geom2)], flush=True)'
assert s.count(marker) == 1
s = s.replace(marker, marker + "\n" + " " * 16 + trace, 1)
s = s.replace("place_smooth_hold", "place_near_trace")
out = Path("place_near_trace.py")
assert not out.exists()
out.write_text(s)
