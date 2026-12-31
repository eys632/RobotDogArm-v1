from pathlib import Path
s = Path("wrist_path_probe.py").read_text()
line = '    best = {obs: (0.2, "", -1, 0.0) for obs in obstacles}'
assert s.count(line) == 1
s = s.replace(line, line + '\n    first = {}')
needle = '            for obs in obstacles:\n'
assert s.count(needle) == 1
extra = '''            for c in trial.contact[:trial.ncon]:
                for obs in obstacles:
                    if obs in (c.geom1, c.geom2):
                        other = c.geom2 if c.geom1 == obs else c.geom1
                        if other in robot_geoms and obs not in first:
                            first[obs] = (m.geom(other).name, segment, float(t), float(c.dist))
'''
s = s.replace(needle, extra + needle)
s = s.replace('"cube", best[obstacles[1]], flush=True)', '"cube", best[obstacles[1]], "contacts", first, flush=True)')
Path("wrist_contact_probe.py").write_text(s)
