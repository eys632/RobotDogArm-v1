from pathlib import Path
s = Path("carry_side_test.py").read_text()
old = '        stats["support_hit"] |= any(support_geom in pair and bool(pair & robot_geoms) for pair in contacts)'
new = '''        hits = [pair for pair in contacts if support_geom in pair and pair & robot_geoms]
        if hits and not stats["support_hit"]:
            print("First support collision at", round(d.time, 3), [(m.geom(i).name, int(i)) for i in hits[0]])
        stats["support_hit"] |= bool(hits)'''
assert s.count(old) == 1
Path("carry_side_diag.py").write_text(s.replace(old, new))
