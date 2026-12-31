from pathlib import Path
src = Path("servo_pick.py").read_text()
old = 'abort_reason = "pickup support collision"'
assert src.count(old) == 1
new = 'hits_now = [pair for pair in pairs if support_geom in pair and set(pair) & robot_geoms]\n            print("SUPPORT HIT", d.time, [[m.geom(i).name for i in pair] for pair in hits_now], flush=True)\n            ' + old
src = src.replace(old, new)
assert src.count('f"servo_pick_{args.stage}.csv"') == 1
src = src.replace('f"servo_pick_{args.stage}.csv"', 'f"servo_diag_{args.stage}.csv"')
Path("servo_diag.py").write_text(src)

