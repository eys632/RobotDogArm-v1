from pathlib import Path
p = Path("release_place.py").read_text()
old = 'ap.add_argument("--gui", action="store_true")'
assert p.count(old) == 1
p = p.replace(old, old + '\nap.add_argument("--stage", choices=("pick", "carry", "place"), default="place")')
old = 'args = ap.parse_args()'
assert p.count(old) == 1
p = p.replace(old, old + '\nend_time = {"pick": 7.5, "carry": 15.5, "place": 23.0}[args.stage]')
assert p.count('d.time < 23.0') == 1
p = p.replace('d.time < 23.0', 'd.time < end_time')
old = 'out = root / "results" / "release_place.csv"'
assert p.count(old) == 1
p = p.replace(old, 'out = root / "results" / f"stage_{args.stage}.csv"')
old = 'sys.exit(0 if success and place_ok and abort_reason is None else 1)'
assert p.count(old) == 1
new = '''completed = d.time >= end_time - 0.01
holding = rise > 0.04 and distance < 0.05 and bool(last[7]) and bool(last[8]) and d.qpos[2] > 0.2
stage_ok = (args.stage == "pick" and holding) or (args.stage == "carry" and holding and success) or (args.stage == "place" and success and place_ok)
passed = completed and stage_ok and abort_reason is None
print("STAGE", args.stage, "completed", completed, "holding", holding, "PASS", passed, flush=True)
sys.exit(0 if completed and stage_ok and abort_reason is None else 1)'''
p = p.replace(old, new)
p = p.replace('print("PLACE",', 'if args.stage == "place": print("PLACE",')
p = p.replace('print("PLACEMENT TRACE",', 'if args.stage == "place": print("PLACEMENT TRACE",')
Path("stage_mission.py").write_text(p)
