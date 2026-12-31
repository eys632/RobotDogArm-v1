from pathlib import Path
p = Path("prompt_demo.py")
s = p.read_text()
changes = [
    ("import subprocess\n", "import subprocess\nimport os\n"),
    ('"place_test.py"', '"guarded_place.py"'),
    ("        return subprocess.run(cmd, cwd=ROOT, check=False).returncode", '        env = os.environ.copy()\n        env.pop("PICK_OFFSET", None)\n        return subprocess.run(cmd, cwd=ROOT, check=False, env=env).returncode'),
]
for old, new in changes:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
p.write_text(s)
