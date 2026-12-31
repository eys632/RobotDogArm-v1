from pathlib import Path
s = Path("place_contact_probe.py").read_text()
changes = [
    ("if d.time >= 44.0:", "if d.time >= 43.0:"),
    ("if d.time >= 37.0:", "if d.time >= 43.0:"),
    ("elif d.time >= 35.0:", "elif d.time >= 41.0:"),
    ("u4 = np.clip((d.time - 33.0) / 2.0, 0, 1)", "u4 = np.clip((d.time - 33.0) / 8.0, 0, 1)\n                    u4 = u4 * u4 * (3 - 2 * u4)"),
]
for old, new in changes:
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)
s = s.replace("place_contact_probe", "place_smooth_hold")
out = Path("place_smooth_hold.py")
assert not out.exists()
out.write_text(s)
