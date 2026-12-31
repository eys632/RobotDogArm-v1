from pathlib import Path
guard = """
        if d.time >= 19.5 and not release_checked:
            release_checked = True
            touching = any({cube, target_geom} == {c.geom1, c.geom2} for c in d.contact[:d.ncon])
            speed_now = float(np.linalg.norm(d.qvel[cube_vel:cube_vel+3]))
            xy_error = float(np.linalg.norm(d.qpos[cube_adr:cube_adr+2] - d.geom_xpos[target_geom][:2]))
            local = d.geom_xmat[target_geom].reshape(3, 3).T @ (d.qpos[cube_adr:cube_adr+3] - d.geom_xpos[target_geom])
            print("RELEASE", touching, speed_now, xy_error, local, m.geom_size[target_geom], flush=True)
            if not touching or speed_now > 0.1 or xy_error > 0.04 or np.any(np.abs(local[:2]) > m.geom_size[target_geom, :2] - 0.003):
                abort_reason = "release precondition failed"
                print("ABORT", round(d.time, 3), abort_reason, touching, speed_now, xy_error, flush=True)
                break
"""
for src, dst, oldcsv, newcsv in (
    ("guarded_place.py", "release_place.py", "guarded_place.csv", "release_place.csv"),
    ("ik_place.py", "ik_release.py", "ik_place.csv", "ik_release.csv"),
):
    s = Path(src).read_text()
    old = "abort_reason = None\n"
    assert s.count(old) == 1
    s = s.replace(old, old + "release_checked = False\n")
    old = "        close = 0.026 if 3.7 <= d.time < 19.5 else 0\n"
    assert s.count(old) == 1
    s = s.replace(old, guard + old)
    assert s.count(oldcsv) == 1
    Path(dst).write_text(s.replace(oldcsv, newcsv))
