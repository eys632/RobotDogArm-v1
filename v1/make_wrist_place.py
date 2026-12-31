"""Generate an isolated wrist experiment from the guarded IK simulation."""
from pathlib import Path
s = Path("ik_release.py").read_text()
def change(old, new, expected=1):
    global s
    assert s.count(old) == expected, (old, s.count(old))
    s = s.replace(old, new)
change("from ik_solver import solve_xyz", "from ik_wrist import solve")
change("solve_xyz(m, probe, p)", "solve(m, probe, p)")
change("gripper_scene.xml", "wrist_scene.xml")
change("grasp_test_scene.xml", "wrist_test_scene.xml", 2)
change('("arm_yaw", "arm_shoulder", "arm_elbow")', '("arm_yaw", "arm_shoulder", "arm_elbow", "arm_wrist")')
change("target_q = np.array([0.8, 0.0, 0.0])", "target_q = np.array([0.8, 0.0, 0.0, 0.0])")
change("np.array([0.0, -0.14, 0.14])", "np.array([0.0, -0.14, 0.14, 0.0])")
change("np.array([0.8, -0.7, 0.7])", "np.array([0.8, -0.7, 0.7, 0.0])")
change("np.array([0.8, -0.4, 0.4])", "np.array([0.8, -0.4, 0.4, 0.0])")
change("np.array([0.8, -angle, angle])", "np.array([0.8, -angle, angle, 0.0])")
change("d.ctrl[12:17] = [*arm_cmd, close, close]", "d.ctrl[12:17] = [*arm_cmd[:3], close, close]\n        d.ctrl[17] = arm_cmd[3]")
change("ik_release.csv", "wrist_place.csv")
Path("wrist_place.py").write_text(s)
