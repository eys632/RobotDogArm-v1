from pathlib import Path
import textwrap
src = Path("stage_mission.py").read_text()
begin = src.index("        if d.time >= 2.0 and not placed:")
end = src.index("        if d.time >= 7.5", begin)
block = src[begin:end]
body = textwrap.dedent(textwrap.dedent(block).split("\n", 1)[1])
body = body.replace("probe.qpos[:] = d.qpos", "probe.qpos[:] = calib.qpos")
src = src[:begin] + src[end:]
pre = 'calib = mujoco.MjData(m)\ncalib.qpos[:] = d.qpos\ncalib.qvel[:] = d.qvel\ncalib.ctrl[:] = d.ctrl\ncalib.mocap_pos[:] = d.mocap_pos\ncalib.mocap_quat[:] = d.mocap_quat\nmujoco.mj_forward(m, calib)\nwhile calib.time < 2.0:\n    torque = 80.0 * (STAND - calib.qpos[7:19]) - 2.0 * calib.qvel[6:18]\n    calib.ctrl[:12] = np.clip(torque, m.actuator_ctrlrange[:12, 0], m.actuator_ctrlrange[:12, 1])\n    calib.ctrl[12:17] = [0.8, -0.4, 0.4, 0, 0]\n    mujoco.mj_step(m, calib)\n'
i = src.index("view = mujoco.viewer.launch_passive")
src = src[:i] + pre + body + src[i:]
src = src.replace("placed = False", "placed = True", 1).replace("start_z = None", "start_z = p[2]", 1)
src = src.replace("stage_mission.csv", "stage_preplaced.csv")
Path("stage_preplaced.py").write_text(src)
