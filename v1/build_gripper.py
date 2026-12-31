"""Add a two-finger contact gripper and a test cube to the generated Go2 arm."""
from pathlib import Path
import xml.etree.ElementTree as ET
folder = Path(__file__).resolve().parent / "model" / "unitree_go2"
tree = ET.parse(folder / "go2_arm.xml")
root = tree.getroot()
fore = root.find(".//body[@name='arm_fore']")
assert fore is not None
fore.remove(fore.find("geom[@name='tool_geom']"))
fore.remove(fore.find("site[@name='arm_tip']"))
gripper = ET.fromstring("""<body name="gripper" pos="0.2 0 0">
<geom name="palm" type="box" size="0.012 0.05 0.025" mass="0.10" rgba="0.2 0.2 0.25 1"/>
<site name="grasp_center" pos="0.055 0 0" size="0.006" rgba="1 0 0 1"/>
<body name="finger_left" pos="0 0.045 0">
<joint name="finger_left_joint" type="slide" axis="0 -1 0" range="0 0.03" damping="1"/>
<geom name="left_pad" type="box" pos="0.055 0 0" size="0.04 0.008 0.025" mass="0.04" friction="2 0.05 0.01" rgba="1 0.6 0.1 1"/>
</body>
<body name="finger_right" pos="0 -0.045 0">
<joint name="finger_right_joint" type="slide" axis="0 1 0" range="0 0.03" damping="1"/>
<geom name="right_pad" type="box" pos="0.055 0 0" size="0.04 0.008 0.025" mass="0.04" friction="2 0.05 0.01" rgba="1 0.6 0.1 1"/>
</body>
</body>""")
fore.append(gripper)
act = root.find("actuator")
act.extend(list(ET.fromstring("""<actuator>
<position name="finger_left_motor" joint="finger_left_joint" kp="150" kv="3" ctrlrange="0 0.03" forcerange="-8 8"/>
<position name="finger_right_motor" joint="finger_right_joint" kp="150" kv="3" ctrlrange="0 0.03" forcerange="-8 8"/>
</actuator>""")))
world = root.find("worldbody")
world.append(ET.fromstring("""<body name="test_cube" pos="1 0 0.04"><freejoint name="cube_free"/>
<geom name="cube_geom" type="box" size="0.02 0.02 0.02" mass="0.05" friction="2 0.05 0.01" rgba="0.1 0.8 0.3 1"/>
</body>"""))
key = root.find("./keyframe/key")
key.set("qpos", key.get("qpos") + " 0 0 1 0 0.04 1 0 0 0")
key.set("ctrl", key.get("ctrl") + " 0 0")
tree.write(folder / "go2_gripper.xml", encoding="unicode")
scene = ET.parse(folder / "arm_scene.xml")
scene.find("include").set("file", "go2_gripper.xml")
scene.write(folder / "gripper_scene.xml", encoding="unicode")
print("Wrote go2_gripper.xml and gripper_scene.xml")
