"""Build a Go2-plus-arm MuJoCo model, leaving the source model untouched."""
from pathlib import Path
import xml.etree.ElementTree as ET
folder = Path(__file__).resolve().parent / "model" / "unitree_go2"
tree = ET.parse(folder / "go2.xml")
root = tree.getroot()
base = root.find("./worldbody/body[@name='base']")
assert base is not None
arm_xml = """
<body name="arm_yaw_link" pos="0 0 0.095">
<joint name="arm_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57" damping="0.5"/>
<geom type="cylinder" size="0.04 0.025" mass="0.15" rgba="0.15 0.45 0.8 1"/>
<body name="arm_upper" pos="0 0 0.03">
<joint name="arm_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.5"/>
<geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.25" rgba="0.2 0.5 0.9 1"/>
<body name="arm_fore" pos="0.2 0 0">
<joint name="arm_elbow" type="hinge" axis="0 1 0" range="-2 2" damping="0.5"/>
<geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.018" mass="0.18" rgba="0.4 0.7 1 1"/>
<geom name="tool_geom" type="sphere" pos="0.2 0 0" size="0.03" mass="0.08" rgba="1 0.6 0.1 1"/>
<site name="arm_tip" pos="0.2 0 0" size="0.008" rgba="1 0 0 1"/>
</body></body></body>
"""
base.append(ET.fromstring(arm_xml))
act = root.find("actuator")
assert act is not None
actuators = ET.fromstring("""
<actuator>
<position name="arm_yaw_motor" joint="arm_yaw" kp="18" kv="2" ctrlrange="-1.57 1.57" forcerange="-10 10"/>
<position name="arm_shoulder_motor" joint="arm_shoulder" kp="25" kv="2" ctrlrange="-1.5 1.5" forcerange="-12 12"/>
<position name="arm_elbow_motor" joint="arm_elbow" kp="18" kv="1.5" ctrlrange="-2 2" forcerange="-8 8"/>
</actuator>
""")
act.extend(list(actuators))
key = root.find("./keyframe/key")
assert key is not None
key.set("qpos", key.get("qpos") + " 0 -0.8 1.4")
key.set("ctrl", key.get("ctrl") + " 0 -0.8 1.4")
tree.write(folder / "go2_arm.xml", encoding="unicode")
scene = ET.parse(folder / "scene.xml")
scene.find("include").set("file", "go2_arm.xml")
scene.write(folder / "arm_scene.xml", encoding="unicode")
print("Wrote go2_arm.xml and arm_scene.xml")