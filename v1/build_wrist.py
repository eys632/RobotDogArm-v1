"""Experimental wrist pitch; separate model, no hardware control."""
from pathlib import Path
import xml.etree.ElementTree as ET
rootdir = Path(__file__).resolve().parent / "model" / "unitree_go2"
tree = ET.parse(rootdir / "go2_gripper.xml")
root = tree.getroot()
grip = root.find(".//body[@name='gripper']")
assert grip is not None
grip.insert(0, ET.fromstring('<joint name="arm_wrist" type="hinge" axis="0 1 0" range="-1.6 1.6" damping="1"/>'))
act = root.find("actuator")
act.append(ET.fromstring('<position name="wrist_motor" joint="arm_wrist" kp="60" kv="3" ctrlrange="-1.6 1.6" forcerange="-8 8"/>'))
key = root.find("./keyframe/key")
q = key.get("qpos").split()
u = key.get("ctrl").split()
assert len(q) == 31 and len(u) == 17
q.insert(len(q) - 9, "0")
u.append("0")
key.set("qpos", " ".join(q))
key.set("ctrl", " ".join(u))
tree.write(rootdir / "go2_wrist.xml", encoding="unicode")
scene = ET.parse(rootdir / "gripper_scene.xml")
inc = scene.getroot().find("include")
assert inc.get("file") == "go2_gripper.xml"
inc.set("file", "go2_wrist.xml")
scene.write(rootdir / "wrist_scene.xml", encoding="unicode")
print("Wrote experimental wrist model")
