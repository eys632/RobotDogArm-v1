from pathlib import Path
path = Path("grasp_test.py")
s = path.read_text()
old = 'ET.SubElement(world, "geom", name="test_support", type="box", pos="0 0 0.1", size="0.03 0.014 0.005", rgba="0.4 0.4 0.4 1")'
new = 'body = ET.SubElement(world, "body", name="support_body", mocap="true", pos="0 0 0.1")\nET.SubElement(body, "geom", name="test_support", type="box", size="0.03 0.014 0.005", rgba="0.4 0.4 0.4 1")'
assert s.count(old) == 1
s = s.replace(old, new)
assert s.count('support = m.geom("test_support").id') == 1
s = s.replace('support = m.geom("test_support").id', 'support = m.body("support_body").mocapid[0]')
assert s.count('m.geom_pos[support] = p') == 1
s = s.replace('m.geom_pos[support] = p', 'd.mocap_pos[support] = p')
path.write_text(s)
print("Replaced world geom with mocap support")
