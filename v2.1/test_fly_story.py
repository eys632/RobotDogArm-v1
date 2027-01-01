"""Check the recording-to-presentation conversion, independent of Ollama and MuJoCo."""
import base64
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fly_story import FIELDS, write_story


class StoryTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        self.ids=np.arange(720575940641305229,720575940641305235,dtype=np.int64)
        meta=dict(step_ms=25,initial=dict(x_mm=0,y_mm=0),prompt="</script> & 초파리",frame_indices=[0,2])
        (self.d/"run.json").write_text(json.dumps(meta),encoding="utf8")
        images=self.d/"frames"
        images.mkdir()
        for n in range(3):
            (images/f"{n:04d}.jpg").write_bytes(bytes([n]))
        np.savez(self.d/"neural.npz",root_ids=self.ids,cell_types=np.full(6,"type"),ticks_per_bin=125,
                 spike_ticks=[1,6,125,126],spike_indices=[5,5,0,2],stimulus_ticks=[125,126],
                 input_indices=[5],readout_indices=[0,1,2,3])
        self.timeline(40)
        mock=patch("fly_story.geometry",return_value=(np.zeros((6,2)),{}))
        mock.start()
        self.addCleanup(mock.stop)

    def timeline(self,rate):
        with (self.d/"timeline.csv").open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=[*FIELDS,"active","spikes","t_s","pattern"])
            w.writeheader()
            base=dict.fromkeys(FIELDS,0)
            w.writerow(dict(base,t_s=.025,active=2,spikes=3,pattern="both",walk_l_hz=rate,x_mm=1))
            w.writerow(dict(base,t_s=.050,active=1,spikes=1,pattern="bias_A",left_hz=40,x_mm=2))

    def test_synchronization_and_safe_text(self):
        html=write_story(self.d).read_text(encoding="utf8")
        encoded=html.split('id="data">')[1].split("</script>")[0]
        data=json.loads(encoded)
        run=data["runs"][0]
        self.assertEqual(run["prompt"],"</script> & 초파리")
        self.assertFalse("<" in encoded)
        self.assertEqual([p[0] for p in run["photos"]],[0,2])
        events=np.frombuffer(base64.b64decode(run["events"]),dtype="<u2")
        self.assertEqual([run["cells"][i][2] for i in events],[2,1,2])
        self.assertEqual(run["cells"][0][3],str(self.ids[0]))
        self.assertEqual([row[-4:] for row in run["samples"]],[[1,2,3,1.],[1,1,1,2.]])

    def test_inconsistent_output_fails(self):
        self.timeline(0)
        with self.assertRaisesRegex(ValueError,"inconsistent readout"):
            write_story(self.d)
        self.assertFalse((self.d/"story.html").exists())
