"""임시 기록만 이용해 운동과 발화 분석의 정렬, 시간 정합, 정지 조건을 검증한다."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuro_analysis import analyze, R_KEYS


ID = 720575940612345679


class Associations(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def record(self, motion, cells, ticks, mode="brain"):
        (self.folder / "run.json").write_text(json.dumps({"step_ms": 25, "mode": mode}), encoding="utf-8")
        with (self.folder / "timeline.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("step", "speed_mm_s", "turn_deg_s", "action"))
            for sample in motion:
                w.writerow((*sample, "stop"))  # 의도와 실제 동작을 일부러 다르게 설정한다.
        np.savez(self.folder / "neural.npz", root_ids=np.arange(ID, ID + 4, dtype=np.int64),
                 cell_types=["A", "B", "C", "D"], ticks_per_bin=125,
                 spike_ticks=np.array(ticks, dtype=np.int32), spike_indices=np.array(cells, dtype=np.int32),
                 input_indices=np.array([0]), readout_indices=np.array([1]))
        return analyze(self.folder)

    def counts(self, motion, patterns, mode="brain"):
        """표본마다 원하는 수만큼 발화 이벤트를 만든다."""
        events = sorted((i*125+j+1, cell) for cell, counts in patterns.items()
                        for i, count in enumerate(counts) for j in range(count))
        ticks, cells = zip(*events)
        return self.record(motion, cells, ticks, mode=mode)

    def test_timing_states_and_ids(self):
        """틱 경계와 명령 구간, 긴 ID의 끝자리를 보존한다."""
        motion = [(1, 8, 0), (2, 3, 120), (3, 3, -120), (4, 0, 0)]
        out = self.record(motion, [2, 2, 2, 2, 1, 0], [1, 125, 126, 500, 251, 375])
        self.assertEqual(len(out), 3)
        rows = {r["role"]: r for r in out}
        self.assertEqual(rows["input"]["right_hz"], 40)
        self.assertEqual(rows["readout"]["right_hz"], 40)
        self.assertEqual(rows["other"]["spikes"], 4)
        self.assertEqual(rows["other"]["straight_hz"], 80)
        self.assertEqual(rows["other"]["stationary_hz"], 40)
        self.assertEqual(rows["other"]["left_hz"], 40)
        self.assertEqual(rows["other"]["right_hz"], 0)
        self.assertIsNone(rows["other"]["within_step_r_turn"])
        self.assertIsNone(rows["other"]["prev_turn_r"])
        self.assertIsNone(rows["other"]["prev_speed_r"])
        path = self.folder / "neuron_associations.csv"
        self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with path.open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual({r["root_id"] for r in csv.DictReader(f)}, {str(ID+i) for i in range(3)})

    def test_correlations_and_rank(self):
        """동일 시점의 상관계수와 순위, 입력·출력 뉴런의 제외를 검사한다."""
        motion = [(1, k, 0) for k in [1, 2, 3, 1, 2, 3]]
        ticks = [125*i+j+1 for i, (_, cnt, _) in enumerate(motion) for j in range(cnt)]
        out = self.record(motion, [2]*len(ticks) + [0, 1], ticks + [125, 130])
        top = out[0]
        self.assertEqual(top["role"], "other")
        self.assertAlmostEqual(top["r_speed"], 1)
        self.assertAlmostEqual(top["within_step_r_speed"], 1)
        self.assertIsNone(top["r_turn"])
        self.assertIsNone(top["left_hz"])
        summary = (self.folder / "analysis.md").read_text(encoding="utf-8")
        self.assertIn(str(ID+2), summary)
        self.assertNotIn(str(ID+1), summary)
        self.assertNotIn(str(ID), summary)

    def test_shared_step_changes(self):
        """명령 사이에서만 변화하는 발화는 명령 내 상관이 없다."""
        motion = [(1, 0, 0)]*5 + [(2, 2, 0)]*5
        out = self.record(motion, [3]*5, [125*i for i in range(6, 11)])
        self.assertAlmostEqual(out[0]["r_speed"], 1)
        self.assertIsNone(out[0]["within_step_r_speed"])

    def test_observation_timing_and_rank(self):
        """직전 운동과의 상관을 계산할 때 명령 경계를 넘지 않고 각 구간 평균을 제거한다."""
        speed = [1, 4, 2, 5, 3, 8, 4, 1, 3, 5, 2, 8]
        motion = [(i//6+1, v, 0) for i, v in enumerate(speed)]
        # 뉴런 3은 한 표본 늦게 발화하고 두 번째 명령에서 발화 기준선이 10만큼 오른다.
        patterns = {2: speed, 3: [8, 1, 4, 2, 5, 3, 1, 14, 11, 13, 15, 12]}
        obs = self.counts(motion, patterns, mode="observe")
        self.assertEqual(obs[0]["root_id"], str(ID+3))
        self.assertAlmostEqual(obs[0]["prev_speed_r"], 1)
        self.assertIsNone(obs[0]["prev_turn_r"])
        summary = (self.folder / "analysis.md").read_text(encoding="utf-8")
        self.assertIn("직전 선속도", summary)
        self.assertLess(summary.index(str(ID+3)), summary.index(str(ID+2)))
        now = self.counts(motion, patterns)
        self.assertEqual(now[0]["root_id"], str(ID+2))
        self.assertAlmostEqual(now[0]["r_speed"], 1)

    def test_last_turn(self):
        """회전 방향을 보존하며 변동이 미세한 선속도는 제외한다."""
        motion = [(1, 2+i*.001, 120 if i%2 else -90) for i in range(8)]
        row = self.counts(motion, {3: [3, 4, 2, 4, 2, 4, 2, 4]}, mode="observe")[0]
        self.assertAlmostEqual(row["prev_turn_r"], -1)
        self.assertAlmostEqual(row["r_turn"], np.corrcoef(
            [3, 4, 2, 4, 2, 4, 2, 4], [-90, 120]*4)[0, 1])
        for k in ("r_speed", "within_step_r_speed", "prev_speed_r"):
            self.assertIsNone(row[k])

    def test_quiet_and_almost_constant(self):
        """정지 또는 움직임 변동이 작은 기록에서는 잡음에 순위를 매기지 않는다."""
        for speed, turn, mode in [(.2, 15, "silenced"), (2.0, .08, "brain")]:
            motion = [(1, speed+i*(.1 if mode == "silenced" else .005), i%2*turn)
                      for i in range(7)]
            out = self.counts(motion, {2: [1, 2, 3, 4, 5, 6, 7]}, mode=mode)
            self.assertTrue(all(out[0][key] is None for key in R_KEYS))
            summary = (self.folder / "analysis.md").read_text(encoding="utf-8")
            self.assertNotIn(str(ID+2), summary)
            if mode == "silenced":
                self.assertIn("정지로 분류", summary)
                self.assertAlmostEqual(out[0]["stationary_hz"], 28/.175)

    def test_silent_and_invalid_tick(self):
        """발화가 없는 기록을 허용하고 범위를 벗어나는 틱은 거부한다."""
        self.assertEqual(self.record([(1, 0, 0)], [], []), [])
        self.assertIn("0.025초", (self.folder / "analysis.md").read_text(encoding="utf-8"))
        for t in (0, 126):
            with self.assertRaises(ValueError):
                self.record([(1, 0, 0)], [0], [t])


if __name__ == "__main__":
    unittest.main()
