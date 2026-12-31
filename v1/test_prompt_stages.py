import os, sys, unittest
from unittest.mock import patch
import prompt_stages as p
class PlanTests(unittest.TestCase):
    def test_allowed(self):
        for steps, stage in p.PLANS.items():
            self.assertEqual(p.validate({"steps": list(steps)}), stage)
        self.assertIsNone(p.validate({"steps": []}))
    def test_rejects_malformed(self):
        bad = [None, {}, {"steps": "pick"}, {"steps": ["carry"]}, {"steps": ["pick", "place"]}, {"steps": [1]}, {"steps": ["pick"], "extra": 1}]
        for plan in bad:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                p.validate(plan)
    def test_fixture_preview_does_not_execute(self):
        with patch.object(sys, "argv", ["prog", "--fixture", "초록 큐브를 집어 들어줘"]), patch("prompt_stages.subprocess.run") as run:
            self.assertEqual(p.main(), 0)
            run.assert_not_called()
    def test_dispatch_is_bounded(self):
        with patch.object(sys, "argv", ["prog", "--fixture", "--run", "초록 큐브를 집어 고정 경로로 이동하고 들고 멈춰줘"]), patch.dict(os.environ, {"PICK_OFFSET": "0.03,0,0"}), patch("prompt_stages.subprocess.run") as run:
            run.return_value.returncode = 0
            self.assertEqual(p.main(), 0)
            args, kw = run.call_args
            self.assertEqual(args[0][-3:], ["--stage", "carry", "--gui"])
            self.assertNotIn("PICK_OFFSET", kw["env"])
            self.assertEqual(kw["env"]["LIBGL_ALWAYS_SOFTWARE"], "1")
if __name__ == "__main__":
    unittest.main()
