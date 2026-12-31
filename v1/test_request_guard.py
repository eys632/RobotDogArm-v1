import unittest
import prompt_stages as p

class RequestGuardTests(unittest.TestCase):
    def test_supported(self):
        cases = {
            "초록 큐브를 집어 들고 멈춰줘": ("pick", ["pick"]),
            "초록 큐브를 집어 고정 경로로 이동하고 들고 멈춰줘": ("carry", ["pick", "carry"]),
            "초록 큐브를 집어 파란 받침대에 놓아줘": ("place", ["pick", "carry", "place"]),
        }
        for prompt, (stage, steps) in cases.items():
            with self.subTest(prompt=prompt):
                self.assertEqual(p.request_stage(prompt), stage)
                self.assertEqual(p.validate_for_request(prompt, {"steps": steps}), stage)

    def test_unsupported(self):
        cases = [
            "초록 큐브를 집어 옮겨줘",
            "초록 큐브를 집어 빨간 받침대에 놓아줘",
            "초록 큐브를 집어 파란 받침대에 놓되 장애물을 피해 가줘",
            "초록 큐브를 집어 파란 받침대에 놓지 마",
            "초록 큐브를 집어 왼쪽으로 이동해줘",
            "초록 큐브를 집어 파란 받침대에 놓아줘 그리고 돌아와",
            "빨간 큐브를 집어 파란 받침대에 놓아줘",
        ]
        for prompt in cases:
            with self.subTest(prompt=prompt):
                self.assertIsNone(p.request_stage(prompt))
                with self.assertRaises(ValueError):
                    p.validate_for_request(prompt, {"steps": ["pick", "carry", "place"]})

    def test_model_disagreement(self):
        prompt = "초록 큐브를 집어 들고 멈춰줘"
        with self.assertRaises(ValueError):
            p.validate_for_request(prompt, {"steps": ["pick", "carry", "place"]})
        self.assertIsNone(p.validate_for_request(prompt, {"steps": []}))

if __name__ == "__main__":
    unittest.main()

