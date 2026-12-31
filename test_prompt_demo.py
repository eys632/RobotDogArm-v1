import unittest
import prompt_demo as p
class ValidationTests(unittest.TestCase):
    def test_allowed_and_unsupported(self):
        self.assertEqual(p.validate({"steps": ["pick", "carry", "place"]}), p.STEPS)
        self.assertEqual(p.validate({"steps": []}), [])
    def test_reject_other_shapes(self):
        for obj in (None, {}, {"steps": "pick"}, {"steps": ["pick"]}, {"steps": ["place", "carry", "pick"]}, {"steps": p.STEPS, "command": "echo hi"}):
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                p.validate(obj)
if __name__ == "__main__":
    unittest.main()
