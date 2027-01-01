"""Offline tests for goal preservation, dimensional checks and bounded model decisions."""
import unittest
from unittest.mock import patch

import auto_intent as ai


def spans(*parts):
    return {"steps": [{"action": action, "text": phrase} for action, phrase in parts]}


def echo(action):
    def return_original(text, *args):
        return spans((action, text))
    return return_original


class TestPlanner(unittest.TestCase):
    def test_natural_language_goes_to_model(self):
        for text, action, amount, unit in (
            ("앞으로 1미터 전진해봐", "forward", 1000, "mm"),
            ("자유롭게 날아봐", "fly", 4, "s"),
            ("초파리야 자유 비행을 해보렴", "fly", 4, "s"),
            ("자유롭게 탐색해 봐", "explore", 4, "s"),
            ("30mm 앞으로 걸어가봐", "forward", 30, "mm"),
            ("90도 왼쪽으로 돌아봐", "left", 90, "deg"),
            ("앞으로 삼십센티 걸어", "forward", 300, "mm"),
            ("앞으로 한 미터 걸어봐", "forward", 1000, "mm"),
            ("앞으로 1,000mm 전진해줘", "forward", 1000, "mm"),
            ("반 바퀴 오른쪽으로 돌아봐", "right", 180, "deg"),
            ("좌회전 한 바퀴", "left", 360, "deg"),
            ("walk half a metre", "forward", 500, "mm"),
            ("걸어서 ０.０５ｍ 가줘", "forward", 50, "mm"),
            ("딱 반 초 멈춰봐", "stop", .5, "s"),
        ):
            with self.subTest(text=text), patch("auto_intent._generate", side_effect=echo(action)) as model:
                self.assertEqual(ai.plan(text),[dict(action=action,unit=unit,value=amount)])
                model.assert_called_once()

    def test_vertical_takeoff(self):
        for text, duration in (
            ("수직으로 날아올라봐", 4.), ("2초 수직으로 날아올라", 2.),
            ("초파리야, 제자리에서 상승해 봐", 4.), ("두 초간 수직 이륙해 줘", 2.),
            ("위로 날아봐", 4.), ("fly straight up", 4.), ("rise in place", 4.),
            ("take off vertically for 2 seconds", 2.), ("ascend in place for three seconds", 3.),
        ):
            with self.subTest(text=text), patch("auto_intent._generate", side_effect=echo("fly")) as model:
                self.assertEqual(ai.plan(text),[dict(action="fly",mode="vertical",unit="s",value=duration)])
                model.assert_called_once()

    def test_free_flight_has_no_mode(self):
        for text in ("자유롭게 날아봐", "주위를 자유롭게 날아다녀", "fly around freely"):
            with self.subTest(text=text), patch("auto_intent._generate", side_effect=echo("fly")):
                self.assertEqual(ai.plan(text),[dict(action="fly",unit="s",value=4.)])

    def test_vertical_mode_must_preserve_original_goal(self):
        for text in (
            "높이 5cm로 수직 이륙", "수직으로 1m 날아올라", "제자리에서 상승하지 마",
            "수직으로 상승하며 앞으로 이동해", "오른쪽으로 수직 이륙", "수직 하강",
            "수직으로 올라간 뒤 자유롭게 날아", "수직으로 천천히 날아올라",
            "ascend 5cm", "fly straight up and then forward", "ascend and turn left",
            "fly vertically for 0.5 seconds", "31초 수직 이륙",
        ):
            with self.subTest(text=text), patch("auto_intent._generate", side_effect=echo("fly")):
                with self.assertRaises(ValueError):
                    ai.plan(text)
        for output in (spans(("fly","날아봐")), spans(("fly","자유롭게 날아봐")),
                       spans(("forward","수직으로 날아봐"))):
            with self.assertRaises(ValueError):
                ai._parse("수직으로 날아봐",output)

    def test_mixed_units(self):
        p=spans(("forward","2cm 전진하고"),("right","오른쪽으로 90도 돌고"),("forward","앞으로 5mm"))
        seq=ai._parse("2cm 전진하고 오른쪽으로 90도 돌고 앞으로 5mm",p)
        self.assertEqual(seq,[dict(action="forward",unit="mm",value=20.),
                              dict(action="right",unit="deg",value=90.),
                              dict(action="forward",unit="mm",value=5.)])

    def test_vocative_omission_is_not_a_lost_action(self):
        self.assertEqual(ai._parse("초파리야, 자유롭게 날아봐",spans(("fly","자유롭게 날아봐"))),
                         [dict(action="fly",unit="s",value=4.)])
        with self.assertRaises(ValueError):
            ai._parse("먼저 걷고 자유롭게 날아봐",spans(("fly","자유롭게 날아봐")))

    @patch("auto_intent._generate")
    def test_final_states_do_not_wait_for_model(self, request):
        self.assertEqual(ai.review({},{"complete":True}),"stop")
        self.assertEqual(ai.review({},{"stable":False}),"stop")
        request.assert_not_called()

    def test_malformed_or_empty_response(self):
        for invalid in (None,{}, {"steps":[]}, {"steps":1},{"steps":[{}]},
                        {"steps":[{"action":[],"text":"go"}]},
                        {"steps":[{"action":"forward","text":"go","code":"x"}]},
                        {"steps":[{"action":"forward","text":"go"}],"run":"now"}):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                ai._parse("go",invalid)
        with self.assertRaises(ValueError):
            ai._unique([("goal",3),("goal",1)])

    def test_preserve_original(self):
        for text, output in (
            ("1m 전진",spans(("forward","전진"))),
            ("1m 전진",spans(("forward","1mm 전진"))),
            ("0.5초 전진",spans(("forward","05초 전진"))),
            ("오른쪽으로 60도",spans(("left","오른쪽으로 60도"))),
            ("오른쪽으로 돌아",spans(("right","오른쪽으로 돌아"),("stop","멈춰"))),
            ("날아라",spans(("forward","날아라"))),
            ("1초 전진하고 2초 멈춰",spans(("forward","2초 전진하고"),("stop","1초 멈춰"))),
            ("2m 전진 1m 전진",spans(("forward","2m 전진"),("forward","1m 전진"))),
            ("걸어가고 날아봐",spans(("forward","걸어가고"),("fly","날아봐"))),
        ):
            with self.subTest(text=text),self.assertRaises(ValueError):
                ai._parse(text,output)

    def test_boundaries(self):
        for action, text in (
            ("forward","3m 전진"), ("forward","go forward 5 feet"), ("forward","10도 전진"),
            ("forward","0미터 전진"),("left","-90도 좌회전"), ("right","우회전 1m"),
            ("fly","1미터 날아봐"), ("stop","31초 멈춤"), ("forward","5초에 1m 전진"),
            ("forward","장애물을 피해서 5mm 가"), ("forward","뒤로 10mm"),
            ("forward","앞으로 가지 마"),("explore","먹이를 찾아 돌아다녀"),
            ("forward","walk twenty metres"),("forward","오백미터 앞으로 가"),
        ):
            with self.subTest(text=text), patch("auto_intent._generate",side_effect=echo(action)):
                with self.assertRaises(ValueError):
                    ai.plan(text)
        with self.assertRaises(ValueError):
            ai.plan("go","other:cloud")

    def test_reviews_and_flight(self):
        with patch("auto_intent._generate",return_value={"decision":"correct"}):
            self.assertEqual(ai.review({"action":"forward"},{"cross_track_mm":2}),"correct")
        with patch("auto_intent._generate",return_value={"decision":"climb"}):
            self.assertEqual(ai.pilot({"action":"fly"},{}),"climb")
            with self.assertRaises(ValueError):
                ai.pilot({"action":"explore"},{})
            with self.assertRaises(ValueError):
                ai.review({"action":"forward"},{})
        with patch("auto_intent._generate",return_value={"decision":"continue","cmd":"x"}):
            with self.assertRaises(ValueError):
                ai.review({}, {})


if __name__=="__main__":
    unittest.main()
