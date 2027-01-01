"""Offline regression tests for pose feedback, landing and run integrity."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from auto_control import Circuit, Target, DT
from neuro_analysis import _classify
from run_auto import check_flight, main, maneuver


def target(action, unit, value, yaw=0.):
    return Target(dict(action=action, unit=unit, value=value), np.array([0.,0.,1.,yaw]))


class TestFeedback(unittest.TestCase):
    def test_distance_projected_on_original_heading(self):
        t = target("forward","mm",1000.,90.)
        t.observe(np.array([10.,400.,1.,90.]))
        self.assertEqual(t.pattern(),"bias_A")
        t.observe(np.array([0.,999.91,1.,90.]))
        self.assertGreater(t.path,1000.)
        self.assertAlmostEqual(t.along,999.91)
        t.check_walk()
        self.assertFalse(t.finished)
        for _ in range(6):
            self.assertEqual(t.pattern(),"quiet")
            t.observe(np.array([0.,999.92,1.,90.]))
            t.check_walk()
        self.assertTrue(t.success)

    def test_stopping_after_drift_is_failure(self):
        t = target("forward","mm",1000.)
        for _ in range(7):
            t.observe(np.array([1000.,2.,1.,0.]))
            t.check_walk()
        self.assertTrue(t.finished)
        self.assertFalse(t.success)

    def test_wrap_and_repeated_turns(self):
        for sign,action in ((-1,"right"),(1,"left")):
            t = target(action,"deg",720.,170.)
            for i in range(1,25):
                t.observe(np.array([0.,0.,1.,(170.+sign*30*i+180)%360-180]))
                t.check_walk()
            self.assertAlmostEqual(t.rot,sign*720)
            self.assertEqual(t.pattern(),"quiet")
            for _ in range(6):
                t.observe(t.pose)
                t.check_walk()
            self.assertTrue(t.success)

    def test_immobility_is_not_a_successful_turn_or_walk(self):
        for action,unit,value in (("forward","s",.5),("explore","s",1.),
                                 ("left","deg",1.),("right","s",.5)):
            t=target(action,unit,value)
            for _ in range(300):
                t.observe(t.pose)
                t.check_walk()
                if t.finished:
                    break
            self.assertTrue(t.finished)
            self.assertFalse(t.success)

    def test_wing_channels_and_decay(self):
        c=Circuit.__new__(Circuit)
        c.memory=np.zeros(4)
        np.testing.assert_array_equal(c.decode_wing(np.zeros(4)),0)
        out=c.decode_wing(np.array([40.,40.,40.,0.]))
        self.assertTrue(np.all(out>0))
        for _ in range(10):
            out=c.decode_wing(np.zeros(4))
        np.testing.assert_array_equal(out,0.)

    def test_touchdown_requires_ground_contact_and_stopped_wings(self):
        for contacts,hz,ok in ((1,0,True),(0,0,False),(1,217,False)):
            t=target("fly","s",1.)
            t.ticks=round(1.6/DT)
            t.max_height=6.
            t.airborne_ticks=round(1./DT)
            t.path=5.
            check_flight(t,SimpleNamespace(ground_z=1.),
                         {"ground_contacts":contacts,"wing_hz":hz})
            self.assertEqual(t.success,ok)
            self.assertEqual(t.finished,ok)

    def test_vertical_flight_never_selects_a_free_flight_turn(self):
        goal=dict(action="fly",mode="vertical",unit="s",value=2.)
        t=Target(goal,np.array([0.,0.,1.,0.]))
        t.ticks=40
        self.assertEqual(maneuver(t,"left_arc"),"hover")
        t.ticks=80
        self.assertEqual(maneuver(t,"left_arc"),"ground")

    def test_vertical_checks_maximum_horizontal_departure(self):
        for mode,offset,ok in (("vertical",.15,True),("vertical",.55,False),("free",.15,False)):
            goal=dict(action="fly",unit="s",value=1.)
            if mode=="vertical":
                goal["mode"]=mode
            t=Target(goal,np.array([0.,0.,1.,0.]))
            for j in range(64):
                high=j<40
                t.observe(np.array([offset*.8,offset*.6,7.,0.]) if high else t.start)
                check_flight(t,SimpleNamespace(ground_z=1.),
                             {"ground_contacts":int(not high),"wing_hz":217 if high else 0})
                if t.finished:
                    break
            self.assertTrue(t.finished)
            self.assertEqual(t.success,ok)
            self.assertAlmostEqual(t.max_drift,offset)

    def test_smoothing_does_not_bleed_across_steps(self):
        rng=np.random.default_rng(13)
        for dt in (.025,.1,.017):
            x=rng.normal(size=(110,2))*[2,115]
            slices=[slice(0,1),slice(1,4),slice(4,110)]
            means=np.empty_like(x)
            for s in slices:
                a=np.arange(len(x[s]))
                w=np.clip(.05/dt+.5-np.abs(a[:,None]-a[None,:]),0,1)
                means[s]=w@x[s]/w.sum(1,keepdims=True)
            v,r=means.T
            expected=np.select([r>=60,r<=-60,np.abs(v)<1],[1,2,3],default=0)
            np.testing.assert_array_equal(_classify(x,slices,dt),expected)

    def test_preview_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"out"
            argv=["run_auto.py","--out",str(folder),"--expect-plan",json.dumps([]),"fly"]
            with patch("sys.argv",argv), patch("run_auto.ensure_local_model"), \
                 patch("run_auto.plan",return_value=[{"action":"fly"}]), \
                 patch("run_auto.execute") as execute, self.assertRaisesRegex(ValueError,"계획"):
                main()
            execute.assert_not_called()
            self.assertFalse(folder.exists())


if __name__=="__main__":
    unittest.main()
