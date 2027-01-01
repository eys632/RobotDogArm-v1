"""Regression tests of a purely virtual, reduced-order flight plant."""
import unittest
import numpy as np
from auto_flight import FlightBody, DT, WING_HZ


class FlightPhysicsTests(unittest.TestCase):
    def test_hinge_torque_required_for_takeoff(self):
        f = FlightBody(seed=4)
        before = f.pose()
        f._motor_gain[:] = 0.
        after = f.tick((.75,.8,.1),.4)
        self.assertLess(np.linalg.norm(after[:3]-before[:3]),.02)
        self.assertLess(f.sample()["force"][2],.01)
        self.assertLess(f.sample()["wing_sweep_rms_rad_s"].max(),1.)
        self.assertGreater(f.sim.mj_data.ncon,0)

    def test_altitude_yaw_and_landing(self):
        f = FlightBody(seed=3)
        data = f.sim.mj_data
        start = data.time
        self.assertGreater(data.ncon,0)
        hold = f.tick((.7,0.,0.),.4)
        self.assertAlmostEqual(hold[2]-f.ground_z,7.,delta=.2)
        self.assertEqual(data.ncon,0)
        sample = f.sample()
        self.assertEqual(sample["wing_rad"].shape,(2,3))
        self.assertGreater(min(sample["wing_sweep_rms_rad_s"]),500.)
        self.assertEqual(sample["ground_contacts"],0)
        self.assertEqual(sample["joints_rad"].shape,(42,))
        self.assertGreater(min(sample["foot_z_mm"]),5.)
        self.assertAlmostEqual(float(sample["wing_hz"]),WING_HZ)
        self.assertAlmostEqual(sample["force"][2],f._mass*f._g,delta=.2)
        left = f.tick((.7,.6,.5),.5)
        self.assertGreater(left[0]-hold[0],7.)
        self.assertAlmostEqual(left[3]-hold[3],55.,delta=5.)
        right = f.tick((.4,.6,-.5),.5)
        self.assertAlmostEqual(right[2]-f.ground_z,4.,delta=.2)
        self.assertAlmostEqual(right[3]-left[3],-55.,delta=5.)
        down = f.tick((0.,0.,0.),.65)
        self.assertAlmostEqual(down[2],f.ground_z,delta=.12)
        self.assertGreater(data.ncon,0)
        self.assertGreater(f.sample()["ground_contacts"],0)
        self.assertLess(np.linalg.norm(f.sample()["velocity_mm_s"]),.1)
        self.assertAlmostEqual(data.time-start,2.05,places=8)
        self.assertFalse(data.warning.number.any())

    def test_wing_sweep(self):
        f = FlightBody(8)
        f.tick((.5,0.,0.),.35)
        sweep = []
        for _ in range(46):
            f.tick((.5,0.,0.),DT)
            sweep.append(f.sample()["wing_rad"][:,0])
        self.assertGreater(min(np.ptp(sweep,axis=0)),2.)
        self.assertLess(max(abs(np.sum(sweep,axis=1))),.05)

    def test_commands_and_continuity(self):
        f = FlightBody(1)
        for drive in ((1.,),(-1.,0.,0.),(0.,2.,0.),(0.,0.,2.),(0.,np.nan,0.)):
            with self.assertRaises(ValueError):
                f.tick(drive,.025)
        with self.assertRaises(ValueError):
            f.tick((0.,0.,0.),.00015)
        start = f.pose()
        for _ in range(10):
            f.tick((0.,0.,0.),.025)
        np.testing.assert_allclose(f.pose(),start,atol=.01)
        x = f.tick((.8,.75,0.),DT)
        self.assertLess(np.linalg.norm(x[:3]-start[:3]),.01)


if __name__=="__main__":
    unittest.main()
