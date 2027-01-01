"""Continuous FlyGym body shared by the neural and open-loop baselines."""
import math
import numpy as np

from flygym import Simulation
from flygym.anatomy import BodySegment, ContactBodiesPreset, LEGS
from flygym.compose import FlatGroundWorld
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridTurningController, HybridControllerObservation, LocomotionAction,
    PreprogrammedSteps, apply_locomotion_action, make_locomotion_fly,
)


class Body:
    def __init__(self, seed=0):
        fly = make_locomotion_fly(name="neurofly", add_adhesion=True, colorize=True)
        self.name = fly.name
        world = FlatGroundWorld()
        world.add_fly(fly, [0, 0, .8], Rotation3D("quat", [1, 0, 0, 0]),
                      bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
                      add_ground_contact_sensors=False)
        sim = self.sim = Simulation(world)
        steps = PreprogrammedSteps()
        order = fly.get_actuated_jointdofs_order("position")
        self.joint_names = [f"{d.child.name}.{d.axis.value}" for d in order]
        self.joints = [fly.get_jointdofs_order().index(d) for d in order]
        self.controller = HybridTurningController(
            timestep=sim.timestep, preprogrammed_steps=steps, output_dof_order=order)
        sim.reset()
        self.controller.reset(seed=seed)
        self.stand = LocomotionAction(
            joint_angles=steps.default_pose_by_dof_order(order),
            adhesion_onoff=np.ones(6, dtype=bool))
        apply_locomotion_action(sim, self.name, self.stand)
        sim.warmup()
        self.thorax = fly.get_bodysegs_order().index(BodySegment("c_thorax"))
        self.leg_names = list(LEGS)
        self.last = self.stand
        self.resting = True

    def pose(self):
        xyz = self.sim.get_body_positions(self.name)[self.thorax]
        w, x, y, z = self.sim.get_body_rotations(self.name)[self.thorax]
        yaw = math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
        if not np.isfinite([*xyz, yaw]).all():
            raise ArithmeticError("Nonfinite FlyGym state")
        return np.array([*xyz, yaw])

    def tick(self, drive, seconds):
        """Advance physical time even at rest. No prompt or action label reaches this method."""
        sim, ctrl = self.sim, self.controller
        n = round(seconds / sim.timestep)
        if not math.isclose(n*sim.timestep, seconds, abs_tol=1e-9):
            raise ValueError("Window must contain an integral number of physics steps")
        signal = np.asarray(drive, dtype=float)
        if signal.shape != (2,) or not np.isfinite(signal).all() or np.any((signal < 0) | (signal > 1.5)):
            raise ValueError("Invalid descending signal")
        rest = np.max(signal) < .05
        for _ in range(n):
            if rest:
                if not self.resting:
                    # Settle into a standing posture, instead of pausing the simulator clock.
                    ctrl.cpg_network.curr_magnitudes[:] = 0
                act = self.stand
            else:
                obs = HybridControllerObservation.from_sim(sim, self.name)
                act = ctrl.step(signal, obs)
            self.resting = rest
            self.last = act
            apply_locomotion_action(sim, self.name, act)
            sim.step_with_profile()
        return self.pose()

    def sample(self):
        obs = HybridControllerObservation.from_sim(self.sim, self.name)
        cpg = self.controller.cpg_network
        return {
            "joints_rad": self.sim.get_joint_angles(self.name)[self.joints].copy(),
            "phase_rad": cpg.curr_phases.copy(),
            "amplitude": cpg.curr_magnitudes.copy(),
            "foot_z_mm": obs.tarsus5_z.copy(),
            "adhesion": np.asarray(self.last.adhesion_onoff).copy(),
            "stumble_forces": obs.stumbling_contact_forces.copy(),
        }


def yaw_change(end, start):
    return (end - start + 180) % 360 - 180
