import sys
"""Minimal headless FlyGym turning smoke test, adapted from the 2.1.1 tutorial."""
import numpy as np
from flygym import Simulation
from flygym.anatomy import BodySegment, ContactBodiesPreset
from flygym.compose import FlatGroundWorld
from flygym_demo.complex_terrain import HybridTurningController, HybridControllerObservation, LocomotionAction, PreprogrammedSteps, apply_locomotion_action, make_locomotion_fly
from flygym.utils.math import Rotation3D

fly = make_locomotion_fly(name="turning_demo", add_adhesion=True, colorize=True)
world = FlatGroundWorld()
world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]), bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY, add_ground_contact_sensors=False)
sim = Simulation(world)
steps = PreprogrammedSteps()
dof_order = fly.get_actuated_jointdofs_order("position")
controller = HybridTurningController(timestep=sim.timestep, preprogrammed_steps=steps, output_dof_order=dof_order)
sim.reset()
controller.reset(seed=0)
initial_action = LocomotionAction(joint_angles=steps.default_pose_by_dof_order(dof_order), adhesion_onoff=np.ones(6, dtype=bool))
apply_locomotion_action(sim, fly.name, initial_action)
sim.warmup()
thorax_idx = fly.get_bodysegs_order().index(BodySegment("c_thorax"))
start_pos = sim.get_body_positions(fly.name)[thorax_idx].copy()

start_rot = sim.get_body_rotations(fly.name)[thorax_idx].copy()
for step_idx in range(int(1 / sim.timestep)):
    t = step_idx * sim.timestep
    signal = np.array([float(sys.argv[1]), float(sys.argv[2])])
    obs = HybridControllerObservation.from_sim(sim, fly.name)
    action = controller.step(signal, obs)
    apply_locomotion_action(sim, fly.name, action)
    sim.step_with_profile()
print("Completed 1 second of simulated turning")
end_pos = sim.get_body_positions(fly.name)[thorax_idx].copy()
assert np.isfinite(end_pos).all(), "Non-finite position"
print("Thorax displacement (mm):", np.round(end_pos - start_pos, 3))



yaw = lambda q: np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
r = sim.get_body_rotations(fly.name)[thorax_idx]
d = yaw(r)-yaw(start_rot)
print('yaw delta (rad):', np.arctan2(np.sin(d), np.cos(d)))

