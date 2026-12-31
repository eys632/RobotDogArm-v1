"""Minimal headless FlyGym turning smoke test, adapted from the 2.1.1 tutorial."""
import numpy as np
from flygym import Simulation
from flygym.anatomy import BodySegment, ContactBodiesPreset
from flygym.compose import FlatGroundWorld
from flygym_demo.complex_terrain import HybridTurningController, HybridControllerObservation, LocomotionAction, PreprogrammedSteps, apply_locomotion_action, make_locomotion_fly
from flygym.utils.math import Rotation3D

fly = make_locomotion_fly(name="turning_demo", add_adhesion=True, colorize=True)
body_cam = fly.add_tracking_camera(name="body_cam", pos_offset=(-0.5, -7.5, 0.0), rotation=Rotation3D("euler", (1.57, 0.0, 0.0)), fovy=35.0)
world = FlatGroundWorld()
world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]), bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY, add_ground_contact_sensors=False)
sim = Simulation(world)
renderer = sim.set_renderer([body_cam], camera_res=(240, 320), playback_speed=0.1, output_fps=25)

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

for step_idx in range(int(2 / sim.timestep)):
    t = step_idx * sim.timestep
    signal = np.array([1.2, 0.4]) if t < 1 else np.array([0.4, 1.2])
    obs = HybridControllerObservation.from_sim(sim, fly.name)
    action = controller.step(signal, obs)
    apply_locomotion_action(sim, fly.name, action)
    sim.step_with_profile()
    sim.render_as_needed_with_profile()

print("Completed 2 seconds of simulated turning")
end_pos = sim.get_body_positions(fly.name)[thorax_idx].copy()
assert np.isfinite(end_pos).all(), "Non-finite position"
print("Thorax displacement (mm):", np.round(end_pos - start_pos, 3))

from pathlib import Path
renderer.save_video(Path(__file__).with_name("turning_demo.mp4"))

