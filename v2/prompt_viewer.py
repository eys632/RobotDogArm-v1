"""Limited prompt-driven FlyGym demo; not a whole-brain simulation."""
import queue
import threading
import time
import tkinter as tk
import numpy as np
import mujoco
import mujoco.viewer
from flygym import Simulation
from flygym.anatomy import ContactBodiesPreset
from flygym.compose import FlatGroundWorld
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import HybridTurningController, HybridControllerObservation, LocomotionAction, PreprogrammedSteps, apply_locomotion_action, make_locomotion_fly
from prompt_action import classify

signals = {"forward": (1.0, 1.0), "left": (0.4, 1.2), "right": (1.2, 0.4)}
commands = queue.Queue()
events = queue.Queue()
abort = threading.Event()
shutdown = threading.Event()

from flygym.anatomy import BodySegment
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
with mujoco.viewer.launch_passive(sim.mj_model, sim.mj_data) as viewer:
    viewer.cam.lookat[:] = sim.get_body_positions(fly.name)[thorax_idx]
    viewer.cam.distance = 4
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -25
    viewer.sync()
    print("Enter a single supported command; quit exits. Each motion: 0.25 simulated seconds.")
    while viewer.is_running():
        prompt = input("Command> ").strip()
        if prompt.lower() in ("quit", "exit"): break
        try: action_name = classify(prompt)
        except Exception as exc:
            print("No motion; classifier error:", exc)
            continue
        print("Interpreted:", action_name)
        if action_name not in signals:
            print("No motion; paused or unsupported.")
            continue
        signal = np.array(signals[action_name])
        for i in range(int(0.25 / sim.timestep)):
            if not viewer.is_running(): break
            if i == 0: start_pos = sim.get_body_positions(fly.name)[thorax_idx].copy()
            obs = HybridControllerObservation.from_sim(sim, fly.name)
            action = controller.step(signal, obs)
            apply_locomotion_action(sim, fly.name, action)
            sim.step_with_profile()
            if i % 50 == 0:
                viewer.cam.lookat[:] = sim.get_body_positions(fly.name)[thorax_idx]
                viewer.sync()
        if viewer.is_running():
            viewer.sync()
            print("Thorax displacement (mm):", np.round(sim.get_body_positions(fly.name)[thorax_idx] - start_pos, 3))
