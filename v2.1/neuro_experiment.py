"""Coupled simulation and lossless, time-aligned spiking records."""
import csv
import json
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from neuro_body import Body, yaw_change
from neuro_brain import Brain, BINS_MS, DT_MS, TICKS_PER_BIN, OUTPUTS, pulse_matrix

SECONDS = BINS_MS / 1000
# Group names refer to the DN that receives each assembly's strongest projections.
# No motor command, waveform or target velocity is passed to the physics layer.
PATTERNS = {
    "quiet": (), "walk": (0,1), "bias_A": (0,1,2), "bias_B": (0,1,3),
    "single_A": (0,2), "single_B": (1,3), "both": (0,1,2,3),
}
REFERENCE = {"forward":(1.,1.), "left":(.4,1.2), "right":(1.2,.4), "stop":(0.,0.)}


def decode(rates):
    """Engineering hypothesis. Readout Hz alone gate and steer the CPG."""
    walk = float(np.clip((rates[0] + rates[1])/80., 0, 1))
    # Saturate each side at one event per motor interval. Unequal bursts on
    # two already active sides otherwise produced a systematic right drift.
    asym = float(np.clip(rates[2]/40.,0,1) - np.clip(rates[3]/40.,0,1))
    return walk*np.array([1. - .6*max(asym,0) + .2*max(-asym,0),
                          1. - .6*max(-asym,0) + .2*max(asym,0)])


def coupled(graph, steps, *, seed, mode="brain", feedback=True, viewer=False,
            collect=True, live=False, frames=None, reference=None):
    """steps contains action, seconds and pattern. Mode 'observe' deliberately bypasses the decoder."""
    if mode not in ("brain","silenced","observe"):
        raise ValueError(mode)
    if reference is not None and mode != "observe":
        raise ValueError("Reference leg drive is only available in observation mode")
    reference = REFERENCE if reference is None else reference
    body = Body(seed)
    brain = Brain(graph, silence_readout=mode == "silenced")
    rng, sensors = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    pose = initial = body.pose()
    motion = np.zeros(6)
    last_angles = body.sample()["joints_rad"]
    bins, segments, sample = [], [], {}
    event_ticks, event_ids, stimulus_ticks, stimulus_ids = [], [], [], []
    membranes = []
    with ExitStack() as stack:
        screen = None
        if viewer:
            import mujoco.viewer
            screen = stack.enter_context(mujoco.viewer.launch_passive(
                body.sim.mj_model, body.sim.mj_data, show_left_ui=False, show_right_ui=False))
        if frames is not None:
            import mujoco
            from PIL import Image
            frames = Path(frames)
            frames.mkdir(exist_ok=False, parents=True)
            camera = mujoco.MjvCamera()
            camera.distance, camera.azimuth, camera.elevation = 5.9, 115, -40
            render = stack.enter_context(mujoco.Renderer(body.sim.mj_model, height=300, width=480))
            def snapshot():
                camera.lookat[:] = pose[:3]
                render.update_scene(body.sim.mj_data, camera=camera)
                Image.fromarray(render.render()).save(frames/f"{len(bins):04d}.jpg", quality=88)
            snapshot()
        if screen is not None:
            screen.cam.distance = 6
            screen.cam.azimuth, screen.cam.elevation = 135, -35
        for step_id, step in enumerate(steps, 1):
            action = step["action"]
            pattern = step["pattern"]
            selected = PATTERNS[pattern] if mode != "observe" else ()
            start = pose
            distance = dyaw = 0.
            for _ in range(round(step["seconds"]/SECONDS)):
                if screen is not None and not screen.is_running():
                    raise InterruptedError("Viewer closed, no partial run saved")
                pulses = pulse_matrix(graph.groups, selected, rng,
                                      graph.feedback if feedback else None, motion, sensors)
                if collect:
                    ts, cols = np.where(pulses >= 0)
                    stimulus_ticks.append((ts + 1 + brain.tick).astype(np.int32))
                    stimulus_ids.append(pulses[ts,cols])
                ticks, ids, hz = brain.advance(pulses)
                drive = decode(hz) if mode != "observe" else np.array(reference[action])
                # Co-simulation is staggered. One neural window informs one body window,
                # whose measured joint motion is the afferent input to the next block.
                prev, pose = pose, body.tick(drive, SECONDS)
                ds = float(np.linalg.norm(pose[:2] - prev[:2]))
                dr = float(yaw_change(pose[3], prev[3]))
                distance += ds
                dyaw += dr
                state = body.sample()
                angles = state["joints_rad"]
                # Proxy ascending signal, not a biological proprioception model.
                movement = np.abs(angles - last_angles).reshape(6,7).mean(axis=1)
                motion = np.clip((movement - .005)/.20, 0, 1)
                last_angles = angles
                if collect:
                    for k, v in state.items():
                        sample.setdefault(k, []).append(v)
                    event_ticks.append(ticks)
                    event_ids.append(ids)
                    membranes.append((brain.v-52.).astype(np.float32))
                row = dict(t_s=(len(bins)+1)*BINS_MS/1000, step=step_id, action=action,
                           pattern=pattern, x_mm=pose[0], y_mm=pose[1], z_mm=pose[2], yaw_deg=pose[3],
                           speed_mm_s=ds/SECONDS, turn_deg_s=dr/SECONDS,
                           left_hz=hz[2], right_hz=hz[3], walk_l_hz=hz[0], walk_r_hz=hz[1],
                           spikes=len(ids), active=len(np.unique(ids)), drive_l=drive[0], drive_r=drive[1])
                bins.append(row)
                if frames is not None:
                    snapshot()
                if live and len(bins) % 4 == 0:
                    print(f"{row['t_s']:.2f}s {action:7} | {len(ids):4} spikes | DNp09 {hz[:2]} DNa02 {hz[2:]} Hz | yaw {pose[3]:+.1f}°", flush=True)
                if screen is not None:
                    screen.cam.lookat[:] = pose[:3]
                    screen.sync()
            segments.append(dict(**step, dx_mm=pose[0]-start[0], dy_mm=pose[1]-start[1],
                                 dyaw_deg=dyaw, path_mm=distance, final_z_mm=pose[2]))
    arrays = {}
    if collect:
        inputs = graph.groups + ([graph.feedback.ravel()] if feedback else [])
        arrays = dict(root_ids=graph.root_ids, cell_types=graph.types,
                      readout_indices=graph.readout, input_indices=np.concatenate(inputs),
                      tick_ms=DT_MS, ticks_per_bin=TICKS_PER_BIN,
                      spike_ticks=np.concatenate(event_ticks), spike_indices=np.concatenate(event_ids),
                      stimulus_ticks=np.concatenate(stimulus_ticks), stimulus_indices=np.concatenate(stimulus_ids),
                      voltage_mv=np.stack(membranes))
    info = dict(neuron_count=len(graph.root_ids), edge_count=graph.edges.nnz,
                step_ms=BINS_MS, tick_ms=DT_MS, seed=seed, mode=mode, feedback=feedback,
                initial=dict(zip(["x_mm","y_mm","z_mm","yaw_deg"],initial)), segments=segments,
                readout={name:str(r) for name,r in OUTPUTS.items()},
                input_groups={name:[str(i) for i in graph.root_ids[group]]
                              for name,group in zip(OUTPUTS,graph.groups)},
                ascending_by_leg={leg:[str(i) for i in graph.root_ids[group]]
                                  for leg,group in zip(body.leg_names,graph.feedback)} if feedback else {},
                joints=body.joint_names, legs=body.leg_names, physics_dt_s=body.sim.timestep)
    return info, bins, arrays, sample


def save(folder, result, prompt, model, frames=None):
    from neuro_analysis import analyze
    from neuro_report import write_report
    info,bins,arrays,sample = result
    folder=Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    if frames is not None:
        import shutil
        shutil.copytree(frames, folder/"frames")
    info.update(prompt=prompt, model=model)
    info["active_neurons"] = len(np.unique(arrays["spike_indices"]))
    info["spike_count"] = len(arrays["spike_indices"])
    (folder / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
                                      encoding="utf-8")
    with (folder / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(bins[0]))
        writer.writeheader()
        writer.writerows(bins)
    np.savez_compressed(folder / "neural.npz", **arrays)
    np.savez_compressed(folder / "body.npz", **sample)
    analyze(folder)
    return write_report(folder)
