"""Go2 PD and trot baseline, adapted from ND1 Physical AI slides 26 and 30-31."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import time
import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model/unitree_go2/arm_scene.xml"
STAND = np.tile([0.0, 0.9, -1.8], 4)
PHASE = np.array([0.0, 0.5, 0.5, 0.0])
SIDE = np.array([1.0, -1.0, 1.0, -1.0])
FRONT = np.array([1.0, 1.0, -1.0, -1.0])
L = 0.213

def gait(t, vx=0.5, turn=0.0, T=0.5, lift=0.10, height=0.27):
    """Trot trajectory from Physical AI slides 30-31."""
    p = (t / T + PHASE) % 1
    down = p < 0.5
    s = np.where(down, 2 * p, 2 * p - 1)
    swing = np.where(down, 1 - 2 * s, 2 * s - 1) * T / 4
    x = (vx - turn * SIDE * 0.14) * swing - 0.02
    y = turn * FRONT * 0.19 * swing
    z = -height + np.where(down, 0, lift * np.sin(np.pi * s))
    d = np.clip(np.sqrt(x**2 + z**2), 0.05, 2 * L - 1e-4)
    knee = -2 * np.arccos(d / (2 * L))
    thigh = np.arctan2(-x, -z) - knee / 2
    hip = y / height
    return np.stack([hip, thigh, knee], 1).ravel()
import csv

def main():
    parser = argparse.ArgumentParser(description="Go2 stand and trot baseline")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--stand-only", action="store_true")
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument("--out", default="results/go2_log.csv")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        data.qpos[2] = 0.30
        data.qpos[7:19] = STAND
    mujoco.mj_forward(model, data)
    rows = []
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    view = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model, data)
    start = time.monotonic()
    with view as viewer:
        step = 0
        while data.time < args.duration and (viewer is None or viewer.is_running()):
            target = STAND if args.stand_only or data.time < 3.0 else gait(data.time - 3.0)
            torque = 80.0 * (target - data.qpos[7:19]) - 2.0 * data.qvel[6:18]
            data.ctrl[:12] = np.clip(torque, model.actuator_ctrlrange[:12, 0], model.actuator_ctrlrange[:12, 1])
            data.ctrl[12:] = [0.5 * np.sin(data.time), -0.8, 1.4]
            mujoco.mj_step(model, data)
            if step % 10 == 0:
                rows.append([data.time, *data.qpos[:7], *data.qvel[:6]])
                if viewer is not None:
                    viewer.sync()
            if viewer is not None:
                delay = start + data.time - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            step += 1
    with out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "x", "y", "z", "qw", "qx", "qy", "qz", "vx", "vy", "vz", "wx", "wy", "wz"])
        writer.writerows(rows)
    print(f"saved {len(rows)} samples to {out}")
    print(f"final t={data.time:.2f}, xyz={data.qpos[:3]}")

if __name__ == "__main__":
    main()
    