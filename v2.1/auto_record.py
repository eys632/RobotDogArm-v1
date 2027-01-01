"""Per-run telemetry writer for autonomous FlyGym sessions."""
import csv
import json
import math
import tempfile
import zipfile
from pathlib import Path
from contextlib import ExitStack

import numpy as np

from auto_control import DT, VERTICAL_DRIFT_MM
from neuro_brain import DT_MS, BINS_MS, TICKS_PER_BIN
from neuro_sources import FILES


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def archive(path, data):
    """Store arrays without a second full copy of the voltage recording in RAM."""
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
        for name,array in data.items():
            with out.open(name+".npy","w",force_zip64=True) as dst:
                np.lib.format.write_array(dst,np.asarray(array),allow_pickle=False)


class Recording:
    def __init__(self,folder,body,circuit,prompt,model,seed,goals,viewer,render,estimate):
        self.folder=Path(folder)
        self.body=body
        self.circuit=circuit
        self.flight=circuit.flight
        self.start=body.pose()
        self.ground=float(body.ground_z) if self.flight else 0.
        self.stack=ExitStack()
        self.viewer=viewer
        self.render=render
        self.stride=max(1,math.ceil(estimate/(DT*640)))
        self.frames=[]
        self.rows=[]
        self.arrays={}
        self.events=[[],[],[],[]]
        self.decisions=[]
        self.segments=[]
        g=circuit.graph
        self.meta=dict(prompt=prompt,model=model,seed=seed,mode="auto_flight" if self.flight else "auto_walk",
            goals=goals,decisions=self.decisions,segments=self.segments,
            initial=dict(zip(["x_mm","y_mm","z_mm","yaw_deg"],self.start)),
            ground_z_mm=self.ground,neuron_count=len(g.root_ids),edge_count=g.edges.nnz,
            step_ms=BINS_MS,tick_ms=DT_MS,physics_dt_s=float(body.sim.mj_model.opt.timestep),
            frame_indices=self.frames,feedback="body pose" if self.flight else "body pose + leg motion",
            readout={k:str(g.root_ids[i]) for k,i in zip(circuit.labels,g.readout)},
            input_groups={k:[str(i) for i in g.root_ids[grp]] for k,grp in zip(circuit.labels,g.groups)},
            ascending_ids=[] if self.flight else g.root_ids[g.feedback].astype(str).tolist(),
            dataset_sha256={k:v[1] for k,v in FILES.items()})

    def __enter__(self):
        import mujoco
        try:
            self.tmp=self.stack.enter_context(tempfile.TemporaryDirectory(dir=self.folder,prefix="voltage_"))
            self.vpath=Path(self.tmp)/"samples.bin"
            self.vfile=self.stack.enter_context(self.vpath.open("wb"))
            self.f=self.stack.enter_context((self.folder/"timeline.csv").open("x",newline="",encoding="utf8"))
            self.screen=self.renderer=None
            if self.viewer:
                import mujoco.viewer
                self.screen=self.stack.enter_context(mujoco.viewer.launch_passive(
                    self.body.sim.mj_model,self.body.sim.mj_data,show_left_ui=False,show_right_ui=False))
            if self.render:
                self.renderer=self.stack.enter_context(mujoco.Renderer(self.body.sim.mj_model,height=300,width=480))
                (self.folder/"frames").mkdir()
                self.camera=mujoco.MjvCamera()
            self.draw(self.start,True)
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self,*exc):
        self.stack.close()

    def draw(self,pose,snapshot=False):
        if self.screen is not None:
            if not self.screen.is_running():
                return
            self._aim(self.screen.cam,pose)
            self.screen.sync()
        if self.renderer is not None and snapshot:
            from PIL import Image
            self._aim(self.camera,pose)
            self.renderer.update_scene(self.body.sim.mj_data,camera=self.camera)
            n=len(self.rows)
            Image.fromarray(self.renderer.render()).save(self.folder/"frames"/f"{n:04d}.jpg",quality=85)
            self.frames.append(n)

    def _aim(self,camera,pose):
        camera.lookat[:]=pose[:3]
        camera.distance=7.6 if self.flight else 6.2
        camera.azimuth=112
        camera.elevation=-29 if self.flight else -42

    def cancelled(self):
        return (self.folder/"cancel.flag").exists() or (
            self.screen is not None and not self.screen.is_running())

    def add(self,step,target,pattern,signal,hz,spike_ticks,spike_ids,inputs,sample,previous,delta_yaw):
        n=len(self.rows)+1
        p=target.pose
        row=dict(t_s=n*BINS_MS/1000,step=step,action=target.action,pattern=pattern,
            x_mm=p[0],y_mm=p[1],z_mm=p[2],yaw_deg=p[3],altitude_mm=p[2]-self.ground,
            speed_mm_s=float(np.linalg.norm(p[:2]-previous[:2]))/DT,turn_deg_s=delta_yaw/DT,
            left_hz=hz[2],right_hz=hz[3],walk_l_hz=hz[0],walk_r_hz=hz[1],
            spikes=len(spike_ids),active=len(np.unique(spike_ids)),drive_l=signal[-2],drive_r=signal[-1],
            along_mm=target.along,cross_track_mm=target.cross,delta_yaw_deg=target.rot,
            remaining=target.remaining,goal_unit=target.kind)
        if self.flight:
            row.update(lift=signal[0],wing_hz=float(sample["wing_hz"]),
                       ground_contacts=int(sample["ground_contacts"]),
                       sweep_l_rad_s=float(sample["wing_sweep_rms_rad_s"][0]),
                       sweep_r_rad_s=float(sample["wing_sweep_rms_rad_s"][1]),
                       wing_l_rad=sample["wing_rad"][0,0],wing_r_rad=sample["wing_rad"][1,0])
        if n==1:
            self.writer=csv.DictWriter(self.f,fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        if n%40==0:
            self.f.flush()
        self.rows.append(row)
        self.vfile.write((self.circuit.brain.v-52.).astype(np.float32).tobytes())
        for k,v in sample.items():
            self.arrays.setdefault(k,[]).append(v)
        for a,vec in zip(self.events,(spike_ticks,spike_ids,*inputs)):
            a.append(vec)
        self.draw(p,n%self.stride==0)
        return row

    def decision(self,step,kind,choice,state):
        self.decisions.append(dict(t_s=len(self.rows)*DT,step=step,kind=kind,decision=choice,state=state))
        write_json(self.folder/"decisions.json",self.decisions)

    def segment(self,step,target):
        seconds=target.elapsed
        if seconds==0:
            return
        p=target.pose
        self.segments.append(dict(step=step,action=target.action,seconds=seconds,goal=target.goal,
            success=target.success,result=target.message,dx_mm=p[0]-target.start[0],dy_mm=p[1]-target.start[1],
            dyaw_deg=target.rot,path_mm=target.path,along_mm=target.along,cross_track_mm=target.cross,
            final_z_mm=p[2],peak_height_mm=target.max_height-self.ground,max_cross_mm=target.max_cross))
        if self.flight:
            self.segments[-1]["airborne_s"]=target.airborne_s
        if target.vertical:
            self.segments[-1].update(max_drift_mm=target.max_drift,drift_limit_mm=VERTICAL_DRIFT_MM)

    def finish(self,success,message):
        self.meta.update(success=success,result_text=message)
        if self.rows:
            if self.frames and self.frames[-1]!=len(self.rows):
                self.draw(self.body.pose(),True)
            g=self.circuit.graph
            self.f.close()
            self.vfile.close()
            inputs=g.groups+([] if self.flight else [g.feedback.ravel()])
            tick,cell,stim_t,stim_i=map(np.concatenate,self.events)
            self.meta.update(active_neurons=len(np.unique(cell)),spike_count=len(cell))
            arr=dict(root_ids=g.root_ids,cell_types=g.types,readout_indices=g.readout,
                     input_indices=np.concatenate(inputs),tick_ms=DT_MS,ticks_per_bin=TICKS_PER_BIN,
                     spike_ticks=tick,spike_indices=cell,stimulus_ticks=stim_t,stimulus_indices=stim_i)
            with self.vpath.open("rb") as file:
                import mmap
                with mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as buf:
                    volts=np.ndarray((len(self.rows),len(g.root_ids)),dtype=np.float32,buffer=buf)
                    assert volts.nbytes==len(buf)
                    archive(self.folder/"neural.npz",dict(**arr,voltage_mv=volts))
                    del volts
            archive(self.folder/"body.npz",self.arrays)
        write_json(self.folder/"run.json",self.meta)
