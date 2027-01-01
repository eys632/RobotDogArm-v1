"""Goal feedback, virtual spike encoding and motor decoding. No LLM code in the physics loop."""
import math
import numpy as np
import mujoco
from numba import njit
from neuro_brain import Brain, Graph, BINS_MS, DATA, OUTPUTS, select_inputs, pulse_matrix
from neuro_body import Body, HybridControllerObservation, apply_locomotion_action, yaw_change
from neuro_experiment import PATTERNS, decode

DT = BINS_MS / 1000
VERTICAL_DRIFT_MM = .5
WING_CHANNELS = ("DNg02_d_L", "DNg02_d_R", "DNg02_e_L", "DNg02_e_R")
WING_PATTERNS = {"ground": (), "hover":(0,1), "straight":(0,1,2,3), "glide":(2,3),
                 "left_arc":(0,1,2), "right_arc":(0,1,3)}


@njit(cache=True)
def trim_decay(v, g, live, nlive):
    """Prevent subnormal arithmetic on long runs. Keep event order and refractory times."""
    for j in range(nlive):
        i=live[j]
        if abs(g[i])<1e-200:
            g[i]=0.
        if abs(v[i])<1e-200:
            v[i]=0.


class Walker(Body):
    """1 ms motor controller, 0.1 ms MuJoCo steps, 25 ms neural exchange."""
    def __init__(self, seed=3):
        super().__init__(seed)
        self.skip = round(.001 / self.sim.timestep)
        c = self.controller
        c.timestep *= self.skip
        c.cpg_network.timestep *= self.skip
        c.retraction_persistence_steps = round(c.retraction_persistence_steps / self.skip)

    def tick(self, drive, seconds=DT):
        sim, ctrl = self.sim, self.controller
        n = round(seconds / sim.timestep)
        if n % self.skip or not np.isfinite(drive).all():
            raise ValueError("Invalid motor interval or signal")
        self.resting = bool(np.max(drive)<.05)
        if self.resting:
            ctrl.cpg_network.curr_magnitudes[:] = 0
            self.last = self.stand
            apply_locomotion_action(sim,self.name,self.stand)
            mujoco.mj_step(sim.mj_model,sim.mj_data,nstep=n)
        else:
            for _ in range(n//self.skip):
                obs=HybridControllerObservation.from_sim(sim,self.name)
                self.last=ctrl.step(drive,obs)
                apply_locomotion_action(sim,self.name,self.last)
                mujoco.mj_step(sim.mj_model,sim.mj_data,nstep=self.skip)
        return self.pose()


def wing_graph(base):
    """Select four annotated DNg02 cells in the same signed whole-brain graph."""
    import pandas as pd
    table=pd.read_csv(DATA/"Supplemental_file1_neuron_annotations.tsv",sep="\t",
                      usecols=["root_id","side"],dtype={"root_id":"int64"})
    side=table.set_index("root_id").side.reindex(base.root_ids).fillna("").to_numpy()
    outputs=[]
    for label in WING_CHANNELS:
        kind,suffix=label.rsplit("_",1)
        idx,=np.flatnonzero((base.types==kind)&(side==("left" if suffix=="L" else "right")))
        outputs.append(idx)
    ids=np.asarray(outputs,dtype=np.int32)
    return Graph(base.root_ids,base.types,base.edges,ids,select_inputs(base.edges,ids))


class Circuit:
    def __init__(self,base,body,flight,seed,blocked=False):
        self.flight=flight
        self.graph=wing_graph(base) if flight else base
        self.labels=WING_CHANNELS if flight else tuple(OUTPUTS)
        self.brain=Brain(self.graph,silence_readout=blocked)
        self.rng,self.sense=(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
        self.last=None if flight else body.sample()["joints_rad"]
        self.motion=np.zeros(6)
        self.memory=np.zeros(4)

    def advance(self,pattern):
        graph=self.graph
        group=(WING_PATTERNS if self.flight else PATTERNS)[pattern]
        pulses=pulse_matrix(graph.groups,group,self.rng,graph.feedback,self.motion,self.sense)
        t,cols=np.where(pulses>=0)
        inputs=((t+1+self.brain.tick).astype(np.int32),pulses[t,cols])
        ticks,ids,hz=self.brain.advance(pulses)
        b=self.brain
        trim_decay(b.v,b.g,b.live,b.nlive)
        drive=self.decode_wing(hz) if self.flight else decode(hz)
        return drive,hz,ticks,ids,inputs

    def feedback(self,sample):
        if not self.flight:
            angles=sample["joints_rad"]
            movement=np.abs(angles-self.last).reshape(6,7).mean(axis=1)
            self.motion=np.clip((movement-.005)/.20,0,1)
            self.last=angles

    def decode_wing(self,hz):
        # Virtual engineering interface only. The DNg02 d/e subtypes have NOT
        # been shown to encode these specific setpoints. No action label enters.
        self.memory=np.maximum(np.minimum(hz/40.,1.), self.memory*.56)
        self.memory[self.memory<.08]=0.
        dl,dr,el,er=self.memory
        enabled=min(1.,dl+dr)
        altitude=.37*(dl+dr)
        speed=enabled*.68*max(el,er)
        turn=enabled*.53*(el-er)
        return np.array([altitude,speed,turn])


class Target:
    """Distance is forward displacement in the starting frame, not path length."""
    def __init__(self,goal,pose):
        self.goal=goal
        self.start=pose.copy()
        self.pose=pose.copy()
        self.frame=math.radians(float(pose[3]))
        self.along=self.cross=self.rot=self.path=0.
        self.ticks=0
        self.airborne_ticks=0
        self.value=float(goal["value"])
        self.kind=goal["unit"]
        self.action=goal["action"]
        self.vertical=self.action=="fly" and goal.get("mode")=="vertical"
        self.sign=1 if self.action=="left" else -1
        self.settling=0
        self.finished=False
        self.success=False
        self.error=0.
        self.correction=0
        self.retries=0
        self.prev_check=0.
        self.message=""
        self.max_cross=0.
        self.max_drift=0.
        self.max_height=float(pose[2])
        self.timeout=(self.value*.18+5 if self.kind=="mm" else
                      self.value/25+4 if self.kind=="deg" else self.value+4)

    @property
    def elapsed(self):
        return self.ticks*DT

    @property
    def airborne_s(self):
        return self.airborne_ticks*DT

    @property
    def achieved(self):
        return self.along if self.kind=="mm" else self.sign*self.rot if self.kind=="deg" else self.elapsed

    @property
    def remaining(self):
        return self.value-self.achieved

    @property
    def progress(self):
        return min(1.,max(0.,self.achieved/self.value))

    @property
    def heading_error(self):
        # Look slightly ahead on the requested line. Return to it after disturbances.
        ahead=max(1.6,min(6.5,self.remaining)) if self.kind=="mm" else 6.5
        desired=-math.degrees(math.atan2(self.cross,ahead))
        return yaw_change(desired,self.rot)

    def observe(self,pose):
        self.ticks+=1
        self.rot+=float(yaw_change(pose[3],self.pose[3]))
        self.path+=float(np.linalg.norm(pose[:2]-self.pose[:2]))
        self.pose=pose.copy()
        x,y=pose[:2]-self.start[:2]
        self.along=float(math.cos(self.frame)*x+math.sin(self.frame)*y)
        self.cross=float(-math.sin(self.frame)*x+math.cos(self.frame)*y)
        self.max_cross=max(self.max_cross,abs(self.cross))
        self.max_drift=max(self.max_drift,math.hypot(x,y))
        self.max_height=max(self.max_height,float(pose[2]))
        self.error=.58*self.error+.42*self.heading_error
        if self.correction:
            self.correction-=1

    def telemetry(self):
        delta=self.achieved-self.prev_check
        self.prev_check=self.achieved
        return dict(progress=round(self.progress,4),remaining=round(self.remaining,3),
                    elapsed_s=round(self.elapsed,3),cross_track_mm=round(self.cross,3),
                    heading_error_deg=round(self.heading_error,2),stalled=bool(delta<.1),
                    stable=bool(self.pose[2]>.5),complete=bool(self.success))

    def pattern(self):
        if self.settling or self.action=="stop":
            return "quiet"
        if self.action=="forward":
            threshold=2.0 if self.correction or (self.kind=="mm" and self.remaining<6) else 3.8
            if self.error>threshold:
                return "bias_A"
            if self.error< -threshold:
                return "bias_B"
            return "both"
        if self.action in ("left","right"):
            direction=self.sign
            if self.kind=="deg" and self.remaining<0:
                direction*=-1
            return "bias_A" if direction>0 else "bias_B"
        raise ValueError(self.action)

    def check_walk(self):
        if self.pose[2]<.5 or self.pose[2]>2.7:
            self.finish(False,"보행 자세가 불안정해 중단했습니다.")
        elif self.elapsed>=self.timeout:
            self.finish(False,"목표에 도달하지 못해 제한 시간에 중단했습니다.")
        elif self.kind=="s":
            if self.elapsed+1e-8>=self.value:
                ok={"forward":self.along>.1, "left":self.rot>.5, "right":self.rot<-.5,
                    "explore":self.path>1., "stop":self.path<1.}[self.action]
                self.finish(ok,"요청한 시간 동안 실행했습니다." if ok else "요청한 움직임을 확인하지 못했습니다.")
        elif self.settling:
            self.settling-=1
            if not self.settling:
                if self.kind=="mm":
                    tolerance=min(.6,max(.25,.04*self.value))
                    ok=abs(self.remaining)<=tolerance and abs(self.cross)<=max(.6,min(1.5,self.value*.06))
                    self.finish(ok, f"전진 {self.along:.3f} mm · 가로 오차 {self.cross:+.3f} mm")
                elif abs(self.remaining)<=min(5.,self.value*.5) or self.retries>=4:
                    self.finish(abs(self.remaining)<=min(5.,self.value*.5), f"회전 {self.rot:+.2f}°")
                else:
                    self.retries+=1
        elif (self.kind=="mm" and self.remaining<=.12) or (self.kind=="deg" and abs(self.remaining)<=min(2.8,self.value*.5)):
            self.settling=6

    def finish(self,success,message):
        self.finished=True
        self.success=bool(success)
        self.message=message
