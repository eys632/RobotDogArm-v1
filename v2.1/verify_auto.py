"""Offline integrity checks for a recorded run. Optional replay of the virtual neural inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def check(ok, what):
    if not ok:
        raise ValueError(what)


def replay(data, meta, voltage):
    from auto_control import Graph, wing_graph, trim_decay
    from neuro_brain import Brain, TICKS_PER_BIN
    g=Graph.load()
    if meta["mode"]=="auto_flight":
        g=wing_graph(g)
    np.testing.assert_array_equal(data["root_ids"],g.root_ids)
    np.testing.assert_array_equal(data["readout_indices"],g.readout)
    brain=Brain(g,silence_readout=meta["silenced"])
    t=data["stimulus_ticks"]-1
    cells=data["stimulus_indices"]
    fired=data["spike_ticks"]
    neuron=data["spike_indices"]
    width=TICKS_PER_BIN
    check(np.all(t[1:]>=t[:-1]) and np.all((t>=0)&(t<len(voltage)*width)), "stimulus times")
    pulses=np.full((width,max(1,int(np.max(np.bincount(t),initial=0)))),-1,dtype=np.int32)
    a=c=0
    for j,expected in enumerate(voltage):
        pulses.fill(-1)
        b=np.searchsorted(t,(j+1)*width)
        slot=-1
        for tick,idx in zip(t[a:b],cells[a:b]):
            k=tick%width
            pos=pos+1 if k==slot else 0
            pulses[k,pos]=idx
            slot=k
        times,indices,_=brain.advance(pulses)
        trim_decay(brain.v,brain.g,brain.live,brain.nlive)
        d=np.searchsorted(fired,(j+1)*width,side="right")
        check(np.array_equal(times,fired[c:d]) and np.array_equal(indices,neuron[c:d]),
              f"spike replay at bin {j+1}")
        check(np.array_equal((brain.v-52.).astype(np.float32),expected),f"voltage replay at bin {j+1}")
        a,c=b,d
    check(a==len(t) and c==len(fired),"unconsumed events")


def verify(folder, repeat=False):
    folder=Path(folder)
    run=json.loads((folder/"run.json").read_text(encoding="utf8"))
    with (folder/"timeline.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    n=len(rows)
    check(n>0,"empty timeline")
    dt=run["step_ms"]/1000
    np.testing.assert_allclose([float(r["t_s"]) for r in rows],np.arange(1,n+1)*dt)
    with np.load(folder/"body.npz",allow_pickle=False) as body:
        check(all(len(body[k])==n for k in body.files),"body length")
        if run["mode"]=="auto_flight" and run["success"]:
            check(body["ground_contacts"][-1]>0 and body["wing_hz"][-1]==0,"landing")
            alt=np.array([float(r["z_mm"])-run["ground_z_mm"] for r in rows])
            check(alt.max()>=2 and alt[-1]<.35,"flight height")
            check(np.sum((alt>=1)&(body["ground_contacts"]==0))*dt>=run["goals"][0]["value"]*.75,"air time")
            if run["goals"][0].get("mode")=="vertical":
                drift=max(np.hypot(float(r["x_mm"])-run["initial"]["x_mm"],
                                   float(r["y_mm"])-run["initial"]["y_mm"]) for r in rows)
                segment=run["segments"][0]
                check(drift<=segment["drift_limit_mm"],"vertical drift")
                np.testing.assert_allclose(drift,segment["max_drift_mm"],atol=1.e-10)
                check(all(r["pattern"] in ("hover","ground") for r in rows),"unexpected maneuver")
        if run["mode"]=="auto_walk":
            prev=run["initial"]
            for s in run["segments"]:
                last=next(r for r in reversed(rows) if int(r["step"])==s["step"])
                yaw=np.deg2rad(float(prev["yaw_deg"]))
                delta=complex(float(last["x_mm"])-float(prev["x_mm"]),
                              float(last["y_mm"])-float(prev["y_mm"]))*np.exp(-1j*yaw)
                np.testing.assert_allclose([delta.real,delta.imag],[s["along_mm"],s["cross_track_mm"]],atol=1e-9)
                prev=last
    with np.load(folder/"neural.npz",allow_pickle=False) as data:
        volts=data["voltage_mv"]
        check(volts.shape==(n,run["neuron_count"]),"voltage matrix dimensions")
        for i in range(0,n,100):
            check(np.isfinite(volts[i:i+100]).all(),"nonfinite voltage")
        cells=data["spike_indices"]
        width=int(data["ticks_per_bin"])
        bins=(data["spike_ticks"]-1)//width
        check(len(cells)==run["spike_count"] and len(np.unique(cells))==run["active_neurons"],"neuron totals")
        np.testing.assert_array_equal(np.bincount(bins,minlength=n),[int(r["spikes"]) for r in rows])
        for i,key in zip(data["readout_indices"],("walk_l_hz","walk_r_hz","left_hz","right_hz")):
            hz=np.bincount(bins[cells==i],minlength=n)/dt
            np.testing.assert_allclose(hz,[float(r[key]) for r in rows])
            if run["silenced"]:
                check(not hz.any(),"readout was active")
        if repeat:
            replay(data,run,volts)
    return dict(folder=str(folder),bins=n,neurons=run["neuron_count"],spikes=len(cells),
                replayed=repeat,goal_met=run["success"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    parser.add_argument("--replay",action="store_true",help="Recompute all spikes and voltage samples")
    args=parser.parse_args()
    for directory in args.folders:
        print(verify(directory,args.replay),flush=True)
