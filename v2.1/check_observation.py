"""Compare against the sensor-only baseline and test changed CPG signals."""
import csv
import json
import argparse
from pathlib import Path
import numpy as np
from neuro_experiment import coupled
from neuro_brain import Graph
from neuro_sources import verify
from neuro_observation import LABELS, centroid_decode, measured

MODIFIED = {"forward":(.85,.85), "left":(.65,1.12), "right":(1.12,.65), "stop":(0.,0.)}


def evaluate(x,y,split):
    pred,_=centroid_decode(x,y,split)
    cm=np.zeros((4,4),dtype=int)
    for actual,guess in zip(y[~split],pred):
        cm[LABELS.index(actual),LABELS.index(guess)]+=1
    return dict(correct=int(np.trace(cm)),total=int(cm.sum()),
                moving_correct=int(np.trace(cm[:-1,:-1])),moving_total=int(cm[:-1,:].sum()),
                confusion=cm.tolist())


def check(folder):
    verify()
    g=Graph.load()
    with np.load(folder/"rates.npz") as d:
        assert np.array_equal(g.root_ids,d["root_ids"])
        x=d["hz"]
        excluded=d["excluded_indices"]
    with (folder/"trials.csv").open(encoding="utf-8-sig") as f:
        records=list(csv.DictReader(f))
    train=np.array([r["partition"]=="train" for r in records])
    labels=np.array([r["observed"] for r in records])
    keep=np.any(x[train]>0,axis=0)
    keep[excluded]=False
    aff=g.feedback.ravel()
    report=dict(modified_drive=MODIFIED,labels=LABELS,baseline_network=evaluate(x[:,keep],labels,train),
                baseline_sensors=evaluate(x[:,aff],labels,train))
    new_x=[]
    observations=[]
    for seed in sorted({int(r["seed"]) for r in records if r["partition"]=="test"}):
        for action in LABELS:
            m,_,data,_=coupled(g,[dict(action=action,pattern="quiet",seconds=.5)],
                               seed=seed,mode="observe",reference=MODIFIED)
            new_x.append(np.bincount(data["spike_indices"],minlength=len(g.root_ids))/.5)
            segment=m["segments"][0]
            observations.append(dict(seed=seed,requested=action,observed=measured(segment),
                                     path_mm=segment["path_mm"],dyaw_deg=segment["dyaw_deg"]))
        print("Changed drive",seed,flush=True)
    x2=np.vstack([x[train],np.stack(new_x)])
    labels2=np.concatenate([labels[train],[r["observed"] for r in observations]])
    split=np.arange(len(x2))<int(train.sum())
    report.update(changed_network=evaluate(x2[:,keep],labels2,split),
                  changed_sensors=evaluate(x2[:,aff],labels2,split),trials=observations)
    print({key:val for key,val in report.items() if key!="trials"})
    (folder/"changed_drive.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    check(p.parse_args().folder)
