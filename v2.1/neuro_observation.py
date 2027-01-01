"""Behavior decoding in observation mode, where a neural prediction cannot drive its own label."""
from pathlib import Path
import csv
import json
import argparse
import numpy as np
from neuro_brain import Graph
from neuro_experiment import coupled
from neuro_sources import verify

LABELS = ("forward", "left", "right", "stop")


def measured(segment):
    """A trial has one label from actual 0.5 s kinematics, independent of the command."""
    if segment["path_mm"] < .5:
        return "stop"
    if abs(segment["dyaw_deg"]) < 25:
        return "forward"
    return "left" if segment["dyaw_deg"] > 0 else "right"


def centroid_decode(x, labels, train):
    """Nearest centroid from training-only firing rates. Return out-of-seed decisions."""
    if set(labels[train]) != set(LABELS):
        raise ValueError("The training set does not cover all movements")
    means = np.stack([x[train & (labels==label)].mean(axis=0) for label in LABELS])
    distances = np.sum((x[~train, None, :] - means[None, :, :])**2, axis=2)
    return np.array(LABELS)[np.argmin(distances, axis=1)], means


def observe(folder, seeds=range(12), train_count=6):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    verify()
    g=Graph.load()
    # Neither injected neurons nor the four selected DN outputs enter the classifier.
    excluded=np.concatenate([g.feedback.ravel(),g.readout,*g.groups])
    rows, counts = [], []
    for idx,seed in enumerate(seeds):
        for action in LABELS:
            meta,_,raw,_=coupled(g,[dict(action=action,pattern="quiet",seconds=.5)],
                                 mode="observe",seed=seed)
            segment=meta["segments"][0]
            rows.append(dict(seed=seed,partition="train" if idx<train_count else "test",
                             requested=action,observed=measured(segment),
                             path_mm=segment["path_mm"],turn_deg=segment["dyaw_deg"]))
            counts.append(np.bincount(raw["spike_indices"],minlength=len(g.root_ids)))
        print("Observed four independent trials, seed", seed, flush=True)
    y=np.array([r["observed"] for r in rows])
    train=np.array([r["partition"]=="train" for r in rows])
    rates=np.asarray(counts)/.5
    np.savez_compressed(folder/"rates.npz", hz=rates.astype(np.float32),
                        root_ids=g.root_ids,excluded_indices=excluded)
    keep=np.any(rates[train]>0,axis=0)
    keep[excluded]=False
    features=np.flatnonzero(keep)
    predictions,means=centroid_decode(rates[:,keep],y,train)
    confusion=np.zeros((4,4),dtype=int)
    for i,pred in zip(np.flatnonzero(~train),predictions):
        rows[i]["decoded"]=pred
        confusion[LABELS.index(y[i]),LABELS.index(pred)] += 1
    def table(name,fields,records):
        with (folder/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(records)
    table("trials.csv",[*rows[0],"decoded"],rows)
    by_type=[]
    for j in np.argsort(-np.ptp(means,axis=0)):
        idx=features[j]
        row=dict(root_id=str(g.root_ids[idx]),cell_type=g.types[idx])
        for label,m in zip(LABELS,means[:,j]):
            mask=~train & (y==label)
            row["train_"+label+"_hz"]=float(m)
            row["test_"+label+"_hz"]=float(rates[mask,idx].mean()) if np.any(mask) else None
        by_type.append(row)
    if by_type:
        table("responses.csv",list(by_type[0]),by_type)
    summary=dict(labels=LABELS, confusion_true_rows_predicted_columns=confusion.tolist(),
                 correct=int(np.trace(confusion)),tested=int(confusion.sum()),features=len(features),
                 train_seeds=sorted(set(r["seed"] for r in rows if r["partition"]=="train")),
                 test_seeds=sorted(set(r["seed"] for r in rows if r["partition"]=="test")),
                 control="No afferent signal and no command input give no spikes in this model.")
    (folder/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    observe(p.parse_args().folder)
