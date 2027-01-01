"""Independent virtual-body checks. No Ollama requests and no rendered frames."""
import argparse
import csv
from pathlib import Path
import numpy as np
from neuro_brain import Graph
from neuro_calibration import read_calibration
from neuro_experiment import coupled
from neuro_sources import verify


def passed(segment):
    action=segment["action"]
    turn=segment["dyaw_deg"]
    distance=segment["path_mm"]
    if segment["final_z_mm"] < .6:
        return False
    return {"forward": segment["dx_mm"] > 3 and abs(turn) <= 20,
            "left": turn > 15, "right": turn < -15,
            "stop": distance < .3}[action]


def validate(path, seeds=(3,4,6,7,8,9)):
    verify()
    graph=Graph.load()
    mapping=read_calibration()
    records=[]
    for i, seed in enumerate(seeds):
        # Alternate turn order. Forward always starts along the x axis.
        turns=["left","right"] if i%2 == 0 else ["right","left"]
        steps=[dict(action=a,pattern=mapping[a],seconds=.5) for a in ["forward",*turns,"stop"]]
        info, rows, _, _ = coupled(graph,steps,seed=seed,collect=False)
        for j, s in enumerate(info["segments"],1):
            block=[r for r in rows if r["step"]==j]
            means={name:np.mean([r[name] for r in block]) for name in
                   ["walk_l_hz","walk_r_hz","left_hz","right_hz","active"]}
            records.append(dict(seed=seed,step=j,**s,**means,passed=passed(s)))
            print(seed,s["action"],"dyaw",round(s["dyaw_deg"],1),"path",round(s["path_mm"],2),
                  "pass",passed(s),flush=True)
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(sum(r["passed"] for r in records),"/",len(records),"passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    validate(parser.parse_args().output)
