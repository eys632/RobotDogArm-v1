"""Read a recording without loading FlyGym or Ollama. Export exact events or voltage traces."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np


def extract(folder, output, selection=None):
    folder=Path(folder)
    with np.load(folder/"neural.npz",allow_pickle=False) as data:
        ids,types=data["root_ids"],data["cell_types"]
        ticks,neurons=data["spike_ticks"],data["spike_indices"]
        width=int(data["ticks_per_bin"])
        ms=float(data["tick_ms"])
        with (folder/"timeline.csv").open(encoding="utf-8-sig",newline="") as f:
            states=list(csv.DictReader(f))
        if selection:
            names=json.loads((folder/"run.json").read_text(encoding="utf-8"))["readout"]
            indexes={str(value):i for i,value in enumerate(ids)}
            wanted=list(dict.fromkeys(names.get(label,label) for label in selection))
            if not set(wanted).issubset(indexes):
                raise ValueError("Unknown root ID or channel. Available channels: " + ", ".join(names))
            selected=[indexes[label] for label in wanted]
            volts=data["voltage_mv"][:,selected]
            counts=np.stack([np.bincount((ticks[neurons==i]-1)//width,minlength=len(states))
                             for i in selected],axis=1)
        with Path(output).open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f)
            if not selection:
                writer.writerow(["time_ms","root_id","cell_type","step","requested","bin_end_s"])
                for tick,i in zip(ticks,neurons):
                    row=states[(int(tick)-1)//width]
                    writer.writerow([round(tick*ms,6),ids[i],types[i],row["step"],row["action"],row["t_s"]])
            else:
                writer.writerow(["t_s","step","requested","speed_mm_s","turn_deg_s","root_id",
                                 "cell_type","voltage_mv","spikes","rate_hz"])
                for t,row in enumerate(states):
                    for j,i in enumerate(selected):
                        writer.writerow([row[k] for k in ("t_s","step","action","speed_mm_s","turn_deg_s")]
                                        +[ids[i],types[i],volts[t,j],counts[t,j],counts[t,j]*1000/(width*ms)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path,help="New CSV, refuses to overwrite")
    p.add_argument("--cells",nargs="+",help="FlyWire IDs or channel names for sampled traces")
    a=p.parse_args()
    extract(a.folder,a.output,a.cells)
