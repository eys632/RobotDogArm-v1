"""Pack recorded FlyGym trials into a single, offline presentation for a general audience."""
import argparse
import base64
import csv
import json
import math
from pathlib import Path

import numpy as np

from neuro_report import ANNOTATIONS

ROOT = Path(__file__).resolve().parent
DEMO = ("flight_verified","20261231_165150_170589","vertical_takeoff","vertical_readout_blocked","one_meter")
FIELDS = ("step","x_mm","y_mm","yaw_deg","altitude_mm","speed_mm_s","turn_deg_s","walk_l_hz",
          "walk_r_hz","left_hz","right_hz","drive_l","drive_r","along_mm","delta_yaw_deg",
          "cross_track_mm","lift","wing_hz","remaining")
KEYS = ("prompt","model","goals","segments","initial","decisions","silenced","success",
        "aborted","result_text","mode","step_ms","neuron_count","readout")


def encode(data):
    return base64.b64encode(data).decode("ascii")


def geometry(root_ids):
    import pandas as pd
    table = pd.read_csv(ANNOTATIONS,sep="\t",usecols=["root_id","pos_x","pos_y"],dtype={"root_id":"int64"})
    points = table.drop_duplicates("root_id").set_index("root_id").reindex(root_ids).to_numpy(dtype=float)
    valid = np.isfinite(points).all(axis=1)
    xy = points[valid]
    # Only display coordinates are quantized. Keep the same scale on X and Y.
    limits = np.ptp(xy,axis=0)
    norm = np.full_like(points,-1.)
    norm[valid] = (xy-xy.min(axis=0))/limits
    packed = np.rint(norm[valid]*65535).astype("<u2")
    return norm,dict(xy=encode(packed.tobytes()),aspect=float(limits[0]/limits[1]),mapped=int(valid.sum()))


def pack(folder,reference,coords):
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8-sig"))
    result = {k:meta[k] for k in KEYS if k in meta}
    with (folder/"timeline.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    dt = meta["step_ms"]/1000
    if not n or not all(math.isclose(float(r["t_s"]),i*dt,abs_tol=.000001) for i,r in enumerate(rows,1)):
        raise ValueError(f"{folder} has no continuous recording")
    with np.load(folder/"neural.npz",allow_pickle=False) as data:
        ids = data["root_ids"]
        if not np.array_equal(ids,reference):
            raise ValueError("Mismatched connectome versions")
        types = data["cell_types"]
        width = int(data["ticks_per_bin"])
        t = data["spike_ticks"].astype(np.int64)-1
        idx = data["spike_indices"]
        stim = data["stimulus_ticks"].astype(np.int64)-1
        role = np.zeros(len(ids),dtype=int)
        role[data["input_indices"]] = 1
        role[data["readout_indices"]] = 2
        if np.any(t<0) or np.any(t>=n*width) or np.any(stim<0) or np.any(stim>=n*width):
            raise ValueError("Recorded spikes out of range")
        cells,slots = np.unique(idx,return_inverse=True)
        result["cells"] = [[round(x,5),round(y,5),int(role[q]),str(ids[q]),str(types[q])] for q,(x,y) in zip(cells,coords[cells])]
        # Each listed neuron appears once per 25 ms bin, independent of spike count.
        # A little-endian, variable length list is delimited by the active count in each row.
        codes = np.unique((t//width)*len(cells)+slots)
        active,spikes = np.bincount(codes//max(1,len(cells)),minlength=n),np.bincount(t//width,minlength=n)
        inputs = np.bincount(stim//width,minlength=n)
        if len(cells)>65535:
            raise ValueError("Too many active cells to encode as 16-bit indices")
        result["events"] = encode((codes%max(1,len(cells))).astype("<u2").tobytes())
        for q,key in zip(data["readout_indices"],FIELDS[7:11]):
            rates = np.bincount(t[idx==q]//width,minlength=n)/dt
            if not np.allclose(rates,[float(r[key]) for r in rows]):
                raise ValueError(f"{folder} inconsistent readout {key}")
    path = 0.
    x,y = meta["initial"]["x_mm"],meta["initial"]["y_mm"]
    samples = []
    for i,r in enumerate(rows):
        if int(r["active"])!=active[i] or int(r["spikes"])!=spikes[i]:
            raise ValueError(f"{folder} spike totals differ at sample {i+1}")
        xx,yy = float(r["x_mm"]),float(r["y_mm"])
        path += math.hypot(xx-x,yy-y)
        x,y = xx,yy
        samples.append([*(round(float(r.get(k,0)),5) for k in FIELDS),r["pattern"],
                        int(inputs[i]),int(active[i]),int(spikes[i]),round(path,5)])
    result["samples"] = samples
    result["photos"] = [[i,encode(p.read_bytes())] for i in sorted(set(meta.get("frame_indices",[])))
                        if isinstance(i,int) and 0<=i<=n and (p:=folder/"frames"/f"{i:04d}.jpg").is_file()]
    return result


def write_story(folder,*,demo=False,output=None):
    folder=Path(folder)
    runs = [folder/name for name in DEMO] if demo else [folder]
    with np.load(runs[0]/"neural.npz",allow_pickle=False) as f:
        reference = f["root_ids"]
    coords,background=geometry(reference)
    fields = (*FIELDS,"pattern","inputs","active","spikes","path")
    data = dict(bg=background,fields=fields,runs=[pack(d,reference,coords) for d in runs])
    page = (ROOT/"fly_story.template.html").read_text(encoding="utf8")
    payload = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    payload = payload.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    if page.count("__STORY_DATA__")!=1:
        raise ValueError("Missing story template field")
    dest = Path(output) if output else (ROOT/"fly_showcase.html" if demo else folder/"story.html")
    dest.write_text(page.replace("__STORY_DATA__",payload),encoding="utf-8")
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path,nargs="?",help="Omit for the bundled presentation")
    args=p.parse_args()
    print(write_story(args.folder or ROOT/"auto_runs",demo=not args.folder))
