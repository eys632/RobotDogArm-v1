"""Empirical selection of virtual input patterns from physical motion, without an LLM."""
from pathlib import Path
import json
import statistics
from neuro_experiment import coupled, PATTERNS

DEFAULT = Path(__file__).with_name("neuro_calibration.json")
VERSION = "v783-25ms-saturating-1"


def choose(trials):
    """Rank by worst replicate. All outcomes are measured after identical 0.5 s trials."""
    metrics = {}
    for group in {t["pattern"] for t in trials}:
        rows = [row for row in trials if row["pattern"] == group]
        if any(r["final_z_mm"] < .6 for r in rows):
            continue
        metrics[group] = {
            "forward": min(r["dx_mm"]-.1*abs(r["dyaw_deg"])-.5*abs(r["dy_mm"]) for r in rows),
            "left": min(r["dyaw_deg"] for r in rows),
            "right": min(-r["dyaw_deg"] for r in rows),
            "stop": -max(r["path_mm"] for r in rows),
        }
    result = {}
    for action, minimum in (("forward",2.), ("left",15.), ("right",15.), ("stop",-.15)):
        score, name = max((m[action],g) for g,m in metrics.items())
        if score < minimum:
            raise RuntimeError(f"No pattern passed calibration for {action} ({score:.2f})")
        result[action] = name
    if len(set(result.values())) != 4:
        raise RuntimeError("Calibration did not separate four behaviors")
    return result


def calibrate(graph, seeds=(1,2,5), path=DEFAULT):
    trials=[]
    for seed in seeds:
        for name in PATTERNS:
            meta,bins,_,_=coupled(graph, [dict(action="probe",pattern=name,seconds=.5)],
                                  seed=seed,collect=False)
            record=meta["segments"][0]
            record["seed"]=seed
            for k in ("walk_l_hz","walk_r_hz","left_hz","right_hz"):
                record[k]=statistics.mean(r[k] for r in bins)
            print(f"seed {seed} {name:<9} X {record['dx_mm']:+5.2f} mm   yaw {record['dyaw_deg']:+6.2f}°", flush=True)
            trials.append(record)
    selected=choose(trials)
    data=dict(version=VERSION, selected=selected, trials=trials)
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    print("Selected",selected)
    return selected


def read_calibration(path=DEFAULT):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    selected=choose(data["trials"])
    if data["version"]!=VERSION or data["selected"]!=selected or not set(selected.values())<=PATTERNS.keys():
        raise ValueError("Run --calibrate for this version")
    return selected
