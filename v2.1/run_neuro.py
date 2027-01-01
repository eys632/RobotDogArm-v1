"""Command-line entry point. Uses only a local language model and a virtual fly."""
from datetime import datetime
from pathlib import Path
import argparse
import json
import tempfile
import webbrowser
import neuro_sources
from neuro_brain import Graph
from neuro_calibration import read_calibration, calibrate, DEFAULT, VERSION
from neuro_experiment import coupled, save
from neuro_llm import plan, MODELS, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent


def run(prompt, steps, graph, *, folder, model, seed=3, mode="brain", feedback=True,
        frames=True, viewer=False, live=True):
    with tempfile.TemporaryDirectory(prefix="neurofly_") as tmp:
        image_dir = Path(tmp)/"frames" if frames else None
        result = coupled(graph, steps, seed=seed, mode=mode, feedback=feedback,
                         viewer=viewer, live=live, frames=image_dir)
        meta=result[0]
        meta["calibration_version"] = VERSION if mode!="observe" else None
        meta["dataset_sha256"] = {k:v[1] for k,v in neuro_sources.FILES.items()}
        for s in meta["segments"]:
            print(f"{s['action']:7} {s['seconds']:.2f}s   dx={s['dx_mm']:+.2f} mm "
                  f"dy={s['dy_mm']:+.2f} mm   yaw={s['dyaw_deg']:+.1f}°",flush=True)
        report=save(folder,result,prompt,model,frames=image_dir)
        print(f"Fired: {meta['active_neurons']:,} / {meta['neuron_count']:,} model neurons, "
              f"{meta['spike_count']:,} spikes.\n{report}",flush=True)
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--model",choices=MODELS,default=DEFAULT_MODEL)
    parser.add_argument("--seed",type=int,default=3)
    parser.add_argument("--mode",choices=["brain","silenced","observe"],default="brain")
    parser.add_argument("--preview",action="store_true",help="Parse prompt only")
    parser.add_argument("--calibrate",action="store_true",help="Run candidate trials and save calibration")
    parser.add_argument("--no-feedback",action="store_true",help="Disconnect virtual leg feedback")
    parser.add_argument("--no-frames",action="store_true",help="Skip off-screen rendering")
    parser.add_argument("--viewer",action="store_true",help="Show MuJoCo during the experiment")
    parser.add_argument("--open",action="store_true",help="Open the offline HTML on completion")
    parser.add_argument("--out",type=Path,help="New output folder. Existing runs are never overwritten.")
    args=parser.parse_args()
    if args.calibrate:
        neuro_sources.verify()
        return calibrate(Graph.load())
    prompt=args.prompt or input("초파리에게 시킬 동작을 입력하세요 > ")
    intents=plan(prompt,model=args.model)
    print("Ollama",args.model,json.dumps(intents,ensure_ascii=False),flush=True)
    if args.preview:
        return
    if not 0<=args.seed<2**32:
        raise ValueError("Use a seed from 0 through 2^32-1")
    folder=args.out or ROOT/"neuro_runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if folder.exists():
        raise FileExistsError(f"Select a new path: {folder}")
    neuro_sources.verify()
    graph=Graph.load()
    if args.mode=="observe":
        steps=[dict(i,pattern="quiet") for i in intents]
    else:
        mapping=read_calibration() if DEFAULT.is_file() else calibrate(graph)
        steps=[dict(i,pattern=mapping[i["action"]]) for i in intents]
    report=run(prompt,steps,graph,folder=folder,model=args.model,seed=args.seed,
               mode=args.mode,feedback=not args.no_feedback,frames=not args.no_frames,viewer=args.viewer)
    if args.open:
        webbrowser.open(report.resolve().as_uri())


if __name__=="__main__":
    try:
        main()
    except (ValueError,RuntimeError,OSError,ArithmeticError) as exc:
        raise SystemExit(f"실험 중단 · {exc}") from exc
