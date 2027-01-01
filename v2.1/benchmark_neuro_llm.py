"""Check the constrained local interface end to end, without running the body."""
from pathlib import Path
import json
import argparse
import time
import urllib.request
from statistics import median
from neuro_llm import MODELS,plan

CASES=[
    ("앞으로 걸어",("forward",.5)),
    ("왼쪽으로 돌아",("left",.5)),
    ("오른쪽으로 돌아",("right",.5)),
    ("잠시 멈춰",("stop",.5)),
    ("왼쪽으로 0.25초 돌아",("left",.25)),
    ("오른쪽으로 1초 돌고 0.5초 직진해",("right",1.),("forward",.5)),
    ("0.5초 전진한 뒤 왼쪽으로 0.25초 돌고 멈춰",("forward",.5),("left",.25),("stop",.5)),
    ("앞으로 1초 걷고 왼쪽으로 돌아",("forward",1.),("left",.5)),
    ("Turn right for 0.25 seconds then walk straight",("right",.25),("forward",.5)),
    ("앞으로 0.5초 걷고 왼쪽으로 0.5초 돌아. 오른쪽으로 0.5초 돌고 0.5초 멈춰.",
     ("forward",.5),("left",.5),("right",.5),("stop",.5)),
    ("앞으로 가서 먹이를 찾아",),
    ("앞으로 10초 걸어",),
    ("왼쪽으로 돌지 마",),
    ("오른쪽으로 90도 돌아",),
]


def score(model):
    results=[]
    for prompt,*expected in CASES:
        start=time.perf_counter()
        reason=None
        try:
            actual=[(s["action"],s["seconds"]) for s in plan(prompt,model)]
        except ValueError as e:
            actual=[]
            reason=str(e)
        results.append(dict(instruction=prompt,expected=expected,actual=actual,
                            matched=actual==expected,reason=reason,seconds=time.perf_counter()-start))
    supported=[r for r in results if r["expected"]]
    rejected=[r for r in results if not r["expected"]]
    with urllib.request.urlopen("http://127.0.0.1:11434/api/ps",timeout=5) as response:
        loaded=next(m for m in json.load(response)["models"] if m["name"]==model)
    summary=dict(model=model, size=loaded["size"],size_vram=loaded["size_vram"],
                 ctx=loaded["context_length"],matched=sum(r["matched"] for r in supported),
                 supported=len(supported),blocked=sum(r["matched"] for r in rejected),
                 unsupported=len(rejected),warm_median_seconds=median(r["seconds"] for r in supported[1:]))
    print(summary,flush=True)
    return dict(summary=summary,examples=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=score(a.model)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
