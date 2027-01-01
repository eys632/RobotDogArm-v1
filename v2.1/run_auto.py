"""Autonomous simulated fly: bounded local LLM goals, spike-mediated motion, telemetry."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time

from auto_intent import plan, review, pilot, MODELS, DEFAULT_MODEL

ROOT=Path(__file__).resolve().parent


def emit(event,**data):
    print(json.dumps(dict(event=event,**data),ensure_ascii=False,allow_nan=False),flush=True)


def ensure_local_model():
    """Reuse the endpoint, or start this PC's existing WSL installation on demand."""
    if os.name!="nt":
        return

    def listening():
        try:
            with socket.create_connection(("127.0.0.1",11434),timeout=.35):
                return True
        except OSError:
            return False

    if listening():
        return
    emit("status",message="WSL에 설치된 로컬 Ollama를 시작합니다.")
    cmd=('export OLLAMA_MODELS="$HOME/ollama-local/models" OLLAMA_HOST=127.0.0.1:11434; '
         'exec "$HOME/ollama-local/bin/ollama" serve')
    try:
        service=subprocess.Popen(["wsl.exe","-e","bash","-lc",cmd],stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
    except OSError as exc:
        raise RuntimeError("로컬 Ollama 연결과 WSL 설치 상태를 확인해 주세요.") from exc
    for _ in range(80):
        if listening():
            return
        if service.poll() is not None:
            break
        time.sleep(.25)
    raise RuntimeError("WSL의 ~/ollama-local 설치본을 시작하지 못했습니다. AUTONOMY.md의 실행법을 확인하세요.")


def estimate(goal):
    return goal["value"]/{"s":1,"mm":13,"deg":80}[goal["unit"]]+(.8 if goal["action"]=="fly" else 0.)


def pilot_state(target,body,last):
    x,y,z,yaw=target.pose
    return dict(t_s=round(target.elapsed,3),altitude_mm=round(float(z-getattr(body,"ground_z",0)),3),
                x_mm=round(float(x),2),y_mm=round(float(y),2),yaw_deg=round(float(yaw),2),
                remaining_s=round(target.remaining,3),last_maneuver=last,
                turn_bias_deg=round(target.rot,2))


def maneuver(target,chosen):
    if target.action=="explore":
        return {"straight":"both","left_arc":"bias_A","right_arc":"bias_B"}[chosen]
    if target.remaining<=1.e-8:
        return "ground"
    if target.vertical or target.elapsed<.325:
        return "hover"
    if chosen=="descend":
        return "straight" if target.ticks%3==0 else "glide"
    if chosen=="climb":
        return "hover"
    if target.ticks%5==4:
        return "glide"
    return chosen


def check_flight(target,body,sample):
    from auto_control import VERTICAL_DRIFT_MM
    above=float(target.pose[2]-body.ground_z)
    if above>=1. and sample["ground_contacts"]==0:
        target.airborne_ticks+=1
    if target.elapsed>=.65 and target.max_height<body.ground_z+2:
        target.finish(False,"이륙 실패 · 필요한 높이에 도달하지 못했습니다.")
    elif target.elapsed>=target.value+.55:
        landed=(above<.35 and sample["ground_contacts"]>0 and float(sample["wing_hz"])<1)
        if landed and target.vertical:
            reason=""
            if target.max_drift>VERTICAL_DRIFT_MM:
                reason=" · 수평 이탈 한도 초과"
            elif target.airborne_s<.75*target.value:
                reason=" · 체공 시간 부족"
            target.finish(not reason, f"수직 이륙 · 최고 고도 {target.max_height-body.ground_z:.2f} mm"
                          f" · 최대 수평 이탈 {target.max_drift:.3f} mm · 착륙"+reason)
        elif landed:
            ok=target.path>=2. and target.airborne_s>=.75*target.value
            target.finish(ok,f"최고 고도 {target.max_height-body.ground_z:.2f} mm · 수평 경로 {target.path:.2f} mm · 착륙"
                            +("" if ok else " · 체공 시간 또는 이동 거리 부족"))
        elif target.elapsed>=target.value+2:
            target.finish(False,"착륙을 확인하지 못했습니다.")


def step_text(t):
    if t.kind=="mm":
        return f"전진 {t.along:.2f} / {t.value:g} mm · 가로 오차 {t.cross:+.2f} mm"
    if t.kind=="deg":
        return f"회전 {t.rot:+.1f}° · 목표 {t.value*t.sign:+g}°"
    if t.vertical:
        return f"고도 {t.pose[2]-t.start[2]:.2f} mm · 최대 수평 이탈 {t.max_drift:.3f} mm"
    if t.action=="fly":
        return f"고도 {t.pose[2]-t.start[2]:.2f} mm · 수평 경로 {t.path:.2f} mm"
    return f"{t.elapsed:.2f} / {t.value:g}초 · 경로 {t.path:.2f} mm"


def execute(prompt,goals,model,folder,seed,viewer,render,blocked=False):
    from auto_control import DT,Walker,Target,Circuit,Graph
    from auto_record import Recording
    from neuro_sources import verify
    from neuro_report import write_report
    from neuro_analysis import analyze
    emit("status",message="FlyWire 연결망과 가상 초파리를 준비합니다.")
    verify()
    g=Graph.load()
    flight=goals[0]["action"]=="fly"
    if flight:
        from auto_flight import FlightBody
        body=FlightBody(seed,hold_position=goals[0].get("mode")=="vertical")
    else:
        body=Walker(seed)
    circuit=Circuit(g,body,flight,seed,blocked)
    estimate_s=sum(map(estimate,goals))
    completed=0.
    success=True
    with Recording(folder,body,circuit,prompt,model,seed,goals,viewer,render,estimate_s) as rec:
        rec.meta["silenced"]=blocked
        for step,goal in enumerate(goals,1):
            target=Target(goal,body.pose())
            active_pilot=target.action in ("fly","explore")
            last="none"
            next_pilot=.325 if flight else 0.
            next_review=.5
            while not target.finished:
                if rec.cancelled():
                    rec.meta["aborted"]=True
                    target.finish(False,"사용자가 실험을 중단했습니다.")
                    break
                if target.vertical:
                    # Respect the requested axis throughout the maneuver. The altitude
                    # servo receives the same DNg02 readout as during free flight.
                    pattern=maneuver(target,None)
                    if pattern!=last:
                        rec.decision(step,"controller",pattern,pilot_state(target,body,last))
                        last=pattern
                elif active_pilot:
                    if target.elapsed+1.e-8>=next_pilot and target.remaining>1.e-8:
                        state=pilot_state(target,body,last)
                        try:
                            last=pilot(goal,state,model)
                        except (ValueError,RuntimeError) as exc:
                            target.finish(False,f"모델의 경로 선택 실패 · {exc}")
                            break
                        rec.decision(step,"pilot",last,state)
                        next_pilot+=.60
                    pattern=maneuver(target,last)
                else:
                    if (target.kind=="mm" and target.elapsed>=next_review
                            and not target.settling and target.remaining>.15):
                        state=target.telemetry()
                        try:
                            decision=review(goal,state,model)
                        except (ValueError,RuntimeError) as exc:
                            target.finish(False,f"모델의 진행 판단 실패 · {exc}")
                            break
                        rec.decision(step,"review",decision,state)
                        if decision=="stop":
                            target.finish(False,"목표 도달 전 모델이 정지했습니다. "+step_text(target))
                            break
                        target.correction=24 if decision=="correct" else 0
                        next_review+=min(4.,max(.5,target.value/100.))
                    pattern=target.pattern()
                signal,hz,ticks,indices,inputs=circuit.advance(pattern)
                before=target.pose.copy()
                old_rot=target.rot
                pose=body.tick(signal,DT)
                sample=body.sample()
                circuit.feedback(sample)
                target.observe(pose)
                row=rec.add(step,target,pattern,signal,hz,ticks,indices,inputs,sample,
                            before,target.rot-old_rot)
                if flight:
                    check_flight(target,body,sample)
                else:
                    target.check_walk()
                if target.ticks%8==0 or target.finished or target.ticks==1:
                    emit("tick",**{k:row[k] for k in ("t_s","step","x_mm","y_mm","z_mm","yaw_deg","active","spikes")},
                         altitude_mm=row["altitude_mm"],
                         progress=min(1.,(completed+estimate(goal)*target.progress)/estimate_s),
                         message=step_text(target))
            rec.segment(step,target)
            if not target.success:
                success=False
                break
            completed+=estimate(goal)
        msg=target.message
        if len(goals)>1:
            msg=f"{sum(s['success'] for s in rec.segments)} / {len(goals)} 단계 완료 · "+msg
        if not success:
            msg="미완료 · "+msg
        emit("status",message="측정한 움직임과 뉴런 기록을 저장합니다.")
        rec.finish(success,msg)
    if rec.rows:
        analyze(folder)
        write_report(folder)
        try:
            from fly_story import write_story
            write_story(folder)
        except Exception as exc:
            # Keep a completed experiment and its scientific report available.
            msg+=f" · 발표 화면 생성 실패 ({exc})"
    emit("done",success=success,message=msg,folder=str(folder),aborted=rec.meta.get("aborted",False))
    return 0 if success else 1


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt",nargs="?")
    ap.add_argument("--seed",type=int,default=3)
    ap.add_argument("--model",choices=MODELS,default=DEFAULT_MODEL)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--preview",action="store_true")
    ap.add_argument("--expect-plan",help="Only start if the interpreted plan matches the preview JSON")
    ap.add_argument("--viewer",action="store_true")
    ap.add_argument("--no-frames",action="store_true")
    ap.add_argument("--silence-readout",action="store_true")
    args=ap.parse_args()
    if not 0<=args.seed<2**32:
        raise ValueError("시드 범위를 확인해 주세요.")
    folder=args.out or ROOT/"auto_runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prompt=args.prompt if args.prompt is not None else input("명령 > ")
    ensure_local_model()
    goals=plan(prompt,args.model)
    if args.expect_plan is not None and goals!=json.loads(args.expect_plan):
        raise ValueError("이전에 확인한 계획과 달라졌습니다. 계획을 다시 확인해 주세요.")
    emit("plan",goals=goals,estimate_s=round(sum(map(estimate,goals)),2),model=args.model)
    if args.preview:
        return 0
    folder.mkdir(exist_ok=False,parents=True)
    return execute(prompt,goals,args.model,folder,args.seed,args.viewer,not args.no_frames,args.silence_readout)


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        emit("error",message=str(exc) or type(exc).__name__)
        sys.exit(2)
