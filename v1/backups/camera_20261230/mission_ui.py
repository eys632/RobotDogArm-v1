import os, subprocess, sys, threading
from pathlib import Path
fontconfig = Path(__file__).resolve().with_name("fontconfig.conf")
if fontconfig.exists() and Path("/mnt/c/Windows/Fonts/malgun.ttf").exists():
    os.environ["FONTCONFIG_FILE"] = str(fontconfig)
import tkinter as tk
from tkinter import ttk, font
import prompt_stages as p
root = tk.Tk()
for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
    font.nametofont(name).configure(family="Malgun Gothic", size=15)
root.title("Robot Dog + Gripper | Simulation")
root.geometry("720x550" if os.name == "nt" else "900x560")
prompt = tk.StringVar()
fixture = tk.BooleanVar(value=False)
status = tk.StringVar(value="프롬프트를 입력하고 계획을 확인하세요.")
plan_text = tk.StringVar(value="계획 없음")
stage = None
verified = None
running = False
busy = False
process = None
closed = False
ttk.Label(root, text="고정 장면: 초록 큐브 · 파란 받침 · 고정 경로", font=("", 12, "bold")).pack(pady=(16, 4))
ttk.Label(root, text="정해진 문장 형식만 지원 · 실물 제어 없음\n초록 큐브를 집어 들어줘\n초록 큐브를 집어 고정 경로로 이동하고 들고 멈춰줘\n초록 큐브를 집어 파란 받침대에 놓아줘").pack()
entry = ttk.Entry(root, textvariable=prompt, width=70)
entry.pack(padx=20, pady=12, fill="x")
ttk.Checkbutton(root, text="정확한 예문 테스트 (LLM 아님)", variable=fixture, command=lambda: invalidate()).pack()
ttk.Label(root, textvariable=plan_text, font=("", 11, "bold")).pack(pady=10)
buttons = ttk.Frame(root)
buttons.pack()
preview_button = ttk.Button(buttons, text="계획 확인", command=lambda: preview())
preview_button.pack(side="left", padx=8)
run_button = ttk.Button(buttons, text="시뮬레이션 실행", state="disabled", command=lambda: execute())
run_button.pack(side="left", padx=8)
ttk.Label(root, textvariable=status, wraplength=560).pack(padx=20, pady=18)
ttk.Label(root, text="알려진 위치와 경로를 사용한 실험 · 인식 및 일반화 미검증").pack()
def invalidate(*_):
    global stage, verified
    stage = verified = None
    run_button.config(state="disabled")
    plan_text.set("계획 없음")
prompt.trace_add("write", invalidate)
def preview():
    global busy
    if busy:
        return
    req, mode = prompt.get().strip(), fixture.get()
    invalidate()
    if not req or len(req) > 500:
        status.set("1~500자의 프롬프트를 입력하세요.")
        return
    if p.request_stage(req) is None:
        status.set("지원 문장 형식 밖의 요청입니다.")
        return
    busy = True
    preview_button.config(state="disabled")
    status.set("계획 생성 중...")
    def worker():
        try:
            plan = {"steps": p.FIXTURES.get(req, [])} if mode else p.base.model_plan(req, "qwen2.5:7b")
            result = p.validate_for_request(req, plan)
            message = "" if result else "지원하지 않는 요청입니다."
        except Exception as exc:
            plan, result, message = None, None, str(exc)
        if not closed:
            root.after(0, lambda: finish_preview(req, mode, plan, result, message))
    threading.Thread(target=worker, daemon=True).start()
def finish_preview(req, mode, plan, result, message):
    global busy, stage, verified
    busy = False
    preview_button.config(state="normal")
    if req != prompt.get().strip() or mode != fixture.get():
        status.set("입력이 변경되어 계획을 폐기했습니다.")
        return
    if not result:
        status.set("계획 불가: " + message)
        return
    stage, verified = result, (req, mode)
    plan_text.set("계획: " + " → ".join(plan["steps"]))
    status.set("모델은 조건을 놓칠 수 있습니다. 계획과 고정 장면을 확인하세요.")
    run_button.config(state="normal")
def execute():
    global busy, running
    if busy or not stage or verified != (prompt.get().strip(), fixture.get()):
        invalidate()
        return
    chosen = stage
    running = True
    busy = True
    preview_button.config(state="disabled")
    run_button.config(state="disabled")
    status.set("시뮬레이션 실행 중...")
    def worker():
        global process
        try:
            env = os.environ.copy()
            env.pop("PICK_OFFSET", None)
            env["LIBGL_ALWAYS_SOFTWARE"] = "1"
            if closed:
                return
            if os.name == "nt":
                linux_root = subprocess.run(["wsl.exe", "-d", "Ubuntu-22.04", "--", "wslpath", "-u", p.ROOT.as_posix()], capture_output=True, text=True, check=True).stdout.strip()
                cmd = ["wsl.exe", "-d", "Ubuntu-22.04", "--cd", linux_root, "--", "/usr/bin/env", "-u", "PICK_OFFSET", "LIBGL_ALWAYS_SOFTWARE=1", "/home/user/go2-venv/bin/python", "stage_mission.py", "--stage", chosen, "--gui"]
            else:
                cmd = [sys.executable, str(p.ROOT / "stage_mission.py"), "--stage", chosen, "--gui"]
            process = subprocess.Popen(cmd, cwd=p.ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            output, _ = process.communicate()
            lines = output.strip().splitlines()
            summary = next((x for x in reversed(lines) if x.startswith("STAGE ")), "")
            guard = next((x for x in reversed(lines) if x.startswith("GUARD:")), "")
            detail = "\n".join(x for x in (summary, guard) if x) or "\n".join(lines[-2:])
            message = ("완료" if process.returncode == 0 else "실패 또는 중단") + "\n" + detail
        except Exception as exc:
            message = "실행 오류: " + str(exc)
        if not closed:
            root.after(0, lambda: finish_run(message))
    threading.Thread(target=worker, daemon=True).start()
def finish_run(message):
    global busy, process, running
    busy, process, running = False, None, False
    invalidate()
    preview_button.config(state="normal")
    status.set(message)
def on_close():
    global closed
    if running:
        status.set("시뮬레이션이 끝나거나 시뮬레이션 창을 닫은 뒤 종료하세요.")
        return
    closed = True
    if process and process.poll() is None:
        process.terminate()
    root.destroy()
root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()

