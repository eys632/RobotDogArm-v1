"""Windows launcher for the local, closed-loop virtual fly simulator."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import webbrowser

from neuro_llm import MODELS

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "auto_runs"
PRESETS = (
    ("1 m 전진", "앞으로 1미터 전진해봐"),
    ("자유 비행", "자유롭게 날아봐"),
    ("전진과 회전", "2cm 전진하고 왼쪽으로 90도 돌고 앞으로 5mm 가줘"),
    ("주변 탐색", "주위를 돌아다녀"),
    ("수직 이륙", "수직으로 날아올라봐"),
)
ACTION = {"forward": "전진", "left": "좌회전", "right": "우회전", "stop": "정지",
          "fly": "비행", "explore": "탐색"}
UNIT = {"mm": " mm", "deg": "°", "s": "초"}
PAPER, INK, MUTED = "#f1f5f7", "#173244", "#54697b"
TEAL, PALE, LINE, RED = "#006c65", "#e2f3ef", "#d9e4ea", "#b22e37"
FONT = "Malgun Gothic"


def goal_text(goal):
    action, unit = goal["action"], goal["unit"]
    if goal.get("mode")=="vertical":
        return f"수직 이륙·제자리 체공 {float(goal['value']):g}초 → 착륙"
    return f"{ACTION[action]} {float(goal['value']):,g}{UNIT[unit]}"


def read_runner(args, messages):
    """Only the Tk thread mutates the UI. Do not dispatch the prompt through a shell."""
    code = 1
    try:
        with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
            for raw in child.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    msg = None
                if isinstance(msg, dict) and "event" in msg:
                    messages.put(msg)
                else:
                    messages.put({"event": "log", "message": line[-280:]})
            code = child.wait()
    except OSError as exc:
        messages.put({"event": "error", "message": str(exc)})
    finally:
        messages.put({"event": "_exit", "code": code})


def label(parent, text="", *, size=10, bold=False, color=INK, **options):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color, anchor="w",
                    font=(FONT, size, "bold" if bold else "normal"), **options)


def button(parent, text, command, *, bg=PAPER, fg=INK, small=False):
    return tk.Button(parent, text=text, command=command, cursor="hand2", relief="flat",
                     bd=0, padx=12, pady=5 if small else 8, bg=bg, fg=fg,
                     activebackground="#00514c" if bg == TEAL else "#d6e7ee",
                     activeforeground=fg, disabledforeground="#8a98a1",
                     font=(FONT, 9 if small else 10, "normal" if small else "bold"))


def card(root, row):
    panel = tk.Frame(root, bg="white", padx=18, pady=12, highlightthickness=1,
                     highlightbackground=LINE)
    panel.grid(row=row, column=0, sticky="nsew", pady=(0, 10))
    panel.columnconfigure(0, weight=1)
    return panel


class App:
    def __init__(self, root, prompt=None):
        self.root = root
        self.messages = queue.Queue()
        self.busy = self.cancelling = self.previewing = False
        self.folder = None
        self.reviewed = None
        self.goals = []
        self.points = []
        self.last_report = max(RUNS.glob("*/report.html"), key=lambda f: f.stat().st_mtime,
                               default=None)
        self.last_folder = self.last_report.parent if self.last_report else None
        self.story_folder = (self.last_folder if self.last_folder and
                             (self.last_folder / "story.html").is_file() else None)
        self.prompt = tk.StringVar(value=PRESETS[0][1] if prompt is None else prompt)
        self.viewer = tk.BooleanVar(value=True)
        root.title("가상 초파리  ·  자율 행동 실험")
        root.configure(bg=PAPER)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        main = tk.Frame(root, bg=PAPER, padx=17, pady=12)
        main.grid(sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)

        head = tk.Frame(main, bg=PAPER)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        label(head, "초파리 자율 행동 실험", size=17, bold=True).pack(side="left")
        self.badge = label(head, "대기 중", color=TEAL, bold=True, padx=14, pady=5)
        self.badge.configure(bg=PALE)
        self.badge.pack(side="left", padx=(12, 8))
        self.presentation = button(head, "발표 보기", self.open_presentation, bg=TEAL, fg="white")
        self.presentation.pack(side="right")
        self.presentation_source = label(head, color=MUTED, size=9)
        self.presentation_source.pack(side="right", padx=(0, 10))

        box = card(main, 1)
        row = tk.Frame(box, bg="white")
        row.grid(row=0, column=0, sticky="ew")
        label(row, "행동 목표", bold=True, size=11).pack(side="left")
        self.presets = []
        for title, prompt in PRESETS:
            chip = button(row, title, lambda s=prompt: self.fill(s), small=True)
            chip.pack(side="left", padx=(9, 0))
            self.presets.append(chip)
        self.entry = tk.Entry(box, width=1, textvariable=self.prompt, font=(FONT, 12),
                              relief="flat", fg=INK, insertbackground=INK,
                              highlightthickness=1, highlightcolor=TEAL,
                              highlightbackground=LINE, disabledbackground=PAPER)
        self.entry.grid(row=1, column=0, sticky="ew", pady=(9, 4), ipady=8)
        label(box, "보행 거리와 회전 각도를 지정할 수 있습니다. 비행은 한 번에 단독으로 요청하세요.",
              color=MUTED, size=9).grid(row=2, column=0, sticky="w")
        commands = tk.Frame(box, bg="white")
        commands.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self.model = ttk.Combobox(commands, width=14, state="readonly", values=MODELS,
                                  font=(FONT, 10))
        self.model.current(0)
        self.model.pack(side="left", ipady=3)
        self.show = tk.Checkbutton(commands, text="3D 창 표시", variable=self.viewer, bg="white",
                                   activebackground="white", fg=INK, font=(FONT, 10))
        self.show.pack(side="left", padx=10)
        self.start = button(commands, "실험 시작", self.launch, bg=TEAL, fg="white")
        self.preview = button(commands, "계획 확인", lambda: self.launch(preview=True))
        self.stop = button(commands, "중단", self.cancel, bg="#fff0ed", fg=RED)
        for item in (self.start, self.preview, self.stop):
            item.pack(side="right", padx=(6, 0))

        panel = card(main, 2)
        panel.rowconfigure(5, weight=1)
        summary = tk.Frame(panel, bg="white")
        summary.grid(row=0, column=0, sticky="ew")
        self.step = label(summary, "실험 계획", size=11, bold=True)
        self.step.pack(side="left")
        self.percent = label(summary, "0%", color=TEAL, bold=True)
        self.percent.pack(side="right")
        self.plan = label(panel, "명령을 입력하고 계획을 확인하거나 바로 시작하세요.",
                          color=MUTED, justify="left", wraplength=670, width=1)
        self.plan.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        self.bar = tk.Canvas(panel, height=6, width=1, bg=LINE, highlightthickness=0)
        self.bar.grid(row=2, column=0, sticky="ew")
        self.bar.bind("<Configure>", lambda _: self.progress(self.fraction))
        self.fraction = 0.
        metrics = tk.Frame(panel, bg="white")
        metrics.grid(row=3, column=0, sticky="ew", pady=(10, 6))
        self.values = []
        for i, title in enumerate(("가상 시간", "높이 Z", "방향", "활성 뉴런", "발화 수")):
            metrics.columnconfigure(i, weight=1, uniform="metric")
            header = label(metrics, title, size=9, color=MUTED)
            header.grid(row=0, column=i, sticky="ew")
            if i == 1:
                self.height_label = header
            val = label(metrics, "—", size=12, bold=True, width=1)
            val.grid(row=1, column=i, sticky="ew")
            self.values.append(val)
        self.position = label(panel, "이동 경로  ·  위에서 본 모습", size=9, color=MUTED)
        self.position.grid(row=4, column=0, sticky="w")
        self.plot = tk.Canvas(panel, bg="#f6fafb", height=108, width=1, highlightthickness=0)
        self.plot.grid(row=5, column=0, sticky="nsew", pady=(4, 9))
        self.plot.bind("<Configure>", self.resize)
        self.status = label(panel, "1 m 보행은 계산에 몇 분이 걸릴 수 있습니다.", width=1,
                            wraplength=670, justify="left", color=TEAL, bold=True)
        self.status.grid(row=6, column=0, sticky="ew")
        bottom = tk.Frame(main, bg=PAPER)
        bottom.grid(row=3, column=0, sticky="ew")
        label(bottom, "신경 활동과 움직임은 시뮬레이션 결과입니다.", color=MUTED, size=9).pack(side="left")
        self.report = button(bottom, "최근 보고서", self.open_report, bg=PALE, fg=TEAL)
        self.report.pack(side="right", padx=(8, 0))
        self.files = button(bottom, "데이터 폴더", self.open_files, bg="white")
        self.files.pack(side="right")
        self.set_busy(False)
        self.entry.focus_set()
        self.entry.icursor(tk.END)
        self.prompt.trace_add("write", self.invalidate)
        self.model.bind("<<ComboboxSelected>>", self.invalidate)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.update_idletasks()
        # Reserve room for the longer Korean labels shown while a run is in progress.
        min_width = max(730, root.winfo_reqwidth() + self.presentation.winfo_reqwidth())
        available_height = root.winfo_screenheight() - 90
        root.minsize(min_width, max(570, min(root.winfo_reqheight()-60, available_height)))
        height = max(615, min(root.winfo_reqheight()+40, available_height))
        root.geometry(f"{max(870, min_width)}x{height}")
        self.timer = root.after(80, self.poll)

    def set_busy(self, busy):
        self.busy = busy
        available = "disabled" if busy else "normal"
        for widget in [self.start, self.preview, self.show, self.entry, *self.presets]:
            widget.configure(state=available)
        self.model.configure(state="disabled" if busy else "readonly")
        self.stop.configure(state="normal" if busy and not self.previewing else "disabled")
        self.report.configure(state=available if self.last_report else "disabled")
        self.files.configure(state=available if self.last_folder else "disabled")
        self.start.configure(bg=PALE if busy else TEAL)
        self.presentation_path()

    def presentation_path(self):
        """Keep the public demo available while the simulator is writing a new run."""
        path, source, color = ROOT / "fly_showcase.html", "데모", MUTED
        if not self.busy and self.story_folder is not None:
            story = self.story_folder / "story.html"
            if story.is_file():
                path, source, color = story, "최근 실험", TEAL
            elif not self.story_folder.is_dir():
                source, color = "저장 폴더 없음 · 데모", RED
            else:
                source, color = "실험 파일 없음 · 데모", RED
        if not path.is_file():
            self.presentation_source.configure(text="발표 파일 없음", fg=RED)
            return None
        self.presentation_source.configure(text=source, fg=color)
        return path

    def open_presentation(self):
        path = self.presentation_path()
        if path is None:
            return
        try:
            if webbrowser.open(path.as_uri()):
                return
        except (webbrowser.Error, OSError):
            pass
        self.presentation_source.configure(text="브라우저 열기 실패", fg=RED)

    def open_report(self):
        if self.last_report and self.last_report.is_file():
            webbrowser.open(self.last_report.as_uri())
        else:
            self.status.configure(text="보고서 파일을 찾을 수 없습니다.", fg=RED)

    def open_files(self):
        if self.last_folder and self.last_folder.is_dir():
            os.startfile(str(self.last_folder))
        else:
            self.status.configure(text="저장 폴더를 찾을 수 없습니다.", fg=RED)

    def fill(self, prompt):
        self.prompt.set(prompt)
        self.entry.focus_set()
        self.entry.icursor(tk.END)

    def invalidate(self, *_):
        if self.busy:
            return
        if self.reviewed and self.reviewed[0] == (self.prompt.get().strip(), self.model.get()):
            return
        self.reviewed = None
        if not self.goals:
            return
        self.reset()
        self.badge.configure(text="대기 중", fg=TEAL, bg=PALE)
        self.status.configure(text="새 목표를 확인한 뒤 실험을 시작하세요.", fg=TEAL)

    def reset(self):
        self.goals = []
        self.points = []
        self.progress(0)
        self.step.configure(text="실험 계획")
        self.plan.configure(text="명령을 입력하고 계획을 확인하거나 바로 시작하세요.")
        self.position.configure(text="이동 경로  ·  위에서 본 모습")
        self.height_label.configure(text="높이 Z")
        for metric in self.values:
            metric.configure(text="—")
        self.draw()

    def resize(self, event):
        self.status.configure(wraplength=max(250, event.width - 10))
        self.plan.configure(wraplength=max(250, event.width - 10))
        self.draw()

    def progress(self, value):
        self.fraction = min(1., max(0., value))
        self.bar.delete("all")
        self.bar.create_rectangle(0, 0, self.bar.winfo_width()*self.fraction, 6, fill=TEAL, outline="")
        self.percent.configure(text=f"{int(self.fraction*100)}%")

    def draw(self):
        canvas = self.plot
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 48 or h < 32:
            return
        for x in range(20, w, 30):
            canvas.create_line(x, 0, x, h, fill="#eaf1f4")
        for y in range(15, h, 30):
            canvas.create_line(0, y, w, y, fill="#eaf1f4")
        if not self.points:
            canvas.create_text(w/2, h/2, text="시뮬레이션을 시작하면 움직임이 표시됩니다.",
                               fill=MUTED, font=(FONT, 10))
            return
        xs, ys = zip(*self.points)
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        sx = (w-36) / max(1., xmax-xmin)
        sy = (h-28) / max(1., ymax-ymin)
        if not self.airborne:
            sx = sy = min(sx, sy)
        points = [(w/2 + (x-(xmax+xmin)/2)*sx, h/2 - (y-(ymax+ymin)/2)*sy)
                  for x, y in self.points]
        if len(points) > 1:
            canvas.create_line(points, fill=TEAL, width=2, joinstyle="round")
        for (x, y), radius, color in ((points[0], 4, MUTED), (points[-1], 6, TEAL)):
            canvas.create_oval(x-radius, y-radius, x+radius, y+radius, fill=color, outline="white")

    def launch(self, preview=False):
        if self.busy:
            return
        prompt = self.prompt.get().strip()
        if not prompt:
            self.status.configure(text="초파리에게 시킬 행동을 입력하세요.", fg=RED)
            self.entry.focus_set()
            return
        self.reset()
        self.previewing, self.airborne, self.cancelling = preview, False, False
        self.finished = None
        self.error = self.last_log = ""
        self.started = time.monotonic()
        self.folder = RUNS / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.request = (prompt, self.model.get())
        args = [sys.executable, "-X", "utf8", "-u", str(ROOT / "run_auto.py"),
                "--model", self.model.get(), "--out", str(self.folder)]
        if preview:
            args.append("--preview")
        else:
            if self.viewer.get():
                args.append("--viewer")
            if self.reviewed and self.reviewed[0] == self.request:
                args.extend(["--expect-plan", self.reviewed[1]])
        args.extend(["--", prompt])
        self.set_busy(True)
        self.badge.configure(text="명령 해석 중", fg=TEAL, bg=PALE)
        self.plan.configure(text="로컬 언어 모델이 행동 목표를 해석하고 있습니다.")
        self.status.configure(text="모델을 처음 불러올 때는 잠시 걸립니다.", fg=TEAL)
        threading.Thread(target=read_runner, args=(args, self.messages), daemon=True).start()

    def cancel(self):
        if not self.busy or self.cancelling or self.previewing:
            return
        self.cancelling = True
        self.stop.configure(state="disabled")
        self.badge.configure(text="중단 요청")
        self.status.configure(text="실험이 다음 확인 지점에서 멈출 때까지 잠시 기다려 주세요.")

    def signal_cancel(self):
        if not self.folder.is_dir():
            return
        try:
            flag = self.folder / "cancel.flag"
            if not flag.exists():
                flag.touch(exist_ok=False)
        except OSError as exc:
            self.status.configure(text=f"중단 요청을 전달할 수 없습니다. {exc}", fg=RED)
            self.cancelling = False
            self.stop.configure(state="normal")

    def handle_tick(self, event):
        step = int(event["step"])
        t, x, y, z, yaw = (float(event[k]) for k in ("t_s", "x_mm", "y_mm", "z_mm", "yaw_deg"))
        if self.airborne and event.get("altitude_mm") is not None:
            z = float(event["altitude_mm"])
            self.height_label.configure(text="고도")
        if not all(map(math.isfinite, (t, x, y, z, yaw))):
            return
        if 1 <= step <= len(self.goals):
            self.step.configure(text=f"{step} / {len(self.goals)} 단계   ·   {goal_text(self.goals[step-1])}")
        values = (f"{t:.2f} s", f"{z:.2f} mm", f"{yaw:+.1f}°",
                  f"{int(event['active']):,}", f"{int(event['spikes']):,}")
        for metric, value in zip(self.values, values):
            metric.configure(text=value)
        self.position.configure(text=("시간에 따른 " + self.height_label["text"] if self.airborne else "위에서 본 이동 경로") +
                                f"     X {x:+.2f} mm     Y {y:+.2f} mm")
        self.points.append((t, z) if self.airborne else (x, y))
        if len(self.points) > 1500:
            self.points = self.points[::2]
        self.progress(float(event["progress"]))
        if self.cancelling:
            return
        self.badge.configure(text="실험 중")
        message = event.get("message") or "신경 활동과 위치를 기록하고 있습니다."
        elapsed = time.monotonic()-self.started
        if .02 < self.fraction < .98 and elapsed > 20:
            remaining = int(elapsed*(1-self.fraction)/self.fraction)
            message += f"   ·   약 {remaining//60}분 {remaining%60}초 남음"
        self.status.configure(text=message, fg=TEAL)

    def finish(self, code):
        report = self.folder / "report.html"
        if not self.previewing and report.is_file():
            self.last_report, self.last_folder = report, self.folder
        self.story_folder = None
        if not self.previewing and (self.finished or report.is_file() or (self.folder / "story.html").is_file()):
            self.story_folder = self.folder
        self.set_busy(False)
        success = (code == 0 and not self.error and (not self.previewing or bool(self.goals)) and
                   (self.finished or {}).get("success", self.previewing or report.is_file()))
        detail = (self.finished or {}).get("message")
        if (self.cancelling or (self.finished or {}).get("aborted")) and not success:
            title = "중단됨"
            message = detail or "실험을 중단했습니다."
        elif success and self.previewing:
            self.reviewed = (self.request, json.dumps(self.goals, separators=(",", ":")))
            title, message = "계획 확인됨", "실험 시작을 누르면 확인한 계획과 일치할 때만 실행합니다."
        elif success:
            self.progress(1)
            title = "완료"
            message = detail or "실험을 마쳤습니다. 최근 보고서에서 기록을 확인하세요."
        else:
            title = "목표 미달성" if report.is_file() else "실행 중단"
            message = self.error or detail or self.last_log or "실험을 완료할 수 없습니다."
            if not self.goals:
                self.plan.configure(text="명령과 모델의 연결 상태를 확인하세요.")
        self.badge.configure(text=title, bg=PALE if success else "#fff0ed", fg=TEAL if success else RED)
        self.status.configure(text=message, fg=TEAL if success else RED)

    def poll(self):
        if self.cancelling and self.busy:
            self.signal_cancel()
        redraw = False
        for _ in range(300):
            try:
                item = self.messages.get_nowait()
            except queue.Empty:
                break
            kind, msg = item.get("event"), item.get("message", "")
            try:
                if kind == "plan":
                    self.goals = item["goals"]
                    self.airborne = any(g["action"] == "fly" for g in self.goals)
                    plan = "  →  ".join(map(goal_text, self.goals))
                    if item.get("estimate_s") is not None:
                        plan += f"    ·    예상 가상 시간 {float(item['estimate_s']):g}초"
                    self.plan.configure(text=plan)
                    if not self.cancelling:
                        self.badge.configure(text="계획 확인 중" if self.previewing else "실험 준비 중")
                        self.status.configure(text=msg or "신경망과 가상 초파리를 준비합니다.")
                elif kind == "status" and not self.cancelling:
                    self.status.configure(text=msg)
                elif kind == "tick":
                    self.handle_tick(item)
                    redraw = True
                elif kind == "error":
                    self.error = msg
                elif kind == "log":
                    self.last_log = msg
                elif kind == "done":
                    self.finished = item
                elif kind == "_exit":
                    self.finish(item["code"])
            except (ValueError, TypeError, KeyError, OverflowError):
                self.last_log = "실험에서 받은 기록의 형식을 확인하세요."
        if redraw:
            self.draw()
        self.timer = self.root.after(80, self.poll)

    def close(self):
        if self.busy:
            if self.previewing:
                self.status.configure(text="계획 확인을 마치면 창을 닫을 수 있습니다.")
            else:
                self.cancel()
            return
        self.root.after_cancel(self.timer)
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="창에 미리 입력할 행동 목표")
    args = parser.parse_args()
    window = tk.Tk()
    App(window, args.prompt)
    window.mainloop()
