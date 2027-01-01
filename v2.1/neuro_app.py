"""Local Windows launcher. Keep the physics and viewer in a child process."""
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk
import webbrowser
from neuro_llm import MODELS

ROOT = Path(__file__).resolve().parent
MODES = {"신경망으로 보행": "brain", "보행에 따른 발화 관찰": "observe", "운동 출력 차단 실험": "silenced"}
ACTIONS = {"forward":"전진", "left":"좌회전", "right":"우회전","stop":"정지"}
EXAMPLE = "앞으로 0.5초 걷고 왼쪽으로 0.5초 돌아. 오른쪽으로 0.5초 돌고 0.5초 멈춰."


class App:
    def __init__(self, root):
        self.root=root
        self.messages=queue.Queue()
        self.running=False
        self.last=None
        self.log=[]
        root.title("가상 초파리  ·  FlyWire × FlyGym")
        root.configure(bg="#f2f6f7")
        root.columnconfigure(0,weight=1)
        root.option_add("*Font","{Malgun Gothic} 11")
        frame=tk.Frame(root,bg="white",padx=25,pady=22)
        frame.grid(row=0,column=0,padx=14,pady=14,sticky="ew")
        frame.columnconfigure(0,weight=1)
        def label(row, text="",variable=None, *, fg="#183649",size=11,weight="normal"):
            tk.Label(frame,text=text,textvariable=variable,bg="white",fg=fg,anchor="w",
                     wraplength=740,justify="left",font=("Malgun Gothic",size,weight)).grid(
                         row=row,column=0,sticky="ew",pady=(6,3))
        label(0,"초파리의 행동과 신경 활동",size=18,weight="bold")
        label(1,"가상 실험   /   모형 뉴런 138,639개   /   25 ms 간격으로 기록",fg="#007369",size=10)
        self.prompt=tk.StringVar(value=EXAMPLE)
        label(2,"행동 명령",weight="bold")
        self.entry=ttk.Entry(frame,textvariable=self.prompt,width=74,font=("Malgun Gothic",12))
        self.entry.grid(row=3,column=0,sticky="ew",ipady=5)
        label(4,"전진, 좌회전, 우회전, 정지   ·   동작당 0.25~2초, 모두 합쳐 6초 이내",fg="#55687a",size=10)
        tools=tk.Frame(frame,bg="white")
        tools.grid(row=5,column=0,sticky="ew",pady=(12,0))
        self.mode=ttk.Combobox(tools,values=list(MODES),width=23,state="readonly")
        self.model=ttk.Combobox(tools,values=list(MODELS),width=16,state="readonly")
        for combo in (self.mode,self.model):
            combo.current(0)
            combo.pack(side="left",padx=(0,12))
        self.viewer=tk.BooleanVar(value=True)
        self.show=tk.Checkbutton(tools,variable=self.viewer,text="실험 중 3D 창 표시",bg="white")
        self.show.pack(side="left")
        self.detail=tk.StringVar()
        self.mode.bind("<<ComboboxSelected>>",self.change_mode)
        self.change_mode()
        label(6,variable=self.detail,fg="#55687a",size=10)
        commands=tk.Frame(frame,bg="white")
        commands.grid(row=7,column=0,sticky="ew",pady=(11,13))
        self.start=tk.Button(commands,text="실험 시작",bg="#006e65",activebackground="#075f58",
                            fg="white",activeforeground="white",padx=18,pady=6,relief="flat",command=self.run)
        self.start.pack(side="left",padx=(0,15))
        self.open=ttk.Button(commands,text="기록 재생",command=self.replay,state="disabled")
        self.open.pack(side="left",ipady=5,padx=(0,9))
        self.files=ttk.Button(commands,text="데이터 폴더",command=self.open_folder,state="disabled")
        self.files.pack(side="left",ipady=5)
        ttk.Button(commands,text="자율 보행·비행 열기",command=self.autonomous).pack(side="right",ipady=5)
        self.bar=ttk.Progressbar(frame,mode="determinate",maximum=1)
        self.bar.grid(row=8,column=0,sticky="ew")
        self.status=tk.StringVar(value="예문으로 바로 시작하거나 명령을 입력하세요.")
        label(9,variable=self.status,weight="bold")
        self.live=tk.StringVar(value="모델이 계산한 신경 활동입니다. 실제 생체 신호를 측정하지 않습니다.")
        label(10,variable=self.live,fg="#55687a",size=10)
        candidates=sorted((ROOT/"neuro_runs").glob("*/report.html"),key=lambda p:p.stat().st_mtime)
        if candidates:
            self.last=candidates[-1].parent
            self.open.config(state="normal")
            self.files.config(state="normal")
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.entry.focus_set()
        root.after(100,self.poll)

    def autonomous(self):
        args=[sys.executable,"-X","utf8",str(ROOT/"auto_app.py")]
        prompt=self.prompt.get().strip()
        if prompt and prompt!=EXAMPLE:
            args.append("--prompt="+prompt)
        subprocess.Popen(args,cwd=ROOT)

    def change_mode(self,event=None):
        self.detail.set({"brain":"신경망 출력이 다리 움직임을 결정합니다. 관절 변화는 다음 신경 입력에 반영됩니다.",
                         "observe":"다리를 먼저 움직이고 관절 변화가 가상 신경망에 주는 영향을 기록합니다.",
                         "silenced":"보행과 회전에 쓰는 네 뉴런의 출력을 차단한 상태로 같은 명령을 시험합니다."
                         }[MODES[self.mode.get()]])

    def replay(self):
        if self.last:
            webbrowser.open((self.last/"report.html").as_uri())

    def open_folder(self):
        if self.last:
            os.startfile(str(self.last))

    def close(self):
        if self.running:
            self.status.set("실험이 끝난 뒤 닫거나 3D 창을 닫아 중단하세요.")
        else:
            self.root.destroy()

    def run(self):
        prompt=self.prompt.get().strip()
        if self.running or not prompt:
            return
        self.running=True
        self.log=[]
        self.folder=ROOT/"neuro_runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cmd=[sys.executable,"-X","utf8","-u",str(ROOT/"run_neuro.py"),
             "--model",self.model.get(),"--mode",MODES[self.mode.get()],"--out",str(self.folder)]
        if self.viewer.get():
            cmd.append("--viewer")
        cmd.extend(["--",prompt])
        for widget in (self.start,self.mode,self.model,self.entry,self.show,self.files,self.open):
            widget.config(state="disabled")
        self.bar.configure(value=0,maximum=1)
        self.status.set("로컬 모델이 명령을 해석하고 있습니다.")
        self.live.set("신경망과 몸체를 계산하는 데 실제 동작 시간보다 오래 걸립니다.")
        def worker():
            try:
                with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,encoding="utf-8",errors="replace") as job:
                    for line in job.stdout:
                        self.messages.put(line.strip())
                    self.messages.put(job.wait())
            except OSError as exc:
                self.messages.put(str(exc))
                self.messages.put(1)
        threading.Thread(target=worker,daemon=True).start()

    def poll(self):
        while not self.messages.empty():
            line=self.messages.get_nowait()
            if type(line) is int:
                self.running=False
                for widget in (self.start,self.entry,self.show):
                    widget.config(state="normal")
                for combo in (self.mode,self.model):
                    combo.config(state="readonly")
                if line==0 and (self.folder/"report.html").is_file():
                    self.last=self.folder
                    self.bar.configure(value=self.bar["maximum"])
                    info=json.loads((self.folder/"run.json").read_text(encoding="utf-8"))
                    self.status.set(f"완료   ·   {info['active_neurons']:,}개 뉴런 발화   ·   총 {info['spike_count']:,}회")
                    self.live.set("기록 재생을 눌러 같은 시점의 초파리 영상과 신경 활동을 확인하세요.")
                else:
                    self.status.set("실험이 중단되었습니다. 기존 기록은 그대로 유지됩니다.")
                    self.live.set(self.log[-1][:240] if self.log else "실행 환경을 확인하세요.")
                if self.last:
                    self.files.config(state="normal")
                    self.open.config(state="normal")
            elif line:
                self.log.append(line)
                if line.startswith("Ollama ") and "[" in line:
                    steps=json.loads(line[line.index("["):])
                    self.bar.configure(maximum=sum(s["seconds"] for s in steps))
                    self.status.set("  →  ".join(ACTIONS[s["action"]]+f" {s['seconds']}초" for s in steps))
                elif " spikes | DNp09 " in line:
                    self.bar.configure(value=float(line.split()[0][:-1]))
                    self.live.set(line)
        self.root.after(100,self.poll)


if __name__=="__main__":
    root=tk.Tk()
    App(root)
    root.mainloop()
