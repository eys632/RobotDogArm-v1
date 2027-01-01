"""Offline, synchronized playback of a FlyGym run. No web server required."""
import base64
import csv
import json
import math
from pathlib import Path


ANNOTATIONS = (Path(__file__).resolve().parent / "neuro_data" /
               "Supplemental_file1_neuron_annotations.tsv")


def _anatomy(folder, n):
    """Preserve FlyWire IDs as decimal strings and the original representative coordinates."""
    path = folder / "neural.npz"
    if not path.is_file() or not ANNOTATIONS.is_file():
        return None
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        ids, labels = data["root_ids"], data["cell_types"]
        inputs, outputs = set(data["input_indices"]), set(data["readout_indices"])
        active, slot = np.unique(data["spike_indices"], return_inverse=True)
        bins = (data["spike_ticks"].astype(np.int64)-1) // int(data["ticks_per_bin"].item())
    if np.any(bins < 0) or np.any(bins >= n):
        raise ValueError("Spike timing does not match timeline.csv")
    positions = {}
    model_ids = set(map(int, ids))
    with ANNOTATIONS.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        ri, xi, zi = (header.index(k) for k in ("root_id", "pos_x", "pos_z"))
        for row in reader:
            if len(row) <= max(ri, xi, zi):
                continue
            try:
                root, x, z = int(row[ri]), float(row[xi]), float(row[zi])
            except ValueError:
                continue
            if root in model_ids and math.isfinite(x) and math.isfinite(z):
                positions.setdefault(root, (x, z))
    if not positions:
        return None
    coords = np.array(list(positions.values()))
    # A fixed background sample keeps the page small. No active cell is subsampled.
    bg = np.random.default_rng(0).choice(len(coords), min(len(coords), 12500), replace=False)
    cells = []
    for i in active:
        role = 2 if i in outputs else 1 if i in inputs else 0
        cells.append([str(ids[i]), str(labels[i]), role, *positions.get(int(ids[i]), (None, None))])
    events = [[] for _ in range(n+1)]
    codes, counts = np.unique(bins*len(active) + slot, return_counts=True)
    for code, count in zip(codes, counts):
        b, s = divmod(int(code), len(active))
        events[b+1].append([s, int(count)])
    return dict(bounds=[*coords.min(axis=0).tolist(), *coords.max(axis=0).tolist()],
                background=coords[bg].tolist(), cells=cells, events=events)


def write_report(folder):
    """Build a standalone report from run.json and end-of-bin timeline.csv rows."""
    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
    fields = "t_s x_mm y_mm yaw_deg speed_mm_s turn_deg_s left_hz right_hz spikes active drive_l drive_r"
    rows = []
    with (folder / "timeline.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            point = {key: float(row[key]) for key in fields.split()}
            if row.get("walk_l_hz") and row.get("walk_r_hz"):
                point.update(walk_l_hz=float(row["walk_l_hz"]), walk_r_hz=float(row["walk_r_hz"]))
            for key in ("z_mm", "altitude_mm", "wing_hz", "wing_l_rad", "wing_r_rad", "lift"):
                if row.get(key):
                    value = float(row[key])
                    if math.isfinite(value):
                        point[key] = value
            if row.get("pattern"):
                point["pattern"] = row["pattern"]
            point["step"] = int(row["step"])
            point["action"] = row["action"]
            if point["t_s"] <= (rows[-1]["t_s"] if rows else 0):
                raise ValueError("timeline.csv must contain increasing end times")
            rows.append(point)
    if not rows:
        raise ValueError("timeline.csv has no samples")
    # A long walk may have thousands of neural samples but only a few hundred
    # rendered instants. Keep one JPEG per available instant, in temporal order.
    requested = meta.get("frame_indices")
    if requested is None:
        requested = range(len(rows)+1)
    photos, indices = [], []
    frames = folder / "frames"
    if frames.is_dir():
        for i in sorted({k for k in requested if type(k) is int and 0 <= k <= len(rows)}):
            path = frames / f"{i:04}.jpg"
            if path.is_file():
                photos.append(base64.b64encode(path.read_bytes()).decode("ascii"))
                indices.append(i)
    meta["frame_indices"] = indices
    anatomy = _anatomy(folder, len(rows))
    # The HTML parser sees script end tags even inside JSON strings.
    data = json.dumps([meta, rows, photos or None, anatomy], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    output = folder / "report.html"
    output.write_text(_PAGE.replace("__RECORDING__", data), encoding="utf-8")
    return output


_PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>가상 초파리 · 신경 활동</title>
<style>
:root {--ink:#192d3e;--muted:#50647a;--line:#d8e2e8;--green:#007567;--blue:#255abe;--purple:#8147a8}
* {box-sizing:border-box}
body {margin:0;background:#f3f6f8;color:var(--ink);font:14px/1.5 "Segoe UI","Malgun Gothic",sans-serif;
      font-variant-numeric:tabular-nums;word-break:keep-all}
main {max-width:1250px;margin:auto;padding:16px 24px 32px}
header,.flex,.controls,.title,.stat {display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.title,.stat {justify-content:space-between}
h1,h2,p {margin:0}
h1 {font-size:clamp(21px,3.6vw,30px);letter-spacing:-1px}
h2 {font-size:17px;letter-spacing:-.4px}
small,.meta,footer {font-size:13px;color:var(--muted)}
.tag {color:#7a4c10;background:#fff2d7;padding:4px 10px;border-radius:6px;font-size:13px}
.meta {display:flex;gap:8px 22px;flex-wrap:wrap;overflow-wrap:anywhere;word-break:normal}
.instruction {margin:8px 0;padding-left:13px;border-left:3px solid var(--green);font-size:16px;
              overflow-wrap:anywhere;word-break:normal;white-space:pre-wrap}
.outcome {margin-top:10px;display:flex;align-items:baseline;gap:8px 16px;padding:8px 12px;
          color:#075746;border-radius:8px;background:#def3ee;overflow-wrap:anywhere;flex-wrap:wrap}
.outcome.bad {color:#923b1a;background:#fff0e7}
.outcome b {white-space:nowrap}
details {margin-top:14px;color:var(--muted)}
summary {font-weight:600;cursor:pointer}
#decisions {overflow:auto;max-height:230px}
#decisions td {white-space:normal;overflow-wrap:anywhere;text-align:left}
section,.panel {background:white;border:1px solid var(--line);border-radius:13px;padding:12px 16px;min-width:0}
section {margin-top:12px}
.controls {gap:8px}
button,select {background:#fff;border:1px solid #c7d4de;border-radius:7px;min-height:34px;
               padding:4px 10px;color:var(--ink);font:inherit;cursor:pointer}
button:hover,select:hover {border-color:var(--green);background:#f0faf8}
button:focus-visible,select:focus-visible,input:focus-visible {outline:3px solid #568de1;outline-offset:3px}
#play {min-width:88px;color:white;background:var(--green);border-color:var(--green);font-weight:600}
#seek {flex:1;min-width:115px;height:32px;cursor:pointer;accent-color:var(--green);margin:0}
#elapsed {font:600 14px/1.5 Consolas,monospace;min-width:132px;text-align:center}
#current {color:var(--green);font-weight:700;min-width:84px}
.sequence {display:flex;gap:3px;margin-top:8px;overflow:auto}
.sequence button {background:#eef3f6;color:#364f63;border-color:transparent;min-width:max-content;white-space:nowrap;
                  font-size:13px;font-weight:600;border-radius:5px}
.sequence button[aria-current=true],tr.selected {background:#d9f2ec;color:#00594e}
.sequence button[aria-current=true] {border-color:#7bbcb2}
.plots {display:grid;grid-template-columns: .91fr 1.25fr;gap:12px;margin-top:12px}
.panel {display:flex;flex-direction:column}
[hidden] {display:none!important}
#scene.single {grid-template-columns:1fr}
#photo {width:100%;height:auto;max-width:480px;max-height:300px;object-fit:contain;margin:auto;border-radius:8px}
#microscope {display:block;width:100%;height:auto;max-width:645px;align-self:center;cursor:crosshair}
#scene .title {margin-bottom:7px}
.legend {display:flex;flex-wrap:wrap;align-items:center;gap:5px 15px;font-size:13px;color:var(--muted)}
.legend b {font-size:14px;margin-right:4px}
#cell {font-size:13px;max-width:100%;min-width:0;margin-top:auto;padding:3px 7px}
.note {font-size:12px;color:var(--muted);margin-top:5px}
#meta span:nth-child(2) {font-weight:700;color:var(--green)}
.metrics {display:grid;grid-template-columns:repeat(3,1fr);gap:10px;padding:11px 0 0;border-top:1px solid var(--line)}
.metrics b {display:block;font-size:clamp(14px,1.4vw,18px)}
svg {display:block;width:100%;overflow:visible}
#map {margin:4px auto auto;max-width:517px}
svg text {font:13px "Segoe UI","Malgun Gothic",sans-serif;fill:var(--muted)}
.stat {font-weight:600;font-size:14px;gap:3px 8px}
.stat small {font-weight:400}
.chart {flex:1;padding:10px 0 0}
.chart svg {cursor:crosshair}
.chart span {color:var(--green)}
.chart em {color:var(--purple);font-style:normal}
.chart strong {font-weight:600}
.bottom {margin-top:6px;border-top:1px solid var(--line);padding-top:10px;font-size:13px;color:var(--muted)}
.tablewrap {overflow:auto}
table {border-collapse:collapse;width:100%;margin-top:12px;text-align:right;white-space:nowrap}
th,td {padding:9px 12px;border-top:1px solid #e5ebef}
th {color:var(--muted);font-size:13px;background:#f7f9fb}
td:first-child,th:first-child {text-align:left}
td button {color:var(--green);padding:0 3px;border:0;background:none;min-height:24px;font-weight:600}
footer {margin-top:16px;line-height:1.8}
@media (max-width:920px) {.plots {grid-template-columns:1fr} #seek {order:10;flex-basis:100%} #current {margin-left:auto}}
@media (max-width:620px) {main {padding:18px 10px} section,.panel {padding:14px 10px}
  #elapsed {text-align:left} .stat,.controls {font-size:13px} .metrics {gap:4px} svg text {font-size:16px}}
</style>
</head>
<body>
<main>
  <header>
    <div class="flex"><h1>가상 초파리 · 신경 활동</h1><span class="tag">모델 추정값 · 생체 측정 아님</span></div>
    <small id="engine">FlyGym &nbsp; / &nbsp; MuJoCo</small>
  </header>
  <div class="instruction" id="prompt"></div>
  <div class="meta" id="meta"></div>
  <div id="outcome" class="outcome" hidden><b id="state"></b><span id="result"></span></div>
  <section aria-label="재생 제어">
    <div class="controls">
      <button id="play">▶ 재생</button>
      <button id="prev" aria-label="이전 표본" title="이전 표본">◀</button>
      <button id="next" aria-label="다음 표본" title="다음 표본">▶</button>
      <select id="rate" aria-label="재생 배속">
        <option value=".1">0.1×</option><option value=".25" selected>0.25×</option>
        <option value=".5">0.5×</option><option value="1">1×</option>
        <option value="2">2×</option><option value="4">4×</option><option value="8">8×</option>
      </select>
      <input id="seek" type="range" min="0" step="1" aria-label="시뮬레이션 시간">
      <output id="elapsed"></output>
      <span id="current"></span>
    </div>
    <nav id="steps" class="sequence" aria-label="명령 구간 선택"></nav>
  </section>
  <div class="plots" id="scene" hidden>
    <article class="panel" id="bodyView" hidden>
      <div class="title"><h2>가상 초파리</h2><small>MuJoCo · <span id="photoTime"></span></small></div>
      <img id="photo" width="480" height="300" alt="선택한 시각의 초파리 물리 시뮬레이션">
      <small id="sparse" hidden>영상은 현재 시각까지 저장된 가장 최근 프레임입니다. 아래 수치는 선택 시각의 값입니다.</small>
      <div class="stat bottom"><span id="bodySpeed"></span><span id="bodyTurn"></span></div>
    </article>
    <article class="panel" id="brainView" hidden>
      <div class="title"><h2>뉴런별 발화 위치</h2><small id="firing"></small></div>
      <div class="legend">
        <span><b style="color:#15735f">●</b>기타 뉴런</span>
        <span><b style="color:#bd4b00">■</b>입력</span>
        <span><b style="color:#7737ba">◆</b>출력 DN</span>
        <span><b style="color:#899cac">·</b>배경 표본</span>
        <span id="walkRates"></span>
      </div>
      <canvas id="microscope" width="1120" height="420" role="img"
              aria-label="현재 구간의 모델 발화 위치. 아래 목록에서 뉴런을 선택할 수 있습니다."></canvas>
      <select id="cell" aria-label="현재 구간의 발화 뉴런과 FlyWire ID"></select>
      <p class="note">FlyWire v783 대표점의 X–Z 투영입니다. 축마다 배율이 다릅니다. 색은 모델의 발화를 표시합니다.</p>
    </article>
  </div>
  <div class="plots">
    <article class="panel">
      <div class="title"><h2>이동 경로</h2><small id="positionType">위에서 본 흉부 위치 · mm</small></div>
      <svg id="map" role="img" aria-label="초파리의 위치와 방향" viewBox="0 0 430 348"></svg>
      <div class="metrics">
        <div><small>X 위치</small><b id="x"></b></div>
        <div><small>Y 위치</small><b id="y"></b></div>
        <div><small>방향각</small><b id="yaw"></b></div>
      </div>
      <div class="metrics" id="wingMetrics" hidden>
        <div><small id="altitudeLabel">고도</small><b id="altitude"></b></div>
        <div><small>날갯짓 주파수</small><b id="wingHz"></b></div>
        <div><small>날개 각도 좌 / 우 (rad)</small><b id="wings"></b></div>
      </div>
      <small id="wingNote" class="note" hidden>날개 각도는 각 기록 시점의 표본입니다. 영상에서는 실제 날갯짓 주파수를 판독할 수 없습니다.</small>
      <div class="bottom">빈 원은 시작점, 화살표는 현재 방향입니다. 점선은 이후 경로입니다.</div>
    </article>
    <article class="panel">
      <div class="title"><h2>신경 활동과 움직임</h2><small>가로축 · 시간 (초)</small></div>
      <div id="charts"></div>
      <div class="stat bottom"><div>활성 뉴런 수 <b id="active"></b></div><div><span id="driveName">좌우 구동 신호</span> <b id="drive"></b></div></div>
      <small class="note" id="pattern"></small>
    </article>
  </div>
  <section>
    <div class="title"><h2>명령별 측정 결과</h2><small>명령을 선택하면 해당 구간으로 이동합니다.</small></div>
    <div class="tablewrap">
      <table><thead><tr>
        <th>명령</th><th id="verification" hidden>판정</th><th>시간 (초)</th><th>ΔX (mm)</th><th>ΔY (mm)</th><th>평면 변위 (mm)</th><th>방향 변화 (°)</th>
        <th id="dn1">DNp09 좌 / 우 (Hz)</th><th id="dn2">DNa02 좌 / 우 (Hz)</th><th>발화 수</th>
      </tr></thead><tbody id="summary"></tbody></table>
    </div>
    <details id="history" hidden>
      <summary id="historyLabel">제어 기록</summary>
      <div id="decisions">
        <table><thead><tr><th>시각 (초)</th><th>단계</th><th>구분</th><th>결정</th></tr></thead>
          <tbody id="historyRows"></tbody></table>
      </div>
    </details>
  </section>
  <footer>
    각 표본은 측정 구간의 끝 시각에 표시됩니다. 평면 변위는 구간의 시작점과 끝점 사이의 직선거리입니다.<br>
    좌우 발화율은 <span id="channel">DNa02</span> 모델 뉴런의 신경 활동을, 전체 발화 수는 해당 구간의 스파이크 합계를 나타냅니다.
    명령은 의도한 행동이며, 실제 시뮬레이션에서 이동한 방향과 다를 수 있습니다.<br>
    표의 발화율은 명령 구간 평균입니다. <span id="proxy">다리 감각 입력과 하행 뉴런에서 다리로 이어지는 변환은 가상 실험을 위해 설계했습니다.</span><br>
    연결 자료 · FlyWire FAFB v783 (Dorkenwald 등, Schlegel 등, CC BY-NC 4.0) · Shiu 등 모델 기반 시뮬레이션
  </footer>
</main>
<script type="application/json" id="recording">__RECORDING__</script>
<script>
(()=>{
'use strict';
const $ = id => document.getElementById(id);
const [run,samples,photos,brain] = JSON.parse($('recording').textContent);
const frames = [{...run.initial,t_s:0,step:0},...samples];
const last = samples.length, end = frames[last].t_s;
const flight = run.mode==='auto_flight';
const vertical = flight && run.goals?.[0]?.mode==='vertical';
if(flight && frames[0].z_mm!=null && run.ground_z_mm!=null){
  frames[0].altitude_mm=frames[0].z_mm-run.ground_z_mm;
}
const withGoals = run.segments.some(s=>s.goal || s.success!=null);
$('verification').hidden=!withGoals;
const channels = flight?['DNg02_d','DNg02_e']:['DNp09','DNa02'];
const heightKey = samples.every(r=>r.altitude_mm!=null)?'altitude_mm':'z_mm';
const heightLabel = heightKey==='altitude_mm'?'고도':'높이 Z';
const nameOf = action => ({forward:'전진',left:'좌회전',right:'우회전',stop:'정지',fly:vertical?'수직 이륙':'비행',explore:'탐색'})[action] || action;
const goalOf = s => {
  const g=s.goal;
  if(!g) return nameOf(s.action);
  return nameOf(g.action)+' '+Number(g.value).toLocaleString('ko-KR')+({mm:' mm',deg:'°',s:'초'}[g.unit] || '');
};
const integer = x => Number(x).toLocaleString('ko-KR');
const fixed = (x,n=2) => Number(x).toFixed(n);
const text = (id,v) => $(id).textContent=v;
text('prompt',run.prompt || '시뮬레이션 기록');
if(end>10) $('rate').value='2';
const modeName={brain:'DN 신호로 보행',silenced:'출력 차단',observe:'외부 보행 관찰',
                auto_walk:'자율 보행',auto_flight:'자율 비행'};
const modeLabel=(vertical?'수직 이륙과 제자리 체공':modeName[run.mode] || '기록 재생')+(run.silenced && run.mode!=='silenced'?' · 출력 차단':'');
for (const field of [run.model,modeLabel,'뉴런 '+integer(run.neuron_count)+'개', '기록 간격 '+Number(run.step_ms)+' ms',
                     '표본 '+integer(last)+'개', '시드 '+run.seed]) {
  const span=document.createElement('span'); span.textContent=field; $('meta').append(span);
}
if(run.success!=null || run.result_text || run.aborted || run.cancelled){
  const stopped=run.aborted||run.cancelled;
  $('outcome').hidden=false;
  $('outcome').classList.toggle('bad',!!stopped || run.success===false);
  text('state',stopped?'실험 중단':run.success===false?'목표 미달성':run.success?'목표 달성':'실험 결과');
  text('result',run.result_text || '');
}
if(run.decisions?.length){
  $('history').hidden=false;
  text('historyLabel','제어 기록 · '+integer(run.decisions.length)+'건');
  for(const d of run.decisions){
    const tr=$('historyRows').insertRow();
    for(const field of [fixed(d.t_s,3),d.step,d.kind,d.decision]){
      tr.insertCell().textContent=typeof field==='object'?JSON.stringify(field):field;
    }
  }
}
if(flight){
  text('engine','MuJoCo  /  비행 모델');
  text('positionType','위에서 본 위치 · mm');
  text('altitudeLabel',heightLabel);
  $('wingMetrics').hidden=false;
  $('wingNote').hidden=false;
  text('driveName',samples[0].lift==null?'전진 / 조향':'양력 / 전진 / 조향');
  text('channel',channels[1]);
  text('dn1',channels[0]+' 좌 / 우 (Hz)');
  text('dn2',channels[1]+' 좌 / 우 (Hz)');
  text('proxy','하행 뉴런을 날개 구동에 연결한 방식은 가상 실험을 위해 설계한 가설입니다.');
}
$('scene').hidden=!photos&&!brain;
$('scene').classList.toggle('single',!photos||!brain);
$('bodyView').hidden=!photos;
$('brainView').hidden=!brain;
// Each rendered instant is embedded once. Never display an image from the future.
const photoAt=new Int32Array(frames.length).fill(-1);
if(photos){
  let slot=-1;
  for(let i=0;i<=last;i++){
    if(run.frame_indices[slot+1]===i) slot++;
    photoAt[i]=slot;
  }
  $('sparse').hidden=photos.length===frames.length;
}
let shownPhoto=-2;

// The grey layer is static. Every colored point is indexed by an actual event in the current bin.
function raster(data) {
  const canvas=$('microscope'), menu=$('cell'), ctx=canvas.getContext('2d');
  const staticLayer=document.createElement('canvas');
  staticLayer.width=canvas.width; staticLayer.height=canvas.height;
  const bg=staticLayer.getContext('2d');
  const [xmin,zmin,xmax,zmax]=data.bounds;
  const x=a=>30+1060*(a-xmin)/(xmax-xmin || 1);
  const z=b=>28+364*(b-zmin)/(zmax-zmin || 1);
  bg.fillStyle='#7893aa59';
  for(const [a,b] of data.background) bg.fillRect(x(a)-1.6,z(b)-1.6,3.2,3.2);
  bg.fillStyle='#546b7e';bg.font='22px Segoe UI, sans-serif';
  bg.fillText('X →',1030,402);bg.fillText('Z ↓',6,34);
  const roles=['기타','입력','출력 DN'], colors=['#15735f','#bd4b00','#7737ba'];
  const points=data.cells.map(([id,label,r,a,b])=>({id,label:label||'미분류',r,
      x:a==null?null:x(a),y:b==null?null:z(b)}));
  let active=[];
  function paint(){
    ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(staticLayer,0,0);
    for(const [k] of active){
      const p=points[k];
      if(p.x==null) continue;
      ctx.beginPath();
      if(p.r===0) ctx.arc(p.x,p.y,5.5,0,Math.PI*2);
      else if(p.r===1) ctx.rect(p.x-7,p.y-7,14,14);
      else {
        ctx.moveTo(p.x,p.y-12);ctx.lineTo(p.x+12,p.y);ctx.lineTo(p.x,p.y+12);
        ctx.lineTo(p.x-12,p.y);ctx.closePath();
      }
      ctx.fillStyle=colors[p.r];ctx.fill();ctx.lineWidth=1.5;ctx.strokeStyle='white';ctx.stroke();
    }
    const selected=points[menu.value];
    if(selected && selected.x!=null){
      ctx.beginPath();ctx.arc(selected.x,selected.y,19,0,2*Math.PI);
      ctx.lineWidth=4;ctx.strokeStyle='#1b304a';ctx.stroke();
    }
  }
  menu.onchange=paint;
  canvas.onclick=ev=>{
    const box=canvas.getBoundingClientRect();
    const mx=(ev.clientX-box.left)*canvas.width/box.width, my=(ev.clientY-box.top)*canvas.height/box.height;
    let chosen='',best=25;
    for(const [k] of active){
      const p=points[k];if(p.x==null) continue;
      const d=Math.hypot(p.x-mx,p.y-my);
      if(d<=best){best=d;chosen=String(k);}
    }
    menu.value=chosen;paint();
  };
  return i=>{
    active=data.events[i].sort(([a],[b])=>points[a].r-points[b].r);
    const visible=active.filter(([k])=>points[k].x!=null).length;
    text('firing',i?'표시 '+integer(visible)+' / 발화 '+integer(active.length)+'개':'시작점');
    const old=menu.value;
    const options=document.createDocumentFragment();
    options.append(new Option(active.length?'점 또는 목록에서 뉴런 선택':(i?'이 구간에 발화 없음':'첫 표본부터 발화 확인 가능'),''));
    for(let j=active.length-1;j>=0;j--){
      const [k,count]=active[j], p=points[k];
      const title=roles[p.r]+' · '+p.label+' · '+p.id+' · '+count+'회'+(p.x==null?' · 좌표 없음':'');
      options.append(new Option(title,String(k),false,String(k)===old));
    }
    menu.replaceChildren(options);menu.disabled=!active.length;
    paint();
  };
}
const scatter=brain?raster(brain):null;
const line = (x1,y1,x2,y2,color='#e1e8ed') =>
  '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+color+'" />';
const label = (x,y,value,anchor='middle') =>
  '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+value+'</text>';
const path = (points,color,width=2,attributes='') =>
  '<polyline fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-linecap="round" stroke-linejoin="round" points="'+points+'" '+attributes+'/>';
const nice = n => {
  const base=10**Math.floor(Math.log10(n));
  return [1,2,5,10].find(v=>v*base>=n)*base;
};
const tick = n => String(+n.toPrecision(3));
const green='#007567', purple='#8147a8';
const xs=frames.map(v=>+v.x_mm), ys=frames.map(v=>+v.y_mm);
const xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=Math.min(...ys), ymax=Math.max(...ys);
const k=Math.min(326/Math.max(1,xmax-xmin),250/Math.max(1,ymax-ymin));
const cx=(xmin+xmax)/2, cy=(ymin+ymax)/2;
const X=x=>235+(x-cx)*k, Y=y=>164-(y-cy)*k;
const pts=frames.map(v=>X(v.x_mm)+','+Y(v.y_mm));
let map=label(42,16,'Y')+label(420,334,'X');
const interval=nice(51/k);
for(let i=Math.ceil((cx-181/k)/interval);i*interval<=cx+181/k;i++){
  const val=i*interval, x=X(val);
  map+=line(x,20,x,308)+label(x,333,tick(val));
}
for(let i=Math.ceil((cy-144/k)/interval);i*interval<=cy+144/k;i++){
  const val=i*interval, y=Y(val);
  map+=line(54,y,416,y)+label(45,y+4,tick(val),'end');
}
$('map').innerHTML=map+path(pts.join(' '),'#9eb3bf',2,'stroke-dasharray="4 5"')+
  path('',green,3,'id="trail"')+
  '<circle cx="'+X(xs[0])+'" cy="'+Y(ys[0])+'" r="5" stroke="'+green+'" stroke-width="2.5" fill="white"/>'+
  '<g id="arrow"><circle r="15" fill="#182e44" opacity=".10"/><path d="M14 0 L-9 -9 L-5 0 L-9 9 Z" fill="#172f48" stroke="#fff" stroke-width="1.6"/></g>';

const chartX=t=>54+484*t/end;
const specs=[
  [channels[1]+' L/R 발화율','Hz',['left_hz','right_hz'],green,1],
  ['전체 발화 수','회 / 구간',['spikes'],'#245cc3',0],
  [flight?'수평 속력':'이동 속도','mm/s',['speed_mm_s'],'#006b7e',2],
  ['회전 속도','°/s',['turn_deg_s'],'#b04b1a',1]
];
if(flight && samples.every(r=>r[heightKey]!=null)){
  specs.splice(2,0,[heightLabel,'mm',[heightKey],'#a95c07',2]);
}
const charts=specs.map(([title,unit,keys,color,digits])=>{
  const vals=samples.flatMap(r=>keys.map(key=>r[key]));
  const low=Math.min(0,...vals), high=Math.max(0,...vals);
  const span=high-low || 1, lo=low<0 ? low-.05*span : 0, hi=high+.05*span;
  const y=v=>64-52*(v-lo)/(hi-lo);
  let svg=line(54,12,538,12)+line(54,64,538,64)+line(54,y(0),538,y(0),'#bdcbd4')+
      label(46,17,tick(hi),'end')+label(46,67,tick(lo),'end');
  for(let j=0;j<=4;j++){
    const t=end*j/4;
    svg+=line(chartX(t),12,chartX(t),64)+label(chartX(t),82,tick(t));
  }
  for(const [i,v] of samples.entries()){
    if(i && samples[i-1].step!==v.step) {
      const x=chartX(samples[i-1].t_s); svg+=line(x,12,x,64,'#c0cfd8');
    }
  }
  keys.forEach((key,j)=>{
    const p=samples.map(v=>chartX(v.t_s)+','+y(v[key])).join(' ');
    svg+=path(p,j?purple:color,2,j?'stroke-dasharray="5 3"':'');
  });
  const box=document.createElement('div');box.className='chart';
  box.innerHTML='<div class="stat"><div>'+title+' <small>'+unit+'</small></div><strong></strong></div>'+
    '<svg viewBox="0 0 560 85" role="img" aria-label="'+title+'">'+svg+
    '<g class="cursor">'+line(0,6,0,67,'#182e44')+
    keys.map((_,j)=>'<circle r="3.8" fill="'+(j?purple:color)+'" stroke="white"/>').join('')+'</g></svg>';
  $('charts').append(box);
  const chart=box.querySelector('svg'), cursor=box.querySelector('.cursor'), value=box.querySelector('strong');
  chart.addEventListener('click',ev=>{
    const r=chart.getBoundingClientRect();
    seek(timeIndex(((ev.clientX-r.left)*560/r.width-54)*end/484));
  });
  return v=>{
    cursor.setAttribute('transform','translate('+chartX(v.t_s)+' 0)');
    cursor.querySelectorAll('circle').forEach((circle,j)=>{
      circle.style.display=v.t_s?'':'none'; if(v.t_s) circle.setAttribute('cy',y(v[keys[j]]));
    });
    if(!v.t_s){value.textContent='—';return;}
    if(keys.length===2) value.innerHTML='<span>왼쪽 '+fixed(v.left_hz,1)+'</span> · <em>오른쪽 '+fixed(v.right_hz,1)+'</em>';
    else value.textContent=digits?fixed(v[keys[0]],digits):integer(v[keys[0]]);
  };
});
const selectors=run.segments.map((s,i)=>{
  const button=document.createElement('button');
  button.textContent=(i+1)+'  '+goalOf(s);
  button.style.flex=Number(s.seconds)+' 1 0px';
  const jump=()=>seek(Math.max(0,frames.findIndex(r=>r.step===i+1)));
  button.onclick=jump;
  $('steps').append(button);
  const tr=$('summary').insertRow(), link=button.cloneNode(true);
  link.onclick=jump; tr.insertCell().append(link);
  if(withGoals){
    const cell=tr.insertCell();
    cell.textContent=s.success==null?'—':s.success?'달성':'미달성';
    if(s.result) cell.title=s.result;
  }
  for(const v of [s.seconds,s.dx_mm,s.dy_mm,Math.hypot(s.dx_mm,s.dy_mm),s.dyaw_deg]){
    tr.insertCell().textContent=fixed(v);
  }
  const block=samples.filter(r=>r.step===i+1);
  const total=k=>block.reduce((n,r)=>n+Number(r[k]),0);
  const avg=k=>block.length&&Number.isFinite(total(k))?fixed(total(k)/block.length,1):'—';
  tr.insertCell().textContent=avg('walk_l_hz')+' / '+avg('walk_r_hz');
  tr.insertCell().textContent=avg('left_hz')+' / '+avg('right_hz');
  tr.insertCell().textContent=integer(total('spikes'));
  return step=>{
    button.setAttribute('aria-current',String(step===i+1));
    tr.classList.toggle('selected',step===i+1);
  };
});
let index=0, handle=0, previous=0, t=0;
$('seek').max=last;
function draw(i){
  index=Math.max(0,Math.min(last,i));
  const v=frames[index];
  if(photos){
    const slot=photoAt[index];
    if(shownPhoto!==slot){
      $('photo').hidden=slot<0;
      if(slot>=0) $('photo').src='data:image/jpeg;base64,'+photos[slot];
      text('photoTime',slot<0?'첫 영상 대기':fixed(frames[run.frame_indices[slot]].t_s,3)+' s');
      shownPhoto=slot;
    }
    text('bodySpeed',(flight?'수평 속력 ':'속력 ')+(index?fixed(v.speed_mm_s)+' mm/s':'—'));
    text('bodyTurn','각속도 '+(index?fixed(v.turn_deg_s,1)+' °/s':'—'));
  }
  if(flight){
    text('altitude',v[heightKey]!=null?fixed(v[heightKey])+' mm':'—');
    text('wingHz',v.wing_hz!=null?fixed(v.wing_hz,1)+' Hz':'—');
    text('wings',v.wing_l_rad!=null && v.wing_r_rad!=null?
         fixed(v.wing_l_rad)+' / '+fixed(v.wing_r_rad):'—');
  }
  text('pattern',v.pattern?'신경 입력 패턴 · '+v.pattern:'');
  if(scatter){
    scatter(index);
    text('walkRates',v.walk_l_hz==null?'':channels[0]+' L/R '+fixed(v.walk_l_hz,0)+' / '+fixed(v.walk_r_hz,0)+' Hz');
  }
  $('seek').value=index;
  text('elapsed',fixed(v.t_s,3)+' / '+fixed(end,3)+' s');
  text('current',index?v.step+' · '+nameOf(v.action):'시작점');
  $('trail').setAttribute('points',pts.slice(0,index+1).join(' '));
  $('arrow').setAttribute('transform','translate('+X(v.x_mm)+' '+Y(v.y_mm)+') rotate('+(-v.yaw_deg)+')');
  text('x',fixed(v.x_mm)+' mm'); text('y',fixed(v.y_mm)+' mm'); text('yaw',fixed(v.yaw_deg,1)+'°');
  text('active',index?integer(v.active):'—');
  const lift=flight && v.lift!=null?fixed(v.lift)+' / ':'';
  text('drive',index?lift+fixed(v.drive_l)+' / '+fixed(v.drive_r):'—');
  selectors.forEach(f=>f(v.step));charts.forEach(f=>f(v));
}
function timeIndex(sec){
  // Use actual recording times, including partial bins on command boundaries.
  let l=0,h=last;
  while(l<h){const m=(l+h+1)>>1;if(frames[m].t_s<=sec) l=m; else h=m-1;}
  return l;
}
function pause(){
  cancelAnimationFrame(handle);handle=0;text('play','▶ 재생');
}
function seek(i){pause();draw(i);}
function advance(now){
  t+=(now-previous)*Number($('rate').value)/1000;previous=now;
  const i=timeIndex(t);if(i!==index) draw(i);
  if(i===last) pause();else handle=requestAnimationFrame(advance);
}
$('play').onclick=()=>{
  if(handle){pause();return;}
  if(index===last) draw(0);
  t=frames[index].t_s;previous=performance.now();text('play','Ⅱ 정지');handle=requestAnimationFrame(advance);
};
$('prev').onclick=()=>seek(index-1);
$('next').onclick=()=>seek(index+1);
$('seek').oninput=()=>seek(Number($('seek').value));
draw(1);
})();
</script>
</body>
</html>"""


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(write_report(parser.parse_args().folder))
