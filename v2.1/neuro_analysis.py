"""가상 뉴런 발화와 같은 구간 또는 직전 구간의 움직임 사이의 상관을 탐색한다."""
import csv
import json
from pathlib import Path

import numpy as np


STATES = ("straight", "left", "right", "stationary")
RAW_KEYS = ("r_speed", "r_turn")
WITHIN_KEYS = ("within_step_r_speed", "within_step_r_turn")
PREV_KEYS = ("prev_speed_r", "prev_turn_r")
R_KEYS = RAW_KEYS + WITHIN_KEYS + PREV_KEYS
MIN_STD = (.05, 1.)  # 선속도(mm/s), 각속도(°/s)
FIELDS = ("root_id", "cell_type", "role", "spikes", "active_bins", "mean_hz",
          *(s + "_hz" for s in STATES), *R_KEYS)


def _classify(motion, sections, dt):
    # 명령 구간 경계를 넘지 않게 앞뒤 50ms의 움직임만 평균한다.
    means = np.empty_like(motion)
    for section in sections:
        x = motion[section]
        if not len(x):
            continue
        # Keep the original half-bin edge weights without allocating an N×N matrix.
        radius = min(len(x)-1, int(.05 / dt + .5))
        weights = np.clip(.05 / dt + .5 - np.abs(np.arange(-radius, radius+1)), 0, 1)
        def smooth(values):
            return np.convolve(values, weights, mode="full")[radius:radius+len(x)]
        norm = smooth(np.ones(len(x)))
        means[section] = np.column_stack([smooth(v)/norm for v in x.T])
    speed, turn = means.T
    return np.select([turn >= 60, turn <= -60, np.abs(speed) < 1], [1, 2, 3], default=0)


def _correlations(counts, motion, sections, lag=0):
    """각 구간에서 짝을 이룬 발화[t]와 운동[t-lag]의 평균을 각각 빼고 피어슨 r을 계산한다."""
    x = np.zeros_like(counts, dtype=float)
    y = np.zeros_like(motion)
    pairs = 0
    for s in sections:
        if s.stop - s.start <= lag:
            continue
        actual = slice(s.start + lag, s.stop)
        firing, movement = counts[:, actual], motion[s.start:s.stop-lag]
        x[:, actual] = firing - firing.mean(axis=1, keepdims=True)
        y[actual] = movement - movement.mean(axis=0)
        pairs += len(movement)
    # 짝이 없는 첫 표본은 내적에 기여하지 않으며 표준편차의 분모에서도 제외한다.
    y_norm = np.linalg.norm(y, axis=0)
    usable = y_norm >= np.sqrt(max(1, pairs)) * np.asarray(MIN_STD)
    scale = np.outer(np.linalg.norm(x, axis=1), y_norm)
    dot = x @ y
    return np.divide(dot, scale, out=np.full_like(dot, np.nan),
                     where=usable & (scale > 1e-10)).clip(-1, 1)


def _score(row, keys):
    return max((abs(row[k]) for k in keys if row[k] is not None), default=-1)


def analyze(folder) -> list[dict]:
    """활성 뉴런별 CSV와 요약을 저장한다. 관찰 모드는 직전 운동과의 상관으로 정렬한다."""
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
    dt = float(run["step_ms"]) / 1000
    observe = run.get("mode") == "observe"
    with (folder / "timeline.csv").open(encoding="utf-8-sig", newline="") as f:
        timeline = list(csv.DictReader(f))
    if not timeline or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a nonempty timeline and positive step_ms")
    n = len(timeline)
    motion = np.array([(r["speed_mm_s"], r["turn_deg_s"]) for r in timeline], dtype=float)
    if not np.isfinite(motion).all():
        raise ValueError("Nonfinite kinematics")
    edges = [0] + [i for i in range(1, n) if timeline[i]["step"] != timeline[i-1]["step"]] + [n]
    sections = [slice(a, b) for a, b in zip(edges, edges[1:])]
    state = _classify(motion, sections, dt)
    seconds = np.bincount(state, minlength=4) * dt
    stationary = bool(np.all(state == 3))
    flight = run.get("mode") == "auto_flight"
    extra = ()
    if flight:
        height = np.array([float(row["altitude_mm"]) for row in timeline])
        vertical = np.diff(height, prepend=float(run["initial"]["z_mm"])-run["ground_z_mm"]) / dt
        with np.load(folder / "body.npz", allow_pickle=False) as data:
            contacts = data["ground_contacts"]
        phase = np.select([contacts > 0, vertical > 4, vertical < -4], [0, 1, 2], default=3)
        phase_names = ("contact_hz", "ascent_hz", "descent_hz", "level_hz")
        phase_seconds = np.bincount(phase, minlength=4) * dt
        extra = phase_names + ("r_altitude", "r_vertical_speed")

    with np.load(folder / "neural.npz", allow_pickle=False) as data:
        ids, labels = data["root_ids"], data["cell_types"]
        ticks, cells = data["spike_ticks"], data["spike_indices"]
        inputs, outputs = set(data["input_indices"]), set(data["readout_indices"])
        width = int(data["ticks_per_bin"].item())
    if (width <= 0 or cells.shape != ticks.shape or np.any(ticks < 1)
            or np.any(ticks > width * n) or np.any(cells < 0) or np.any(cells >= len(ids))):
        raise ValueError("Spike indices or ticks outside this recording")
    active = np.flatnonzero(np.bincount(cells))
    counts = np.zeros((len(active), n), dtype=np.int32)
    # 틱 번호는 1부터 시작하며 경계에 있는 틱은 앞 구간에 속한다.
    np.add.at(counts, (np.searchsorted(active, cells), (ticks-1) // width), 1)
    rows = []
    # 한 번에 복사하는 부동소수점 배열의 크기를 제한한다.
    for start in range(0, len(active), 2048):
        block = counts[start:start+2048]
        if stationary:
            corrs = np.full((len(block), len(R_KEYS)), np.nan)
        else:
            corrs = np.hstack((_correlations(block, motion, [slice(0, n)]),
                               _correlations(block, motion, sections),
                               _correlations(block, motion, sections, lag=1)))
        totals = [block[:, state == j].sum(axis=1) for j in range(4)]
        if flight:
            phase_totals = [block[:, phase == j].sum(axis=1) for j in range(4)]
            vertical_r = _correlations(block, np.column_stack((height, vertical)), sections)
        for i, vector in enumerate(block):
            cell = active[start + i]
            role = "+".join(name for name, group in (("input", inputs), ("readout", outputs))
                            if cell in group) or "other"
            spikes = int(vector.sum())
            row = dict(root_id=str(int(ids[cell])), cell_type=str(labels[cell]), role=role,
                       spikes=spikes, active_bins=int(np.count_nonzero(vector)), mean_hz=spikes/(n*dt))
            for j, s in enumerate(STATES):
                row[s + "_hz"] = float(totals[j][i] / seconds[j]) if seconds[j] else None
            for key, r in zip(R_KEYS, corrs[i]):
                row[key] = float(r) if np.isfinite(r) else None
            if flight:
                for j, key in enumerate(phase_names):
                    row[key] = float(phase_totals[j][i] / phase_seconds[j]) if phase_seconds[j] else None
                for key, r in zip(extra[-2:], vertical_r[i]):
                    row[key] = float(r) if np.isfinite(r) else None
            rows.append(row)
    csv_keys = PREV_KEYS if observe else RAW_KEYS
    rows.sort(key=lambda r: -_score(r, csv_keys))
    with (folder / "neuron_associations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + extra)
        writer.writeheader()
        writer.writerows(rows)
    _summary(folder, rows, seconds, n, dt, observe, stationary)
    if flight:
        with (folder / "analysis.md").open("a", encoding="utf-8") as f:
            f.write("\n## 비행 구간별 발화율\n\n")
            f.write("  ·  ".join(f"{label} {sec:.3f}초" for label, sec in
                              zip(("지면 접촉", "상승", "하강", "고도 유지"), phase_seconds)))
            f.write("\n\n위의 직진·회전·정지는 수평 운동 기준이다. 별도로 지면 접촉이 있으면 접촉 구간, "
                    "공중에서 수직 속도가 ±4mm/s를 벗어나면 상승 또는 하강으로 나눴다. "
                    "CSV 끝의 네 발화율 열과 고도·수직 속도 상관계수 두 열에 기록했다.\n\n")
            f.write("| 출력 | 접촉 Hz | 상승 Hz | 하강 Hz | 고도 유지 Hz |\n|---|---:|---:|---:|---:|\n")
            by_id = {row["root_id"]:row for row in rows}
            for channel, root_id in run["readout"].items():
                rates = [by_id.get(root_id, {}).get(k, 0.) if t else None
                         for k, t in zip(phase_names, phase_seconds)]
                values = " | ".join("—" if r is None else f"{r:.2f}" for r in rates)
                f.write(f"| {channel} | {values} |\n")
    return rows


def _summary(folder, rows, seconds, n, dt, observe, stationary):
    labels = ("직진", "좌회전", "우회전", "정지")
    keys = PREV_KEYS if observe else WITHIN_KEYS
    if observe:
        title = "외부 보행 관찰 · 직전 움직임과 발화의 상관"
        pairing = (f"신경 입력에 동작이 반영되는 시점에 맞춰 현재 발화 수와 {dt*1000:g}ms 전의 운동을 짝지었다. "
                   "명령이 바뀌면 첫 표본은 이전 명령과 연결하지 않고 제외했다.")
        csv_order = "직전 운동과의 명령 내 상관계수(prev_speed_r, prev_turn_r)"
        col = "직전 "
    else:
        title = "같은 명령 안에서 움직임과 함께 변한 뉴런"
        pairing = "발화 수와 같은 시점의 운동을 짝지었다."
        csv_order = "명령별 평균을 빼기 전의 같은 시점 상관계수(r_speed, r_turn)"
        col = ""
    lines = [
        "# 가상 초파리의 운동과 발화",
        "",
        f"{n*dt:.3f}초 동안 {n:,}개 구간을 기록했고 모델 뉴런 {len(rows):,}개가 한 번 이상 발화했다.",
        "  ·  ".join(f"{label} {sec:.3f}초" for label, sec in zip(labels, seconds)),
        "",
        "각 명령 구간 안에서 앞뒤 50ms의 움직임을 평균했다. 각속도가 +60°/s 이상이면 좌회전, "
        "−60°/s 이하면 우회전으로 분류했다. 나머지 구간은 속력 1mm/s 미만이면 정지, 그 외에는 직진으로 분류했다. "
        "이 기준은 시뮬레이션 기록을 구분하기 위한 임시 기준이다.",
        "",
        f"## {title}",
        "",
        f"{pairing} 짝을 이룬 표본에서 각 명령 구간의 평균을 각각 빼고 피어슨 상관계수 r을 구했다. "
        f"표준편차가 선속도 {MIN_STD[0]:g}mm/s, 각속도 {MIN_STD[1]:g}°/s 미만인 지표는 각각 제외했다. "
        "입력과 출력에 직접 지정한 뉴런은 아래 순위에서 제외했다. "
        "발화가 5회 이상이고 발화가 관찰된 구간이 4개 이상인 뉴런 중 두 계수의 절댓값이 큰 순서다.",
        "",
    ]
    hits = sorted((r for r in rows if r["role"] == "other" and r["spikes"] >= 5
                   and r["active_bins"] >= 4 and _score(r, keys) >= 0),
                  key=lambda r: -_score(r, keys))[:8]
    if stationary:
        lines.append("모든 구간이 정지로 분류되어 운동 상관계수와 뉴런 순위를 생략했다.")
    elif hits:
        lines.extend([f"| FlyWire ID | 유형 | 발화 수 | {col}선속도 r | {col}각속도 r |",
                      "|---|---|---:|---:|---:|"])
        for row in hits:
            label = row["cell_type"].replace("|", r"\|") or "미분류"
            a, b = ("—" if row[k] is None else f"{row[k]:+.3f}" for k in keys)
            lines.append(f"| {row['root_id']} | {label} | {row['spikes']} | {a} | {b} |")
    else:
        lines.append("이 기록에서는 조건을 충족하고 상관계수도 계산할 수 있는 뉴런이 없었다.")
    lines.extend([
        "",
        f"전체 활성 뉴런은 [CSV](neuron_associations.csv)에 기록했다. 정렬 기준은 {csv_order} 중 큰 절댓값이다. "
        "관찰하지 않은 동작의 발화율과 계산할 수 없는 상관계수는 비워 두었다. "
        "스프레드시트에서는 긴 ID의 끝자리가 바뀌지 않도록 root_id를 텍스트로 가져온다.",
        "",
        "이 결과는 한 번의 가상 실험에 대한 탐색적 분석이다. 같은 입력과 시간적 의존성, 많은 뉴런을 동시에 "
        "비교한 효과가 남아 있다. 상관만으로 실제 초파리의 신경 활동이나 인과관계를 판단할 수 없다.",
    ])
    (folder / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(len(analyze(parser.parse_args().folder)), "active neurons")
