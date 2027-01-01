# 가상 초파리의 행동과 신경 활동

**거리·각도 지정, 자율 탐색과 비행**은 [자율 행동 창](open_autonomous.cmd)에서 실행한다. [실행법과 검증 결과](AUTONOMY.md)를 참고한다. 아래 시간 제한은 기존 관찰·보행 실험에만 적용된다.

이 실험은 **움직임에서 발화를 읽는 관찰**과 **신경망 입력으로 몸체를 움직이는 제어**를 구분한다. 뇌의 연결 구조는 공개 초파리 데이터에서 왔다. 발화와 막전위는 컴퓨터가 계산한 값이다. 실제 동물의 신호를 기록하거나 생체를 제어하는 기능은 없다.

[설치 안내](README.md) · [첫 실험 결과와 비교표](NEURO_RESULTS.md) · [오프라인 발표 데모](fly_showcase.html)

## 이 PC에서 시작하기

1. [open_neuro_lab.cmd](open_neuro_lab.cmd)를 열고 한국어 명령과 실험 방식을 고른다.
2. 예문은 “앞으로 0.5초 걷고 왼쪽으로 0.5초 돌아. 오른쪽으로 0.5초 돌고 0.5초 멈춰.”다. 동작당 0.25~2초를 0.25초 단위로 지정한다. 시간 생략 시 기본 0.5초, 한 번에 최대 8개 동작, 총 6초다. 방향은 몸체 기준이며 지정 각도, 비행, 먹이 찾기, 장애물 조건은 지원하지 않는다.
3. **실험 시작**을 누르면 Ollama가 명령을 단계 목록으로 바꾼다. 명령에 나온 행동과 시간, 모델 출력 형식을 검사한다. 해석이 맞지 않으면 동작을 시작하지 않는다. 시뮬레이션 계산은 실제 재생 시간보다 오래 걸린다.
4. 완료 후 **기록 재생**을 누른다. 재생 속도를 낮추거나 동작을 선택해 해당 시점의 몸체와 신경 활동을 대조할 수 있다. 발화 지도에서 점이나 목록을 선택하면 뉴런 종류와 FlyWire ID가 나온다. 지도는 주석 파일 대표점의 X–Z 투영이다. 축별 배율은 다르고 배경은 최대 12,500개 점만 표시한다. 발화한 뉴런은 좌표가 있는 전부를 표시하며 좌표가 없어도 목록과 원본에 남는다.
5. **데이터 폴더**에서 분석 요약과 원본을 연다. 매 실행은 `neuro_runs` 아래 별도 폴더에 저장된다. 3D 창을 도중에 닫으면 진행 중인 기록은 저장되지 않는다. [이전 버전의 실행기](../v2/run_prompt_demo.cmd)는 종전의 CPG 단독 데모를 실행한다.

## 세 가지 실험

| 화면의 선택 | 몸체를 움직이는 신호 | 신경망에 들어가는 신호 | 확인할 질문 |
|---|---|---|---|
| 신경망으로 보행 | DNp09·DNa02 좌우 4개 모델 뉴런의 발화에서 계산 | 보정한 상류 입력과 직전 다리 움직임 | 입력으로 의도한 동작을 만들 수 있는가 |
| 보행에 따른 발화 관찰 | FlyGym의 사전 지정 좌우 신호 | 직전 다리 움직임만 | 어떤 발화 패턴이 동작과 함께 달라지는가 |
| 운동 출력 차단 실험 | 같은 제어 경로에서 4개 출력 뉴런 차단 | 보정한 상류 입력과 직전 다리 움직임 | 운동이 이 출력 경로에 의존하는가 |

**핵심 한계**는 현재의 가상 감각 입력과 하행 뉴런에서 다리 제어기로 가는 변환을 연구자가 설계했다는 점이다. 모델의 발화가 실제 초파리와 동일하다고 해석할 수 없다. 상관을 발견한 뉴런을 곧바로 조작 대상으로 간주하지 않는다. 특히 관찰 모드에서 회전과 함께 발화하는 뉴런은 운동 결과를 전달받았을 수도 있다.

## 데이터와 계산 방식

- FlyWire FAFB v783 기반 Shiu 모델의 뉴런 138,639개와 부호가 있는 방향성 연결 15,091,983개를 사용한다. 각 연결은 두 뉴런 사이의 시냅스를 집계한 가중치다. 모델 ID 14개에는 이 버전의 주석 행이 없다. 원본 ID를 64비트 정수로 보존하고 3개 데이터 파일의 SHA-256을 실행 전에 확인한다.
- [neuro_brain.py](neuro_brain.py)는 Shiu 등의 누설 적분 발화 모델을 참고해 독립적으로 구현했다. 정지 막전위 −52mV, 역치 −45mV, 막·시냅스 시상수 20·5ms, 불응기 2.2ms, 지연 1.8ms를 사용한다. 0.2ms마다 역치를 판정하며 신호 도착 사이의 수동 감쇠는 선형식의 해로 계산한다. 외부 입력 펄스와 불응기 처리 등은 원 논문의 실험을 그대로 재현한 것이 아니다.
- [neuro_experiment.py](neuro_experiment.py)는 25ms마다 신경망 125틱과 물리 시뮬레이션 250스텝을 순서대로 진행한다. 신경 출력으로 해당 구간의 운동을 계산하고 다음 구간에 관절 변화를 입력한다. 신경과 운동의 동시점 비교에는 이 순서와 시간 해상도가 영향을 준다.
- 가상 감각 경로는 다리별 7개 관절의 25ms간 절대 각도 변화 평균을 입력 확률로 바꾼다. 좌우로 주석이 붙은 상행 뉴런 12쌍을 종류명 순서로 골라 다리당 4개씩 배정했다. 개별 다리의 생리학적 연결은 검증되지 않았다. 신경계에 별도 자발 발화원이 없어 입력이 없으면 정지 상태가 유지된다.
- 제어 모드는 네 하행 뉴런에 선택적으로 강한 양의 연결을 가진 상류 뉴런 총 15개를 네 군으로 나눈다. 프롬프트 자체나 동작 이름을 물리 제어기에 전달하지 않는다. 보정으로 선택된 군에 가상 입력을 주고, DNp09 좌우 발화율 합으로 보행 세기를, DNa02의 좌우 차이로 회전 방향을 정한다. 각 회전 채널은 25ms 구간당 발화 1회에서 포화되도록 정했다. [neuro_body.py](neuro_body.py)의 FlyGym HybridTurningController가 여섯 다리의 보행 리듬과 접촉 보정을 거쳐 42개 관절 자유도와 발 부착을 제어한다. 신경삭·근육 전체의 생물학적 회로는 포함하지 않는다.
- 로컬 모델은 의도와 지속 시간을 정한다. [neuro_calibration.json](neuro_calibration.json)은 7가지 입력 조합을 3개 초기 조건에서 0.5초씩 실행한 21개 결과와 실제 변위·방향 변화에 따라 선택한 대응표를 담는다. 선택 기준은 [neuro_calibration.py](neuro_calibration.py)에 있다. LLM이 뉴런 ID나 신경 방정식을 작성하지 않는다.

## 기록을 읽는 방법

| 파일 | 내용 |
|---|---|
| `run.json` | 프롬프트, 모델, 시드, 동작별 결과, 입력과 출력 뉴런 ID, 데이터 버전 |
| `timeline.csv` | 25ms 구간 끝의 위치, 방향, 구간 평균 속력·각속도, 하행 뉴런 발화율, 활성 세포 수, 좌우 구동 신호 |
| `neural.npz` | 전 뉴런 막전위 25ms 표본, 모든 발화와 외부 입력의 0.2ms 단위 시각 및 뉴런 인덱스 |
| `body.npz` | 관절 각도, CPG 위상·진폭, 발 높이, 발 부착 상태와 접촉력 |
| `analysis.md`, `neuron_associations.csv` | 실측 동작별 발화율, 운동과 발화의 상관, 명령 구간 안에서 평균을 제거한 상관 |
| `frames`, `report.html` | 시간에 맞춘 물리 렌더링과 오프라인 재생 보고서 |

구간 번호는 0부터, 발화 틱은 1부터 시작한다. 예를 들어 `root_ids[spike_indices[j]]`가 `spike_ticks[j] * tick_ms` 밀리초에 발화했다. `voltage_mv[t, i]`는 t번째 구간 끝의 i번 모델 뉴런 막전위다. Excel에서 긴 ID는 텍스트로 읽어야 끝자리 손실을 피할 수 있다. 발화하지 않은 뉴런도 막전위 배열에 들어 있다.

## 명령행과 재현

이 폴더에서 PowerShell로 실행한다. 로컬 Ollama 서버의 주소는 `127.0.0.1:11434`이다.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python run_neuro.py --preview "왼쪽으로 0.5초 돌아"
& $python run_neuro.py --out neuro_runs\demo_14b --viewer --open "앞으로 1초 걷고 왼쪽으로 돌아"
& $python run_neuro.py --mode observe --model qwen2.5:7b "오른쪽으로 돌아"
& $python run_neuro.py --mode silenced "왼쪽으로 돌아"
& $python run_neuro.py --mode observe --no-feedback --no-frames "앞으로 걸어"
& $python neuro_extract.py neuro_runs\demo_14b events.csv
& $python neuro_extract.py neuro_runs\demo_14b readout.csv --cells DNp09_L DNp09_R DNa02_L DNa02_R
& $python -m unittest discover -p "test_neuro*.py"
```

다른 환경은 [requirements-neuro.txt](requirements-neuro.txt)의 버전을 참고한다. `neuro_sources.py`는 해시가 고정된 누락 데이터만 내려받는다. `run_neuro.py --calibrate`는 보정표를 다시 생성한다. 다음처럼 새 폴더와 새 파일명을 사용해 연구 결과를 재현할 수 있다.

```powershell
& $python validate_neuro.py held_out_new.csv
& $python neuro_observation.py observation_new
& $python check_observation.py observation_new
```

## 출처와 이용 조건

[FlyWire 공개 이용 조건](https://home.flywire.ai/guidelines)은 CC BY-NC 4.0이다. 연구 데이터와 파생 자료를 공유할 때 원 출처와 변경 사항, 비영리 이용 조건을 확인한다.

- [Dorkenwald 등, 성체 초파리 뇌 연결도](https://doi.org/10.1038/s41586-024-07558-y) 및 [Schlegel 등, 세포 유형 주석](https://doi.org/10.1038/s41586-024-07686-5)
- [Shiu 등, 전뇌 계산 모델](https://doi.org/10.1038/s41586-024-07763-9)과 [v783 연결 자료](https://github.com/philshiu/Drosophila_brain_model/tree/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960), [세포 주석 파일](https://github.com/flyconnectome/flywire_annotations/tree/8587524c1748ce5ef2080822a2fc890fc03bf597/supplemental_files)
- [하행 네트워크와 전진](https://www.nature.com/articles/s41586-024-07523-9), [DNa02 활동과 회전](https://elifesciences.org/articles/102230), [FlyGym 2.1.1](https://github.com/NeLy-EPFL/flygym/tree/v2.1.1)
