# v2.1 · 가상 초파리의 신경 활동과 자율 행동

한국어로 명령하면 로컬 언어 모델이 행동 목표를 정한다. 제어기가 가상 신경망에 입력을 보내고, 운동 뉴런의 발화를 다리와 날개의 구동 신호로 바꾼다. MuJoCo가 계산한 몸의 위치와 방향을 다음 행동에 반영한다.

[기존 v2](../v2/README.md)의 짧은 보행 시연에서 거리·각도 제어, 탐색, 비행과 신경 활동 분석으로 확장했다.

## 1. 설치 없이 발표 보기

[발표 데모 다운로드](https://raw.githubusercontent.com/eys632/capstone/main/v2.1/fly_showcase.html) · [발표와 자율 행동 가이드](AUTONOMY.md)

`fly_showcase.html` 파일을 내려받아 Chrome 또는 Edge로 연다. GitHub에서 코드가 보이면 파일의 **Download raw file**을 사용한다. 약 20MB의 파일 하나로 다섯 실험을 오프라인에서 재생할 수 있다.

- **자유 비행 → 해설 시연**에서 명령 해석부터 신경 입력, 뉴런의 발화, 몸의 반응까지 순서대로 본다.
- **수직 이륙 → 출력을 막으면?**을 누르면 같은 입력에서 운동 출력 뉴런 4개를 차단했을 때의 차이를 확인할 수 있다.
- **F**로 전체 화면을 전환한다. **Space**로 재생과 정지를 바꾸고 **← →**로 25ms씩 이동한다.

## 2. 새 실험 실행하기

Windows x64, Tk가 포함된 CPython 3.15, 로컬 Ollama에서 확인했다. 저장소를 내려받고 `v2.1` 폴더에서 PowerShell을 연다.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-neuro.txt
& $py -X utf8 neuro_sources.py
```

`neuro_sources.py`가 공개 연결망과 주석 파일을 내려받아 SHA-256을 검사한다. 가상환경과 연결망 원본, 모델 가중치, 실험별 원본 기록은 저장소에 포함하지 않았다.

[Ollama](https://ollama.com/download)를 설치하고 로컬 서버가 `127.0.0.1:11434`에서 실행되도록 한다. 서버가 꺼져 있으면 별도 터미널에서 `ollama serve`를 실행한다. 다음 명령으로 기본 모델을 준비한 뒤 앱을 연다.

```powershell
ollama pull qwen3:14b
& $py -X utf8 run_auto.py --preview -- "수직으로 날아올라봐"
.\open_autonomous.cmd
```

메모리가 부족하면 `ollama pull qwen2.5:7b`로 작은 모델을 준비하고 앱에서 해당 모델을 선택한다. 명령줄에서는 `--model qwen2.5:7b`를 사용한다.

| 예문 | 한 번의 가상 실험에서 측정한 값 |
|---|---|
| 앞으로 1미터 전진해봐 | 출발 방향으로 999.810mm 전진 |
| 자유롭게 날아봐 | 최고 상대 고도 7.40mm, 수평 경로 87.73mm, 착륙 |
| 수직으로 날아올라봐 | 최고 상대 고도 7.44mm, 최대 수평 이탈 0.130mm |
| 2cm 전진하고 왼쪽으로 90도 돌고 앞으로 5mm 가줘 | 19.812mm 전진, 86.93° 회전, 5.034mm 전진 |

새 실험은 `auto_runs/` 아래에 저장한다. **발표 보기**는 해당 실험의 `story.html`, **최근 보고서**는 상세 기록인 `report.html`을 연다. 1m 보행은 수 분이 걸릴 수 있으며 막전위 임시 파일만 약 1.7GB다.

## 3. 분석과 검증

- [신경망 관찰과 출력 차단 실험](NEURO.md) · [보행 실험 결과](NEURO_RESULTS.md)
- [명령 해석](auto_intent.py) · [제어 루프](run_auto.py) · [신경망](neuro_brain.py) · [출력 해석](auto_control.py) · [비행 물리](auto_flight.py)
- [발표 화면 생성](fly_story.py) · [원본 추출](neuro_extract.py) · [기록 검증](verify_auto.py)

설치 후 단위 테스트는 Ollama와 원본 실험 기록 없이 실행할 수 있다.

```powershell
& $py -X utf8 -B -m unittest discover -p "test_*.py"
```

## 해석 범위와 출처

FlyWire v783의 뉴런 138,639개와 방향성 연결 15,091,983개를 사용했다. 발화와 막전위는 시뮬레이션에서 계산한 값이다. 가상 감각 입력, 출력 뉴런과 운동 제어기를 연결하는 규칙, 비행 자세 안정화와 공기력 근사는 이 실험을 위해 설계했다. 이 결과만으로 실제 초파리의 행동 원인이나 생체 제어 가능성을 입증할 수 없다.

FlyWire 자료와 그 좌표를 가공한 발표 화면의 신경 지도는 [원 출처 및 이용 조건](NEURO.md#출처와-이용-조건)을 확인한다. 공개 주석의 대표 좌표를 평면에 투영하고 시뮬레이션 발화를 겹쳐 표시했다. FlyWire 자료에는 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)이 적용된다. 몸체는 [FlyGym](https://github.com/NeLy-EPFL/flygym)과 NeuroMechFly를 사용했다. [FlyGym 라이선스](FlyGym-LICENSE)를 함께 수록했다.
