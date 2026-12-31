# V2: FlyGym 초파리 데모

FlyGym 2.1.1과 MuJoCo의 가상 몸체를 로컬 Ollama에 연결한 초기 데모다. 전뇌 연결이나 임의 자연어 제어는 아니다.

## Windows 준비

Python 3.12 이상 3.16 미만이 필요하다. 이 PC에서는 Python 3.15로 시험했다. v2 폴더의 명령 프롬프트에서:

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install "flygym[examples]==2.1.1"
```

Ollama 서버(127.0.0.1:11434)와 qwen2.5:7b 모델도 필요하다. 가상환경과 캐시는 저장소에 포함하지 않으므로 다른 PC에서 다시 설치해야 한다.

## 실행

`run_prompt_demo.cmd`를 실행하고 Command>에 `앞으로 가`, `왼쪽으로 돌아`, `오른쪽으로 돌아`, `멈춰` 중 하나를 입력한다. `quit`은 종료다. 허용된 단일 문구와 LLM 해석이 일치할 때만 0.25초 보행 CPG를 구동한다. 복합 명령은 지원하지 않으며 직진 드리프트가 있다. 동작 중에는 멈춤 입력을 처리하지 않는다.

`open_fly_viewer.cmd`는 수동 관절 뷰어, `turning_smoke.py`는 고정 신호 검사다. `turning_demo.mp4`는 고정 신호를 느리게 재생한 영상이다.

## 출처

`launch_interactive_viewer.py`는 NeLy-EPFL/FlyGym v2.1.1 공식 예제 사본이다. 회전 검사는 공식 튜토리얼을 참고했다. FlyGym의 Apache 2.0 라이선스는 `FlyGym-LICENSE`를 참조한다.
https://github.com/NeLy-EPFL/flygym/tree/v2.1.1
