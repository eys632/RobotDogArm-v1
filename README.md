# RobotDogArm: 사족보행 로봇 + 두 손가락 로봇팔

## 현재 상태
MuJoCo 시뮬레이션 프로토타입이다. Go2 모델 위에 단순화된 3자유도 팔과 두 슬라이드 손가락을 결합했다. 실제 로봇 제어는 포함하지 않는다.

검증한 장면은 하나의 고정 시나리오다. 초록 큐브에 접근해 접촉으로 잡고,
보행으로 운반한 뒤 미리 보정한 파란 받침대에 내려놓고 손을 뗀다.
픽업 위치는 정착 후 기구학으로 설정되고 목적지는 이전 시험으로 보정된 고정 좌표다.
카메라 인식이나 임의 목표 탐색은 아니다.

## 시험 결과 (2026-12-30)
약 1.0m 이동, 최대 그립 중심 오차 0.0124m, 양쪽 접촉 비율 0.992.
최소 몸체 높이 0.2415m; 보행 중 픽업 받침대 충돌 없음.
놓기 전 큐브가 목적 받침대에 접촉했고, 로봇-목적 받침대 충돌은 없었다.
최종 큐브 지지와 손가락 분리가 확인되었다. 이는 한 장면의 시험이다.

## 실행 (기존 WSL 환경)
```bash
cd /mnt/c/Users/user/Documents/Skydive/RobotDogArm
~/go2-venv/bin/python -m unittest -v test_prompt_demo
LIBGL_ALWAYS_SOFTWARE=1 ~/go2-venv/bin/python prompt_demo.py --fixture --run --gui '초록 큐브를 집어 옮겨 파란 받침대에 놓아줘'
```

`--fixture`는 위 문장 하나만 일치시키는 테스트 모드이며 LLM이 아니다.
`--run`을 빼면 계획만 출력한다. `--gui`를 빼면 헤드리스 시험이다.
`results/release_place.csv`는 반복 실행 시 덮어쓴다.

기본 모드는 로컬 Ollama와 qwen2.5:7b에 연결하도록 준비했으나 아직 시험하지 않았다.
모델 출력은 빈 단계 또는 정확한 pick/carry/place 단계만 허용한다.
자연어 해석은 아직 검증되지 않았고, 모델이 셸이나 실물 로봇을 제어하지 않는다.

## 남은 작업
임의 물체 인식, 역기구학·경로 계획, 피드백 기반 보행과 조작이 필요하다.
장애물 회피와 다양한 초기 조건의 반복 검증도 필요하다.
충돌 검사는 픽업 받침대의 보행 중 접촉과 목적 받침대의 로봇 접촉으로 제한된다.
실물 안전성은 검증되지 않았다. 전체 목표가 미완료라 초파리 프로젝트는 시작하지 않았다.

## 주요 파일
- `build_arm.py`, `build_gripper.py`: 통합 모델 생성
- `place_test.py`: 고정 시나리오와 계측
- `make_place_test.py` 후 `instrument_place.py` 순서로 시나리오 재생성
- `prompt_demo.py`, `test_prompt_demo.py`: 제한된 계획 인터페이스와 검증
- `model/unitree_go2`: MuJoCo Menagerie Go2 자산 및 라이선스
## 추가 변위 및 중단 실험 (2026-12-30)
- `perturb_place.py`는 픽업 큐브와 받침대를 함께 세계 좌표로 이동시키는 실험용 복제본이다. 인식이나 보정은 없다.
- 기준과 x/y/z 각 축 ±1cm의 7개 고정 조건은 기존 판정에서 모두 통과했다 (`results/perturb_summary.txt`).
- 각 축 ±3cm 6개 중 z 방향 2개만 통과했으며, x 양방향과 y 양방향은 실패했다 (`results/perturb_3cm_summary.txt`). 이는 일반적인 강건성 증거가 아니다.
- `guarded_place.py`는 시뮬레이션 상태의 잡기·접촉·높이를 확인하고 이상 시 루프를 중단한다. 실제 하드웨어 안전장치가 아니며 충돌은 이미 접촉한 뒤 감지한다.
- 기준 조건은 완료, +x 3cm는 보행 전 잡기 실패로 중단, -y 3cm는 목표와 로봇의 접촉 후 중단했다 (`results/guard_summary_v2.txt`).
- `prompt_demo.py --run`은 이 가드 버전을 호출하며 실험용 `PICK_OFFSET` 환경 변수를 전달하지 않는다. fixture는 여전히 LLM이 아니다.

## 역기구학 및 놓기 검증 추가 (2026-12-30)
- `ik_solver.py`는 자세 제약 없는 위치 역기구학 실험이다. `ik_place.py`는 알려진 오프셋을 사용하며 시각 인식이 아니다.
- 기준점은 통과했으나 x/y 3cm 변화에서는 도달 불가, 놓기 실패 또는 충돌로 종료했다 (`results/ik_place_summary.txt`).
- `release_place.py`는 그립을 열기 전 접촉, 물체 속도와 받침대 좌표계에서 무게중심 위치를 검사한다. 실패하면 시뮬레이션을 중단하며 회복 동작은 없다.
- `ik_release.py`의 -x 3cm 사례는 처음의 더 느슨한 검사에서 놓친 낙하를 받침대 경계 검사로 개방 전에 중단했다 (`results/footprint_guard_summary.txt`).
- 이 검사는 두 사례의 시뮬레이션 회귀에 불과하며 안전성을 보장하지 않는다. 실제 로봇에는 사용하지 않는다.
- `prompt_demo.py --run`은 이제 `release_place.py`를 실행한다. fixture는 여전히 LLM이 아닌 정확한 예문 테스트다. CSV는 실행마다 덮어쓴다.

## 단계형 고정 시나리오 실험 (2026-12-30)
`make_stage_mission.py`가 `release_place.py`에서 `stage_mission.py`를 생성한다. 동일한 장면에서 집어 들기, 집어 옮기기, 집어 옮겨 놓기 세 단계의 끝점만 선택한다. 각 실행은 처음부터 시작하며 항목을 임의 조합하는 범용 계획기는 아니다.
기준 장면에서 세 단계 모두 종료 코드 0과 STAGE PASS를 기록했다 (`results/stage_summary.txt`). 집기 단계에서 축 +x 3cm 변화는 양손 접촉 실패로 PASS=False, 종료 코드 1이었다 (`results/stage_check_0.03_0_0.txt`). 이는 적은 결정론적 시험이며 일반적 강건성의 증거가 아니다.
`prompt_stages.py`는 계획의 구조와 허용 순서를 검증하고 실행 파일에 지정된 단계만 전달한다. 미리보기만 하려면 `--run`을 빼고, 실행하면 GUI가 기본이다. WSL GUI에서는 자식 프로세스에만 소프트웨어 OpenGL을 설정한다. 다음 예의 `--fixture`는 정확히 일치하는 예문을 고르는 테스트이며 LLM이 아니다.
```bash
~/go2-venv/bin/python prompt_stages.py --fixture --run '초록 큐브를 집어 옮겨줘'
```
fixture 집기/이동은 종료 코드 0이었다 (`results/prompt_stage_fixture_carry.txt`). 실제 로컬 LLM 연결과 분류 정확도는 아직 검증하지 않았다. 모델은 요청을 오분류하거나 조건을 빠뜨릴 수 있으므로 출력 계획을 확인해야 한다.
`feedback_place.py`는 별도 실험으로 MuJoCo의 실제 상태를 이용해 놓기 웨이포인트를 한 번 계산한다. 기준 장면은 통과했지만 픽업 ±3cm의 x/y 변화는 모두 실패했고 ±z는 통과했다 (`results/feedback_3cm_summary.txt`). 카메라 인식이나 지속적인 폐루프 제어가 아니다.
모든 결과는 시뮬레이션에 한정된다. 물체·받침은 로봇이 안정화된 후 알려진 위치에 배치되고, 이동 경로와 목적지는 고정이다. 실패 시 중단은 충돌의 사전 방지나 복구가 아니며 실기 안전성을 보증하지 않는다.
