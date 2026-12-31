from pathlib import Path

def change(path, old, new):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    assert old in s, (path, old)
    p.write_text(s.replace(old, new, 1), encoding="utf-8")

change("request_guard.py", "(?:집어|집고)(?:파란", "(?:집어|집고)(?:옮겨|이동해)?(?:파란")
change("prompt_stages.py", "import prompt_demo as base", "import prompt_demo as base\nfrom request_guard import request_stage")
change("prompt_stages.py", "def main():", "def validate_for_request(prompt, plan):\n    expected = request_stage(prompt)\n    stage = validate(plan)\n    if expected is None or (stage is not None and stage != expected):\n        raise ValueError('Unsupported request or model disagreement')\n    return stage\n\ndef main():")
change("prompt_stages.py", "    stage = validate(plan)\n    if stage is None:", "    stage = validate_for_request(prompt, plan)\n    if stage is None:")
change("prompt_stages.py", '    plan = {"steps": FIXTURES.get(prompt.strip(), [])}', '    if request_stage(prompt) is None:\n        print("Unsupported request grammar; no simulation started.", flush=True)\n        return 2\n    plan = {"steps": FIXTURES.get(prompt.strip(), [])}')
change("mission_ui.py", "result = p.validate(plan)", "result = p.validate_for_request(req, plan)")
change("mission_ui.py", '    busy = True\n    preview_button.config(state="disabled")', '    if p.request_stage(req) is None:\n        status.set("지원 문장 형식 밖의 요청입니다.")\n        return\n    busy = True\n    preview_button.config(state="disabled")')
change("mission_ui.py", "720x450", "720x550")

