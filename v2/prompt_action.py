"""Conservative local-LLM parser for a limited set of fly demo commands."""
import json
import urllib.request

FORMS = {
    "앞으로 걸어": "forward", "앞으로 가": "forward", "walk forward": "forward",
    "왼쪽으로 돌아": "left", "turn left": "left",
    "오른쪽으로 돌아": "right", "turn right": "right",
    "멈춰": "stop", "stop": "stop",
}

def classify(instruction):
    normalized = " ".join(instruction.strip().lower().split()).rstrip(".!?。")
    expected = FORMS.get(normalized)
    if expected is None:
        return "unsupported"
    prompt = ("Map this one instruction to JSON with only key action. "
              "Allowed actions: forward, left, right, stop, unsupported. "
              "Instruction: " + instruction)
    body = json.dumps({"model": "qwen2.5:7b", "prompt": prompt, "stream": False,
                       "format": "json", "options": {"temperature": 0, "num_predict": 32}}).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as response:
        result = json.loads(json.load(response)["response"])
    if result != {"action": expected}:
        raise ValueError("Model result disagrees with the permitted command")
    return expected

if __name__ == "__main__":
    try:
        print("action:", classify(input("Command: ")))
    except Exception as exc:
        print("No action:", exc)
