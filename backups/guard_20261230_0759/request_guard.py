"""Conservative grammar for the known simulated scene, not general NLU."""
import re
import unicodedata

SUBJECT = r"(?:초록|초록색|녹색)(?:큐브|정육면체)(?:를|을)"
PATTERNS = {
    "pick": r"(?:집어들어줘|집어들고멈춰줘|집어줘)",
    "carry": r"(?:집어|집고)(?:고정경로로)?(?:이동해줘|옮겨줘|운반해줘)",
    "place": r"(?:집어|집고)(?:파란|파랑|청색)(?:받침대|지지대)(?:에|위에)(?:놓아줘|내려놓아줘|올려줘)",
}

def request_stage(text):
    normalized = "".join(unicodedata.normalize("NFC", text).split()).rstrip(".!?")
    for stage, pattern in PATTERNS.items():
        if re.fullmatch(SUBJECT + pattern, normalized):
            return stage
    return None

