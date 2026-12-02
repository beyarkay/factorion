"""PostToolUse hook: every 30 minutes or 60 tool calls, inject DIGEST.md into
the transcript, because rules read once at the start of a long session get
forgotten. State lives in .git so it never shows up as a change."""

import json
import subprocess
import time
from pathlib import Path

EVERY_S, EVERY_N = 30 * 60, 60

here = Path(__file__).parent
git_dir = Path(subprocess.run(["git", "rev-parse", "--git-common-dir"], capture_output=True, text=True, cwd=here).stdout.strip())
state_file = (here / git_dir if not git_dir.is_absolute() else git_dir) / "experiment-remind.json"
state = json.loads(state_file.read_text()) if state_file.exists() else {"t": 0.0, "n": 0}
state["n"] += 1
if time.time() - state["t"] >= EVERY_S or state["n"] >= EVERY_N:
    state = {"t": time.time(), "n": 0}
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": (here / "DIGEST.md").read_text()}}))
state_file.write_text(json.dumps(state))
