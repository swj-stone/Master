"""Interactive, local file handoff to a separate Codex Explorer. No review verdicts."""
import hashlib
import os
from pathlib import Path
import sys
import time


def main():
    if sys.argv[1:] == ["--version"]:
        print("Codex desktop manual Explorer handoff 1")
        return
    root = Path.cwd()
    run = (root / os.environ["LOOPGT_RUN_DIR"]).resolve()
    if run.parent != (root / "runs").resolve() or "-explorer-" not in run.name:
        raise ValueError("Only a local Explorer run is allowed")
    task = (run / "prompt.md").read_text(encoding="utf8")
    pointer = (f"Read the file runs/{run.name}/prompt.md and carry out the "
               f"instructions in it. Your run directory is runs/{run.name}/.")
    if sys.stdin.read().strip() not in (task.strip(), pointer):
        raise ValueError("Missing native prompt")
    files = [run / f for f in ("conjectures.md", "finding.json", "response.txt")]
    if any(f.exists() for f in files):
        raise ValueError("Old responses are not allowed")
    (run / "waiting.txt").write_text(hashlib.sha256(task.encode()).hexdigest(), encoding="ascii")
    for _ in range(900):
        if all(f.is_file() and f.stat().st_size for f in files):
            print(files[-1].read_text(encoding="utf8"))
            return
        time.sleep(1)
    raise TimeoutError("No independent Explorer reply")


if __name__ == "__main__":
    main()
