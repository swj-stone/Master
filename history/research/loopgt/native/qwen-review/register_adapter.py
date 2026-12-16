"""Register one optional adapter in an isolated, original LoopGT worktree."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ORIGINAL = "4d2124a5f7ed9bf0140ce4930fb5baf27fa1673850c221515c24de37b1f346db"
NAME = "qwen-source-review"
registry = Path("agents/backends.json")
parser=argparse.ArgumentParser()
parser.add_argument("operation", choices=("install","restore"))
parser.add_argument("reviewer", type=Path)
args=parser.parse_args()
script=args.reviewer.resolve(strict=True)
base=subprocess.check_output(["git","show","HEAD:agents/backends.json"])
if hashlib.sha256(base).hexdigest() != ORIGINAL:
    raise SystemExit("the committed registry differs from the pinned upstream registry")
tail=b"\n  }\n}\n"
if not base.endswith(tail): raise SystemExit("unexpected registry formatting")
entry={
    "description":"Local source-first Setup Reviewer using a loopback Qwen Responses endpoint.",
    "executable":sys.executable,
    "protocols":["openai-responses"],
    "prompt":"stdin",
    "effort":{"levels":["low"],"default":"low"},
    "report":None,
    "version":["-B","-X","utf8",str(script),"--version"],
    "user_config":["environment"],
    "rules":[
        {"when":"auto","arguments":["-I","-B","-X","utf8",str(script),"--effort","{effort}"]},
        {"when":"model","arguments":["--model","{model}"]},
        {"when":"endpoint","arguments":["--base-url","{base_url}"]}
    ]
}
row_lines=json.dumps({NAME:entry},ensure_ascii=False,indent=2).splitlines()[1:-1]
addition="\n".join("  "+line for line in row_lines).encode("utf8")
installed=base[:-len(tail)]+b",\n"+addition+tail
if json.loads(installed)["backends"] != dict(json.loads(base)["backends"],**{NAME:entry}):
    raise SystemExit("entry validation failed")
if args.operation=="install":
    if registry.read_bytes() != base: raise SystemExit("refusing to overwrite a modified registry")
    registry.write_bytes(installed)
else:
    if registry.read_bytes() != installed: raise SystemExit("restore refused: installed registry differs")
    registry.write_bytes(base)
print(args.operation,NAME,hashlib.sha256(registry.read_bytes()).hexdigest())

