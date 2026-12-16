"""Replay the offline LoopGT verification stages on a disposable pinned checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parents[2]
PIN = "95ec5d0d4c6f9212e0e62a8c4677a6049d6a2a7a"
SOURCE_SHA = "c183b6414a7d4d7de3c68f5a46ff4fba982457b0c449f2e216f455f7242cee11"


def invoke(args, repo, *, expected=0):
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               LOOPGT_ROOT=str(repo), PYTHONPATH=str(repo))
    result = subprocess.run(args, cwd=repo, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, encoding="utf8", errors="replace")
    if result.returncode != expected:
        raise RuntimeError(f"{args}: exit {result.returncode}\n{result.stdout}\n{result.stderr}")
    return {"exit_code":result.returncode, "stdout":result.stdout, "stderr":result.stderr}


def prepare(repo):
    """Populate a fresh clone. Commit only in this disposable LoopGT checkout."""
    if repo == HISTORY or repo == HISTORY.parent or (repo / "domains/single_peer").exists():
        raise ValueError("Preparation needs a disposable, fresh LoopGT checkout.")
    if invoke(["git","rev-parse","HEAD"],repo)["stdout"].strip() != PIN:
        raise ValueError(f"Expected upstream commit {PIN}")
    cli = [sys.executable, "-B", "-m", "loopgt"]
    invoke(cli+["freeze","check"],repo)
    invoke(cli+["new-domain","single_peer","--checkers"],repo)
    invoke(cli+["new-claim","single_peer","width_shrinkage"],repo)
    for origin in (HERE/"domains", HERE/"results"):
        shutil.copytree(origin, repo/origin.name, dirs_exist_ok=True)
    shutil.copytree(HERE.parent/"lean/LoopGT", repo/"lean/LoopGT", dirs_exist_ok=True)
    notes = repo/"notes/sources"
    notes.mkdir(parents=True, exist_ok=True)
    with ZipFile(HISTORY/"packages/single-peer-paper-56f47fa.zip") as archive:
        pdf = archive.read("history/paper/minpi-lowdim/main.pdf")
    if hashlib.sha256(pdf).hexdigest()!=SOURCE_SHA:
        raise ValueError("Archived manuscript differs")
    (notes/"single-peer-original.pdf").write_bytes(pdf)
    shutil.copyfile(HISTORY/"research/fast_single/evidence-extension/all-405.csv",notes/"benchmark.csv")
    invoke(cli+["status","--write"],repo)
    invoke(["git","add","--","domains/single_peer","lean/LoopGT.lean","lean/LoopGT/Domains/SinglePeer",
            "lean/LoopGT/Domains/SinglePeer.lean","results/README.md","results/benchmark_counts",
            "results/width_shrinkage"],repo)
    invoke(["git","-c","user.name=Local LoopGT replay","-c","user.email=local@localhost",
            "-c","commit.gpgsign=false","commit","-m","Stage Single-peer calibration targets locally"],repo)


def check_forged_verdicts(output, paths):
    expected_reasons = {
        "missing_count.json": "Expected exactly the specified statistic names.",
        "noninteger_count.json": "Expected integer counts for all statistics.",
        "pooled_success.json": "Recomputed counts differ: {'joint_sampled': 215}",
        "random_dominance.json": "Recomputed counts differ: {'strict_score_time_wins_over_random': 9}",
    }
    verdicts = [json.loads(line) for line in output.splitlines()]
    names = [Path(path).name for path in paths]
    if not expected_reasons.keys() <= set(names) or len(verdicts) != len(names):
        raise ValueError("Missing forged fixture or verdict.")
    for name, verdict in zip(names, verdicts):
        if (Path(verdict["path"]).name != name or verdict["valid"] is not False
                or verdict["domain"] != "single_peer" or verdict["certificate_type"] != "benchmark_counts"):
            raise ValueError(f"{name} did not reach the domain checker and receive a rejection.")
        if name in expected_reasons and verdict["reason"] != expected_reasons[name]:
            raise ValueError(f"{name} was rejected for an unexpected reason: {verdict['reason']}")


def replay(repo,out, *, checkers_only=False):
    out.mkdir(parents=True,exist_ok=True)
    cli = [sys.executable,"-B","-m","loopgt"]
    pack = "domains/single_peer/fixtures"
    forged = sorted(path.relative_to(repo).as_posix() for path in (repo/pack/"forged").glob("*.json"))
    for name, args, expected in [
        ("freeze",["freeze","check"],0),
        ("levels",["levels"],0),
        ("selftest",["selftest","single_peer"],0),
        ("valid",["verify",f"{pack}/valid/paper_counts.json"],0),
        ("forged",["verify",*forged],1),
        ("audit",["audit","single_peer"],0),
        ("calibration",["calibrate","single_peer","--deliver","none"],0),
        ("ledger",["status"],0),
    ]:
        if checkers_only and name not in {"selftest", "valid", "forged"}:
            continue
        print(f"Running LoopGT {name}",flush=True)
        rec=invoke(cli+args,repo,expected=expected)
        if name=="forged":
            check_forged_verdicts(rec["stdout"], forged)
        if name=="audit":
            targets=json.loads(rec["stdout"])["targets"]
            if len(targets)!=4 or any(r["status"]!="proved" or r["literature_axioms"] for r in targets):
                raise ValueError("Expected three proved calibration targets and one proved claim")
        if name=="calibration" and "3 of 3 targets proved" not in rec["stdout"]:
            raise ValueError("Native calibration incomplete")
        text=json.dumps({"command":["python","-m","loopgt",*args],**rec},indent=2,ensure_ascii=False)
        (out/f"{name}.json").write_text(text+"\n",encoding="utf8")
    rec = invoke([sys.executable, "-B", str(HERE/"check_input_guards.py")], repo)
    (out/"input-guards.json").write_text(rec["stdout"].strip()+"\n", encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout",type=Path)
    parser.add_argument("--prepare",action="store_true",help="Stage the pack in a fresh pinned upstream clone first")
    parser.add_argument("--checkers-only",action="store_true",help="Run native certificate checks and input fault tests")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    repo=args.checkout.resolve()
    if args.prepare: prepare(repo)
    replay(repo,args.out.resolve(),checkers_only=args.checkers_only)

