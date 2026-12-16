"""Replay the Single-peer checks in an isolated LoopGT clone, with no remote delivery."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from research.loopgt.closing.panel import PINS, recompute

PIN = "a0c800316a5d895d3591fb72c1e0ec5c0ad6765e"
base = Path(__file__).resolve().parent
h = base.parents[2]
src = base.parent / "native"
FILES = [
    "domains/single_peer",
    "lean/LoopGT.lean",
    "lean/LoopGT/Domains/SinglePeer.lean",
    "lean/LoopGT/Domains/SinglePeer",
    "results/README.md",
    "results/width_shrinkage",
    "results/benchmark_counts",
    "results/middle_window",
    "results/tail_energy",
    "results/v16_panel",
]


def git(*args):
    if not (repo / ".git").is_dir() or repo.parent != (h / "tmp").resolve():
        raise ValueError("Use a dedicated clone immediately below history/tmp")
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], cwd=h.parent, encoding="utf-8"
    ).strip()


def save(name, args, expected=0):
    print(name, flush=True)
    paths = [str(repo)]
    if os.name == "nt":
        paths.append(str(base / "win32"))
    env = dict(
        os.environ,
        LOOPGT_ROOT=str(repo),
        PYTHONPATH=os.pathsep.join(paths),
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [sys.executable, "-B", "-m", "loopgt", *args.split()],
        cwd=repo,
        env=env,
        capture_output=True,
        encoding="utf8",
    )
    store_json(
        out / (name + ".json"),
        dict(
            command=args,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        ),
    )
    if result.returncode != expected:
        raise RuntimeError(f"{name} failed. See {out}/{name}.json")
    return result.stdout


def stage():
    copy = shutil.copytree
    copy(src / "domains", repo / "domains", dirs_exist_ok=True)
    copy(src / "results", repo / "results", dirs_exist_ok=True)
    copy(src.parent / "lean/LoopGT", repo / "lean/LoopGT", dirs_exist_ok=True)
    notes = repo / "notes/sources"
    notes.mkdir(parents=True, exist_ok=True)
    with ZipFile(h / "packages/single-peer-paper-56f47fa.zip") as z:
        pdf = z.read("history/paper/minpi-lowdim/main.pdf")
    if (
        hashlib.sha256(pdf).hexdigest()
        != "c183b6414a7d4d7de3c68f5a46ff4fba982457b0c449f2e216f455f7242cee11"
    ):
        raise ValueError("Original PDF differs")
    (notes / "single-peer-original.pdf").write_bytes(pdf)
    shutil.copyfile(
        h / "research/fast_single/evidence-extension/all-405.csv",
        notes / "benchmark.csv",
    )


def migrate():
    path = repo / "results/benchmark_counts/sources.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["sources"][0]["uses"][0]["value"] = (
        "215 of 405 joint successes for sampled Single-peer and 152 for matched random."
    )
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def store_json(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def install_checker():
    pack = repo / "domains/single_peer"
    old = (base.parent / "native/domains/single_peer/checkers.py").read_text(
        encoding="utf-8"
    )
    extra = (base / "panel.py").read_text(encoding="utf-8")
    (pack / "checkers.py").write_text(
        old + "\n\n" + extra + '\nCHECKERS["panel_counts"] = panel_counts\n',
        encoding="utf-8",
    )
    cert = json.loads((base / "evidence/panel.json").read_text(encoding="utf-8"))
    store_json(pack / "fixtures/valid/v16.json", cert)
    for key, v in [
        ("joint_v16", 240),
        ("generated_group_rescues", 27),
        ("feasible_middle", 130),
        ("seed_new_losses", 0),
        ("full_retained", False),
    ]:
        store_json(
            pack / "fixtures/forged" / ("v16_" + key + ".json"),
            dict(cert, data={**cert["data"], key: v}),
        )
    records = [
        (
            "middle_window",
            "When an intermediate width can be selected",
            "For three distinct widths with positive increasing rewards and nonnegative gains, the intermediate branch has an open lower price endpoint and a closed upper one.",
            "LoopGT.SinglePeer.MiddleWindow.middleWindow",
            "selector.py, _choose",
        ),
        (
            "tail_energy",
            "Residual changes in the compressed tail model",
            "For nonzero target and pairwise orthogonal unit or omitted directions, normalized residual increases equal the corresponding fractions of response energy.",
            "LoopGT.SinglePeer.TailEnergy.tailEnergy",
            "group.c, orthogonalized group gain",
        ),
        (
            "v16_panel",
            "Decomposing the large-loss count on 426 configurations",
            "Against V8, large losses numbered 38 with V15, 31 after the gate alone and 3 with group assessment. All 28 additional rescues occurred on generated data.",
            None,
            "V16 ablation and source-stratified panel counts",
        ),
    ]
    for key, title, claim, theorem, place in records:
        path = repo / "results" / key
        template = "width_shrinkage" if theorem else "benchmark_counts"
        record = json.loads(
            (repo / "results" / template / "result.json").read_text(encoding="utf-8")
        )
        record.update(
            id=key,
            title=title,
            claim=claim,
            lean_theorem=theorem,
            result_class="property",
        )
        store_json(path / "result.json", record)
        source = dict(
            authors=["Thesis project"],
            title="Single-peer V16 implementation and evaluation",
            venue="Unpublished local experiment",
            year=2026,
            doi=None,
            arxiv=None,
            links=["http://127.0.0.1:8764/group.md"],
            read="quoted",
            note="Local experiment notes, code and tables. No publication or novelty claim.",
            uses=[dict(place=place, role="construction", value=None)],
        )
        store_json(path / "sources.json", {"sources": [source]})
        (path / "summary.md").write_text(
            "# " + title + "\n\n" + claim + "\n\nDraft. No human signoff.\n",
            encoding="utf-8",
        )
    store_json(repo / "results/v16_panel/panel.json", cert)


def audit(key, n):
    rows = json.loads(save(key, "audit single_peer --jobs 3"))["targets"]
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    if len(rows) != n or any(
        t["status"] != "proved" or t["literature_axioms"] or set(t["axioms"]) - allowed
        for t in rows
    ):
        raise ValueError("Unexpected theorem status or axioms")


def prepare():
    if git("rev-parse", "HEAD") != PIN or git("status", "--porcelain"):
        raise ValueError("Preparation requires the clean pinned upstream clone")
    save("domain", "new-domain single_peer --checkers")
    save("claim", "new-claim single_peer width_shrinkage")
    stage()
    save("selftest", "selftest single_peer")
    audit("audit", 4)
    migrate()
    for name in ("middle_window", "tail_energy"):
        save(name, "new-claim single_peer " + name)
    shutil.copytree(
        base / "claims",
        repo / "lean/LoopGT/Domains/SinglePeer/Claims",
        dirs_exist_ok=True,
    )
    for source in ["README.md", "selector.py", "group.c"]:
        target = "group.md" if source == "README.md" else source
        shutil.copyfile(
            h / "research/group_peer" / source, repo / "notes/sources" / target
        )
    e = h / "research/group_peer/evidence"
    dest = repo / "notes/sources/v16"
    dest.mkdir(parents=True, exist_ok=True)
    for f in PINS:
        srcdir = h / "research/lowdim/evidence" if f == "all-cases.csv" else e
        shutil.copyfile(srcdir / f, dest / f)

    install_checker()
    save("status", "status --write")
    # The calibration controller requires a clean checkout. Commit only the local
    # overlay to the disposable upstream clone. No changes to the thesis index.
    git("add", "--", *FILES)
    git(
        "-c",
        "user.name=Local LoopGT replay",
        "-c",
        "user.email=local@localhost",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "Stage local Single-peer and V16 audit",
    )


def check():
    if git("status", "--porcelain"):
        raise ValueError("Recheck requires a clean local clone")
    stats = recompute(repo / "notes/sources/v16")
    if (
        stats["counts"]
        != json.loads((base / "evidence/panel.json").read_text())["data"]
    ):
        raise ValueError("Count mismatch")
    save("selftest-all", "selftest single_peer")
    path = repo / "domains/single_peer/fixtures"
    for label, n, code in [("valid", 2, 0), ("forged", 9, 1)]:
        paths = sorted(
            p.relative_to(repo).as_posix() for p in (path / label).glob("*.json")
        )
        results = save(label + "-all", "verify " + " ".join(paths), code)
        rows = [json.loads(line) for line in results.splitlines()]
        if len(rows) != n or any(
            r["domain"] != "single_peer" or r["valid"] != (code == 0) for r in rows
        ):
            raise ValueError("Wrong certificate verdicts")
    audit("v16-audit", 6)
    result = save("calibration", "calibrate single_peer --deliver none")
    if "3 of 3 targets proved" not in result:
        raise ValueError("Incomplete calibration")
    save("levels", "levels")
    save("ledger", "status")
    save("lock", "freeze check")


def explorer(round_id):
    # A live independent agent must read the new prompt and return a new finding.
    prompt = "explore.txt" if round_id == 1 else f"explore{round_id}.txt"
    shutil.copyfile(base / prompt, repo / "notes/explore.txt")
    path = repo / "agents/backends.json"
    original = path.read_bytes()
    registry = json.loads(original)
    adapter = {
        "description": "Interactive file handoff to a separate Codex Explorer. No signoff.",
        "executable": sys.executable,
        "protocols": ["openai-responses"],
        "prompt": "stdin",
        "effort": {"levels": ["medium"], "default": "medium"},
        "report": None,
        "version": [
            "-I",
            "-B",
            "-X",
            "utf8",
            str(base / "explorer_bridge.py"),
            "--version",
        ],
        "user_config": ["environment"],
        "rules": [
            {
                "when": "always",
                "arguments": [
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    str(base / "explorer_bridge.py"),
                    "--effort",
                    "{effort}",
                ],
            },
            {"when": "auto", "arguments": ["--manual-handoff"]},
        ],
    }
    if "local-explorer" in registry["backends"]:
        raise ValueError("Already registered")
    registry["backends"]["local-explorer"] = adapter
    data = (json.dumps(registry, indent=2) + "\n").encode()
    path.write_bytes(data)
    try:
        args = "run --headless --permission auto --role explorer --backend local-explorer --task-file notes/explore.txt"
        save("explore", args)
    finally:
        if path.read_bytes() == data:
            path.write_bytes(original)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["prepare", "check", "explore"], default="check")
    p.add_argument("--round", type=int, choices=[1, 2, 3], default=1)
    args = p.parse_args()
    repo = args.checkout.resolve()
    out = args.out.resolve()
    if not out.is_relative_to((h / "results").resolve()):
        raise ValueError("Use a fresh path under history/results")
    if (
        git("remote", "get-url", "origin").lower()
        != "https://github.com/vectorsss/loopgt.git"
        or git("rev-parse", "refs/remotes/origin/main") != PIN
    ):
        raise ValueError("Wrong upstream revision")
    out.mkdir(parents=True, exist_ok=False)
    save("freeze", "freeze check")
    if args.mode == "prepare":
        prepare()
    if args.mode == "explore":
        explorer(args.round)
    else:
        check()
