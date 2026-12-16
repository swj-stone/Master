"""Build the manuscript and offline replication archives from an audited checkout."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "paper/minpi-lowdim/final"
PANELS = ("validated", "confirmation")
SOURCES = """
final_check/__init__.py final_check/selector.py final_check/vote.c
final_check/replay_simulations.py final_check/replay_predictions.py
final_check/replay_receipt.json final_check/summarize.py
final_check/benchmark.py final_check/independent.py
final_check/lean/SharpWidth.lean final_check/lean/replay.ps1 final_check/lean/README.md
peer_crossover/all_peers.c peer_crossover/single.py
lowdim/build_native.py lowdim/method.py lowdim/native_votes.c
fast_single/selector.py fast_single/panel_votes.c
selective_peer/__init__.py selective_peer/selector.py selective_peer/kernels.c
fused_peer/__init__.py fused_peer/selector.py fused_peer/fused.c
bounded_peer/width.c residual_peer/residual.c
peer_validation/marginal.c peer_validation/marginal.py
""".split()


def checksum(data):
    return sha256(data).hexdigest()


def manifest(files):
    return "".join(
        f"{checksum(files[name])}  {name}\n" for name in sorted(files, key=str.lower)
    ).encode()


def pack(path, files):
    """Write a deterministic ZIP and compare every member before replacing the old one."""
    tmp = path.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w") as archive:
        for name in sorted(files):
            archive.writestr(
                ZipInfo(name, (2026, 12, 16, 0, 0, 0)), files[name], ZIP_DEFLATED
            )
    with ZipFile(tmp) as archive:
        if set(archive.namelist()) != set(files) or any(
            archive.read(name) != data for name, data in files.items()
        ):
            raise ValueError(f"Bad archive {path}")
    tmp.replace(path)
    print(path.name, len(files), checksum(path.read_bytes()))


def records(folder):
    info = json.loads((folder / "protocol.json").read_text(encoding="utf8"))
    for key in ("selector.py", "vote.c", "benchmark.py"):
        if (
            checksum((HERE / key).read_bytes())
            != info["files"][f"research/final_check/{key}"]
        ):
            raise ValueError(f"Source mismatch in {folder.name}: {key}")
    for process in info["processes"]:
        process.pop("pid", None)
        for library in process["threads"]:
            library.pop("filepath", None)
    yield "protocol.json", (json.dumps(info, indent=2) + "\n").encode()
    for name in (
        "paired.csv",
        "clocks.csv.gz",
        "audit.csv",
        "comparisons.csv",
        "cluster.csv",
    ):
        data = (folder / name).read_bytes()
        if name in info["digests"] and checksum(data) != info["digests"][name]:
            raise ValueError(f"Changed measurements in {folder.name}: {name}")
        yield name, data


def build():
    paper = {
        p.relative_to(PAPER).as_posix(): p.read_bytes()
        for pattern in (
            "*.tex",
            "*.py",
            "*.csv",
            "*.csv.gz",
            "README.md",
            "main.pdf",
            "tables/*.tex",
            "figures/*.pdf",
        )
        for p in PAPER.glob(pattern)
    }
    receipt = json.loads((HERE / "replay_receipt.json").read_text(encoding="utf8"))
    if (
        receipt["status"] != "passed"
        or checksum(paper["results.csv"]) != receipt["release_sha256"]
        or checksum((HERE / "replay_predictions.py").read_bytes())
        != receipt["replay_sha256"]
    ):
        raise ValueError("The full replay receipt does not match this release")
    paper["SHA256SUMS.txt"] = manifest(paper)
    bundle = {"README.md": (HERE / "replication.md").read_bytes()}
    for name, data in paper.items():
        bundle[(PAPER / name).relative_to(ROOT).as_posix()] = data
    for name in SOURCES:
        bundle["research/" + name] = (ROOT / "research" / name).read_bytes()
    index = "research/loopgt/closing/evidence/source-cases.csv"
    labels = pd.read_csv(
        ROOT / index, keep_default_na=False, usecols=["case_id", "dataset", "source"]
    )
    if labels.case_id.tolist() != list(range(426)):
        raise ValueError("Incomplete development source labels")
    bundle[index] = labels.to_csv(index=False, lineterminator="\n").encode()
    for folder in PANELS:
        for name, data in records(HERE / folder):
            bundle[f"research/final_check/{folder}/{name}"] = data
    bundle["SHA256SUMS.txt"] = manifest(bundle)
    (PAPER / "SHA256SUMS.txt").write_bytes(paper["SHA256SUMS.txt"])
    pack(PAPER / "single-peer-manuscript.zip", paper)
    pack(PAPER.parent / "single-peer-replication.zip", bundle)


if __name__ == "__main__":
    build()
