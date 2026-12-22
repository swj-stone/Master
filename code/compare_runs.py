"""Compare two complete result trees byte for byte, excluding runtime metadata."""

from argparse import ArgumentParser
from pathlib import Path
import json
import hashlib
from verify import verify, ROOT


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT / "analysis" / "runs")
    args = parser.parse_args()
    left, right = args.reference.resolve(), args.replay.resolve()
    if left == right:
        parser.error("two distinct result roots are required")
    counts = verify(left)
    if counts != verify(right):
        raise ValueError("inconsistent audit totals")
    hashes = {}
    for item in sorted(left.glob("*/*/*")):
        if item.name not in ("plan.json", "outcomes.json", "folds.bin"):
            continue
        path = item.relative_to(left)
        data = item.read_bytes()
        if data != (right / path).read_bytes():
            raise ValueError(f"changed: {path}")
        hashes[path.as_posix()] = hashlib.sha256(data).hexdigest()
    if len(hashes) != 270:
        raise ValueError("unexpected file count")
    print(
        json.dumps(
            dict(verified=counts, identical_files=len(hashes), sha256=hashes), indent=2
        )
    )


if __name__ == "__main__":
    main()
