"""Lock fixed-size decisions from the previous discovery-only tables and fit rankings."""

from hashlib import sha256
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1] / "analysis"
OUT = ROOT / "all_metrics"
BASE = ROOT / "index"
N = 8
FULL = 255
EPS = 1e-12
LABELS = {
    "minpi": "原 MinPI",
    "neg_width": "全阈值宽度",
    "min_delta": "最小连续边际",
    "shapley": "Shapley",
    "banzhaf": "Banzhaf",
    "loo": "留一法",
    "order0": "零阶之和",
    "order1": "一阶之和",
    "bound": "新成对上界 C",
    "joint": "直接最小化联合损失",
    "best6": "直接选最佳六组",
    "f_score": "单变量 F",
    "mi": "互信息",
    "ridge_coef": "岭系数",
    "extra_trees": "ExtraTrees",
    "sfs": "前向选择",
    "anchor": "锚点 MinPI",
    "no_penalty": "锚点无惩罚",
    "single_quota": "锚点单阈值",
    "max_drop": "锚点最大降幅",
    "random": "随机",
    "full": "保留全部八组",
}


def select(p, rec):
    if p["labels"] != rec["labels"] or len(set(rec["labels"])) != 8:
        raise ValueError("panel labels")
    selected = dict(p["selected"])
    for method, order in rec["orders"].items():
        if sorted(order) != list(range(N)) or method in selected:
            raise ValueError("bad extra order")
        selected[method] = [sum(1 << i for i in order[6:])]
    six = {FULL ^ int(s): v for s, v in p["scores"].items() if int(s).bit_count() == 6}
    best = max(six.values())
    selected["best6"] = sorted(d for d, v in six.items() if v >= best - EPS)
    if len(six) != 28 or set(selected) != set(LABELS) - {"full"}:
        raise ValueError("missing methods or pairs")
    if not all(
        d and len(set(d)) == len(d) and set(d) <= six.keys() for d in selected.values()
    ):
        raise ValueError("bad deletion choice")
    selected["full"] = [0]
    return {m: selected[m] for m in LABELS}


def main():
    rows = []
    raw = (OUT / "orders.json").read_bytes()
    records = json.loads(raw)
    keys = {(r["dataset"], r["fold"]) for r in records}
    if len(keys) != len(records) or len(keys) != 50:
        raise ValueError("bad rotation keys")
    for rec in records:
        name, f = rec["dataset"], rec["fold"]
        src = (BASE / name / str(f) / "plan.json").read_bytes()
        p = json.loads(src)
        assert (p["dataset"], p["fold"]) == (name, f)
        rows.append(
            dict(
                dataset=name,
                fold=f,
                labels=p["labels"],
                plan_sha256=sha256(src).hexdigest(),
                orders_sha256=sha256(raw).hexdigest(),
                selected=select(p, rec),
            )
        )
    (OUT / "choices.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        len(rows), "rotations,", len(LABELS) - 1, "paired choices plus the full panel"
    )


if __name__ == "__main__":
    main()
