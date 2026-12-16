"""Exact checks of the recorded V16 benchmark. Also loaded by the LoopGT domain."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal as D
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median

PINS = {
    "protocol.json": "4a94790f2f1da85c4f91b73fd24aa479740935a0743fe1996ee6abc61ff4d9c7",
    "paired.csv": "79e765c56b0052be03911339198a65e6682ddb93ade0145f3524206012c77c31",
    "raw-timings.csv.gz": "c9f5688934199647d38271500517909d68e13a6aba765d45c80c984dfffd9255",
    "audit.csv": "84d42758444ef945afe06b6e7ba8299d53555512c8181d0a95d1974124f0ce3f",
    "stability.csv": "052396b16a6612159ab048474f912516a71d9d0bda22561d912ff50369cae5de",
    "all-cases.csv": "979795ec4532260bef260b827efc1e13e9e24837cf188ebf86a0d706cb93ec95",
}
TOL = D("1e-12")
DELTA = D("0.02")
KEYS = "cohort dataset fold seed train_sha target_sha test_sha truth_sha".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(folder, name):
    raw = (folder / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINS[name], f"Unexpected bytes in {name}")
    if name.endswith("json"):
        return json.loads(raw)
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def timings(folder, rows):
    """Rebuild paired medians from the two reversed, three-rotation schedules."""
    protocol = load(folder, "protocol.json")
    arms = set(protocol["arms"])
    require(len(arms) == 24 and len(rows) == 426, "Invalid panel shape")
    require(all(set(items) == arms for items in rows.values()), "Incomplete method grid")
    slots, order = {}, {}
    for r in load(folder, "raw-timings.csv.gz"):
        i, proc, rep, pos = map(int, (r["case_id"], r["process"], r["repeat"], r["position"]))
        arm = r["arm"]
        key = (i, arm, proc, rep)
        sel, total = D(r["select_ms"]), D(r["total_ms"])
        require(key not in slots and arm == r["timed_arm"] and 0 <= sel <= total and total > 0,
                "Inconsistent timer record")
        slots[key] = (sel, total)
        order[i, proc, rep, pos] = arm
    require(len(slots) == len(order) == 61344, "Incomplete timings")
    for i, methods in rows.items():
        for proc in (1, 2):
            for rep in range(3):
                for j in range(24):
                    pos = j if proc == 1 else 23-j
                    require(order[i, proc, rep, pos] == order[i, 1, 0, (j-8*rep) % 24],
                            "Unexpected rotation")
            for arm, row in methods.items():
                for k, field in enumerate(("select_ms", "total_ms")):
                    mid = median(slots[i, arm, proc, rep][k] for rep in range(3))
                    require(mid == D(row[field+str(proc)]), f"Incorrect median {i}/{arm}")
    return len(slots)


def faster(a, b, scale=D(1)):
    return all(D(a[f"total_ms{j}"]) < scale*D(b[f"total_ms{j}"]) for j in (1, 2))


def ms(r, key="total_ms"):
    return (D(r[key+"1"])+D(r[key+"2"]))/2


def large_loss(reference, score):
    return D(reference) - D(score) >= DELTA - TOL


def window(a):
    # Use the stored decimal gains as rationals. Bypass rows never enter this function.
    d = int(a["offered"])
    small, big = Fraction(a["reward_half"]), Fraction(a["reward_all"])
    weak, both = Fraction(a["gain_half"]), Fraction(a["gain_all"])
    strong = both-weak
    require(d >= 2 and 0 < small < big and 0 <= weak <= both, "Outside three-way hypotheses")
    lower, upper = weak/small, strong/(big-small)
    possible = lower < upper
    current = lower < 1 <= upper
    chosen = max(((0, 0), (small-weak, -(d//2)), (big-both, -d)))
    require(-chosen[1] == int(a["deleted"]) and current == (-chosen[1] == d//2),
            "Price window disagrees with recorded selection")
    return possible, current


def recompute(folder):
    methods = defaultdict(dict)
    for r in load(folder, "paired.csv"):
        group = methods[int(r["case_id"])]
        require(r["arm"] not in group, "Duplicate arm")
        group[r["arm"]] = r
    audit = load(folder, "audit.csv")
    sources = load(folder, "all-cases.csv")
    require(len(sources) == 387 and len(audit) == 426 and set(methods) == set(range(426)),
            "Incomplete cases")
    counts = Counter(cases=len(audit), timers=timings(folder, methods))
    details, families, saved, by_source = [], {}, defaultdict(D), defaultdict(Counter)
    for i, a in enumerate(audit):
        m = methods[i]
        x, y, z, full = (m[k] for k in ("v16", "v15", "v8", "full"))
        require(i == int(a["case_id"]) and a["dataset"] == x["dataset"], "Mismatched audit")
        require(all(all(r[k] == x[k] for k in KEYS + ["p", "panel"]) for r in m.values()),
                "Methods used different inputs")
        family = "additional"
        if i < len(sources):
            require(all(sources[i][k] == x[k] for k in KEYS), "Source join failed")
            family = sources[i]["source_kind"]
        families[i] = family
        p, k = int(x["p"]), int(x["k"])
        require(int(y["k"]) <= k <= int(z["k"]) <= p == int(full["k"]), "Unnested widths")
        require(all(x["k"] == m[k0]["k"] for k0 in ("F_v16", "random_v16", "marginal_v16")),
                "Unequal comparator widths")
        require(all(D(a[v]) == D(m[v]["score"]) for v in ("v8", "v15", "v16", "full")),
                "Ablation source scores differ")
        for arm, r in m.items():
            eligible = int(r["k"]) < p and D(full["score"])-D(r["score"]) <= DELTA+TOL
            counts["joint_"+arm] += eligible and faster(r, full)
            counts["strict_"+arm] += eligible and faster(r, full, D("0.9"))
        checked = int(a["checked"])
        before, gate, after = [large_loss(a["v8"], a[k0]) for k0 in ("v15", "budget", "v16")]
        require(D(a["budget"]) == D(a["v15" if checked else "restore"]), "Gate mismatch")
        possible, middle = window(a) if checked else (False, False)
        row = dict(cases=1, offered=int(a["offered"]) > 0, checked=checked,
                   large_v15=before, large_gate=gate, large_v16=after,
                   gate_rescues=before and not gate, group_rescues=gate and not after,
                   group_new_losses=after and not gate, feasible_middle=possible, middle=middle,
                   middle_wins=middle and D(a["v16"])-D(a["binary"]) > TOL,
                   middle_losses=middle and D(a["binary"])-D(a["v16"]) > TOL)
        by_source[family].update(row)
        counts.update({k0: v for k0, v in row.items() if k0 != "cases"})
        counts["generated_group_rescues"] += family == "generated" and row["group_rescues"]
        counts["full_retained"] += k == p
        counts["v16_faster_v8"] += faster(x, z)
        counts["v8_faster_v16"] += faster(z, x)
        counts["v16_faster_matched"] += faster(x, m["marginal_v16"])
        counts["matched_faster_v16"] += faster(m["marginal_v16"], x)
        saved[x["dataset"]] += ms(z)-ms(x)
        details.append(dict(case_id=i, dataset=x["dataset"], source=family,
                            **{k0: int(v) for k0, v in row.items() if k0 != "cases"}))
    counts["names_faster"] = sum(t > 0 for t in saved.values())
    counts["names_slower"] = sum(t < 0 for t in saved.values())
    seeds = load(folder, "stability.csv")
    seen = set()
    for r in seeds:
        i, seed = int(r["case_id"]), int(r["seed"])
        require((i, seed) not in seen and r["dataset"] == audit[i]["dataset"], "Seed mismatch")
        seen.add((i, seed))
        if r["score_v8"]:
            before, after = [large_loss(r["score_v8"], r[k]) for k in ("score_v15", "score_v16")]
        else:
            require(r["cols_v8"] == r["cols_v15"] == r["cols_v16"] != ""
                    and r["score_v15"] == r["score_v16"] == ""
                    and D(r["v16_vs_v8"]) == D(r["v15_vs_v8"]) == 0, "Unscored seed differs")
            before = after = False
            counts["seed_same_support_unscored"] += 1
        recovered = before and not after and r["checked"] == "1"
        counts["seed_v15"] += before
        counts["seed_v16"] += after
        counts["seed_checked_rescues"] += recovered
        counts["seed_generated_checked_rescues"] += recovered and families[i] == "generated"
        counts["seed_new_losses"] += after and not before
    require(len(seen) == 2656 and len({i for i, _ in seen}) == 332 and
            {s for _, s in seen} == set(range(863001, 863009)), "Seed grid incomplete")
    def totals(excluded):
        return {arm: str(sum(ms(m[arm]) for m in methods.values()
                             if m[arm]["dataset"] not in excluded)) for arm in methods[0]}
    return dict(counts=counts, by_source=by_source, details=details, saved_ms=saved,
                all_ms=totals(set()), without_isolet_ms=totals({"isolet"}),
                without_two_ms=totals({"isolet", "gisette"}))


def panel_counts(claim):
    if not isinstance(claim, dict) or any(type(v) is not int for v in claim.values()):
        return False, "All reported counts must be integers"
    try:
        folder = Path(__file__).resolve().parents[2] / "notes/sources/v16"
        calculated = dict(recompute(folder)["counts"])
        if claim.keys() != calculated.keys():
            return False, "Missing or additional counts"
        wrong = [k for k, value in calculated.items() if claim[k] != value]
        return (False, f"Wrong counts {wrong}") if wrong else (True, "All V16 counts agree")
    except (ValueError, OSError, KeyError, ArithmeticError) as exc:
        return False, str(exc)
