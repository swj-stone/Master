"""Validate the released data using only files in the paper folder."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
M = ["peer", "automatic", "matched", "F_fixed", "random_fixed", "full"]


def read(name):
    return pd.read_csv(BASE / name, keep_default_na=False, float_precision="round_trip")


def check_bounds():
    """Evaluate the integer cases of Proposition 1 without floating-point powers."""
    widths = []
    for p in range(33, 43):
        t = (3 * p + 1) // 2
        k = p - (p - 1) ** t // p ** (t - 1)
        widths.append(k)
        assert 37 * k <= 30 * p
    assert widths == [26, 27, 28, 29, 30, 30, 31, 32, 33, 33]
    assert 1 - np.exp(-65 / 42) + 1 / 43 < 30 / 37
    for r, old, new in [(5, 5, 5), (6, 5, 6)]:

        def ceiling(t):
            return r - (r - 1) ** t // r ** (t - 1)

        assert ceiling((3 * r + 1) // 2) == old
        assert ceiling((3 * (r + 1) + 1) // 2) == new


def check_comparisons(b, wide):
    a, m, full = b["peer"], b["matched"], b["full"]
    same = a.cols_sha == m.cols_sha
    assert same.sum() == 199 and a.pred_sha[same].equals(m.pred_sha[same])
    both = a.safe & m.safe
    assert (both.sum(), (a.safe & ~m.safe).sum(), (m.safe & ~a.safe).sum()) == (
        278,
        21,
        12,
    )
    assert [
        (both & u & v).sum() for u in [a.fast, ~a.fast] for v in [m.fast, ~m.fast]
    ] == [230, 3, 17, 28]
    assert (a.joint & ~m.safe).sum() == 17 and (m.joint & ~a.safe).sum() == 11
    assert np.isclose(full.total_ms[both & ~a.fast & m.fast].median(), 2.4046)
    assert np.isclose((a.select_ms - m.select_ms).median(), 0.101)
    for threshold, target in [(0, (161, 157)), (0.02, (250, 258)), (0.05, (278, 297))]:
        counts = tuple(
            (x.fast & x.reduced & (x.loss <= threshold + 1e-12)).sum() for x in [a, m]
        )
        assert counts == target
    t1, t2 = a.total_ms1 < full.total_ms1, a.total_ms2 < full.total_ms2
    assert (sum(t1 != t2), sum(a.safe & t1), sum(a.safe & t2)) == (27, 257, 260)
    for mask, expected in [
        (a.n_train >= 5000, {"gas": 4, "har": 2, "supercon": 1}),
        (a.p > 2048, {"turkish_mail": -3, "imdb": -1, "cornell_polarity": -1}),
    ]:
        direction = a.joint.astype(int) - m.joint.astype(int)
        diff = direction[mask & (direction != 0)]
        assert diff.groupby(a.dataset).sum().to_dict() == expected
        assert len(diff) == sum(map(abs, expected.values()))
    own = b["automatic"]
    assert [(m.k < own.k).sum(), (m.k > own.k).sum(), (m.k == own.k).sum()] == [
        184,
        163,
        79,
    ]
    assert (m.cols_sha == own.cols_sha).sum() == 79
    assert [
        (m.score > own.score + 1e-12).sum(),
        (m.score < own.score - 1e-12).sum(),
    ] == [176, 142]
    cap = wide[wide.p >= wide.sketch_size]
    ceiling = np.ceil(cap.u.astype(float))
    assert (len(cap), cap.cap.astype(float).sum(), (ceiling > cap.k).sum()) == (
        133,
        108,
        106,
    )
    assert ceiling.sum() == 221530 and cap.k.sum() == 105560
    other = wide[wide.p < wide.sketch_size]
    d = np.ceil(other.d.astype(float))
    assert ((other.k > d).sum(), (other.k < d).sum(), (other.k == d).sum()) == (
        165,
        44,
        7,
    )
    assert (d.median(), other.k.median()) == (37, 49)
    for col, median, n in [("low", 62, 216), ("high", 79, 247)]:
        assert wide["width_" + col].astype(float).median() == median
        assert (
            sum(
                full.score.loc[wide.index] - wide["score_" + col].astype(float)
                <= 0.02 + 1e-12
            )
            == n
        )
    changes = wide[wide.exchanged > 0]
    delta = a.score.loc[changes.index] - changes.initial_score.astype(float)
    assert (len(changes), (delta > 1e-12).sum(), (delta < -1e-12).sum()) == (70, 38, 32)
    print("Verified width bounds, time comparisons, and exchange diagnostics.")


def check():
    check_bounds()
    results, times = read("results.csv"), read("timings.csv.gz")
    summary = read("comparisons.csv")
    audit = read("diagnostics.csv")
    assert len(results) == 2700 and len(times) == 16200 and len(audit) == 450
    keys = ["study", "case_id", "arm"]
    assert set(results.arm) == set(times.arm) == set(summary.arm) == set(M)
    assert not times.duplicated(keys + ["process", "repeat"]).any()
    assert not times.duplicated(
        ["study", "case_id", "process", "repeat", "position"]
    ).any()
    assert (
        times.total_ms.gt(0).all() and times.select_ms.between(0, times.total_ms).all()
    )
    assert not results.duplicated(keys).any()
    for col in ("select_ms", "total_ms"):
        piv = times.groupby(keys + ["process"])[col].median().unstack()
        expected = results.set_index(keys).loc[piv.index]
        np.testing.assert_array_equal(piv, expected[[col + "1", col + "2"]])
        np.testing.assert_array_equal(piv.mean(axis=1), expected[col])
    for study, n in [("development", 426), ("additional", 24)]:
        a = results[results.study == study]
        b = {key: a[a.arm == key].set_index("case_id").sort_index() for key in M}
        full, peer = b["full"], b["peer"]
        assert full.index.tolist() == list(range(n)) and (full.k == full.p).all()
        hashes = ["train_sha", "target_sha", "test_sha", "truth_sha"]
        first = full.drop_duplicates(hashes).index
        counts = [int(b[key].loc[first, "joint"].sum()) for key in M]
        if study == "development":
            assert full.dataset.nunique() == 95
            assert (len(first), counts) == (332, [196, 190, 207, 112, 116, 0])
        else:
            repeats = full[full.duplicated(hashes, keep=False)]
            assert repeats.dataset.value_counts().to_dict() == {"landsat": 3, "spectf": 3}
            assert (len(first), counts) == (20, [8, 8, 10, 4, 8, 0])
        print(study, len(first), "distinct inputs, joint counts", dict(zip(M, counts)))
        checks = audit[audit.study == study].set_index("case_id").sort_index()
        for col in ("dataset", "k", "p"):
            assert np.array_equal(checks[col], peer[col])
        subset = checks[checks.p > 32]
        assert (subset.ref_k.astype(float) == subset.k).all()
        assert subset.ref_same.astype(str).eq("True").all()
        assert (37 * subset.k <= 30 * subset.p).all() and (
            subset.active.astype(float) > 0
        ).all()
        print(
            study,
            len(subset),
            "wide cases,",
            (subset.ref_same.astype(str) == "True").sum(),
            "matching sets",
        )
        if study == "development":
            check_comparisons(b, subset)
        else:
            assert np.isclose((subset.k / subset.p).max(), 29 / 36)
        for key, frame in b.items():
            assert frame.index.equals(full.index)
            for col in ("train_sha", "target_sha", "test_sha", "truth_sha"):
                assert np.array_equal(frame[col], full[col])
            if key in ("matched", "F_fixed", "random_fixed"):
                assert np.array_equal(frame.k, peer.k)
            diff = full.score - frame.score
            assert np.array_equal(diff, frame.loss)
            within = (frame.k < frame.p) & (diff <= 0.02 + 1e-12)
            ratio = np.maximum(
                frame.total_ms1 / full.total_ms1, frame.total_ms2 / full.total_ms2
            )
            flags = {
                "safe": within,
                "fast": ratio < 1,
                "joint": within & (ratio < 1),
                "strict": within & (ratio < 0.9),
            }
            row = summary[
                (summary.study == study)
                & (summary.group == "all")
                & (summary.arm == key)
            ].iloc[0]
            for col, values in flags.items():
                assert np.array_equal(values, frame[col]) and values.sum() == row[col]
            assert np.isclose(row.sum_ms, frame.total_ms.sum(), rtol=1e-12)
            assert np.isclose(row.sum_selection, frame.select_ms.sum(), rtol=1e-12)
            print(
                key,
                int(within.sum()),
                int(frame.joint.sum()),
                int(frame.strict.sum()),
                round(frame.total_ms.sum(), 2),
            )


if __name__ == "__main__":
    check()
