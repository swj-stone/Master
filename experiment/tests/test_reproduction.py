"""Check input acquisition, baseline alignment and reproducible paper tables."""

from hashlib import sha256
from itertools import combinations
from types import SimpleNamespace
from zipfile import ZipFile

import pandas as pd
import pytest
import yaml

from experiment import run
from experiment.benchmarks import prepare_data
from experiment.benchmarks.protocol import check_panel_alignment
from experiment.reports.quota import _quota_choices, iter_locked_panels
from experiment.simulations import run_sim_a_seed, summarize_references


def test_prepare_data_checks_csv_before_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "RAW_SIX", ("abalone",))
    monkeypatch.setattr(prepare_data, "STATSMODELS_FOUR", {})
    csv = b"Rings\r\n7\r\n"
    spec = {"raw_path": "data/raw/abalone.csv", "raw_sha256": sha256(csv).hexdigest()}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/abalone.yaml").write_text(yaml.safe_dump({"dataset": spec}))
    dest = tmp_path / spec["raw_path"]

    monkeypatch.setattr(prepare_data, "_raw_frame", lambda name: pd.DataFrame({"Rings": [9]}))
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_data.prepare_data(tmp_path)
    assert not dest.exists()
    monkeypatch.setattr(prepare_data, "_raw_frame", lambda name: pd.DataFrame({"Rings": [7]}))
    prepare_data.prepare_data(tmp_path)
    assert dest.read_bytes() == csv

    monkeypatch.setattr(prepare_data, "_raw_frame", lambda name: pytest.fail("unexpected download"))
    prepare_data.prepare_data(tmp_path)
    dest.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_data.prepare_data(tmp_path)
    assert dest.read_bytes() == b"modified"


def test_prepare_data_resumes_at_the_first_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "RAW_SIX", ("a", "b"))
    monkeypatch.setattr(prepare_data, "STATSMODELS_FOUR", {})
    (tmp_path / "configs").mkdir()
    for name in ("a", "b"):
        digest = sha256(b"x\r\n1\r\n").hexdigest()
        spec = {"raw_path": f"data/raw/{name}.csv", "raw_sha256": digest}
        (tmp_path / f"configs/{name}.yaml").write_text(yaml.safe_dump({"dataset": spec}))
    calls = []

    def fetch(name):
        calls.append(name)
        if calls == ["a", "b"]:
            raise TimeoutError
        return pd.DataFrame({"x": [1]})

    monkeypatch.setattr(prepare_data, "_raw_frame", fetch)
    with pytest.raises(TimeoutError):
        prepare_data.prepare_data(tmp_path)
    prepare_data.prepare_data(tmp_path)
    assert calls == ["a", "b", "b"]


def test_prepare_data_matches_statsmodels_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "RAW_SIX", ())
    prepare_data.prepare_data(tmp_path)
    for name, (_, expected) in prepare_data.STATSMODELS_FOUR.items():
        data = tmp_path / "data/statsmodels/datasets" / name / f"{name}.csv"
        assert sha256(data.read_bytes()).hexdigest() == expected


def test_quota_preserves_all_pair_ties():
    pairs = sorted((1 << i) | (1 << j) for i, j in combinations(range(8), 2))
    choices = _quota_choices([0.5] * 256, [0.5] * 256)
    assert len(choices) == 6
    assert all(selected == pairs for selected in choices.values())


def test_supplementary_rejects_modified_lock(tmp_path):
    (tmp_path / "lock.json").write_bytes(b"{}")
    (tmp_path / "lock.sha256").write_text(sha256(b"other").hexdigest())
    with pytest.raises(ValueError, match="checksum"):
        list(iter_locked_panels(tmp_path, tmp_path))


def test_cross_reference_reuses_the_paired_simulation():
    references = []
    for seed in (900000, 900001):
        per_seed = []
        main = run_sim_a_seed(seed, (0.95,), reference_rows=per_seed)
        costs = {row["metric"]: row["all"] for row in main}
        for row in per_seed:
            if row["target"] == "G":
                assert row["G_all"] == pytest.approx(costs[row["metric"]], abs=1e-12)
        references.extend(per_seed)
    summary = summarize_references(references)
    assert len(summary) == 6
    for row in summary:
        assert row["wins"] + row["ties"] + row["losses"] == row["n"] == 2
        assert row["H_minus_G"] == pytest.approx(row["H_all"] - row["G_all"])


def test_verify_results_checks_the_archive_and_flags_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "RESULT_DIR", tmp_path)
    monkeypatch.setattr(run, "PUBLISHED_TABLES", ("example",))
    (tmp_path / "paper").mkdir()
    table = tmp_path / "paper/example.tex"
    table.write_bytes(b"All & 8.62\r\n")
    with ZipFile(tmp_path / "experiment_results.zip", "w") as archive:
        archive.writestr("paper_assets/example.tex", "All & 8.62\n")
    run.verify_results()
    table.write_bytes(b"All & 9.27\n")
    with pytest.raises(SystemExit, match="differs"):
        run.verify_results()
    monkeypatch.setattr(run, "PUBLISHED_TABLES", ("absent",))
    with pytest.raises(SystemExit, match="Missing"):
        run.verify_results()


@pytest.mark.parametrize("field,other,reason", [
    ("folds_sha256", "another split", "fold assignments"),
    ("group_names", [["y"], ["x"]], "feature groups"),
    ("fit_median", 0.8, "cohort cutoff"),
])
def test_external_rejects_an_incompatible_panel(field, other, reason):
    meta = dict(folds_sha256="original", group_names=[["x"], ["y"]], fit_median=0.5)
    panel = SimpleNamespace(task_id="example", fold_id=0, **meta)
    check_panel_alignment(panel, meta)
    with pytest.raises(ValueError, match=reason):
        check_panel_alignment(panel, {**meta, field: other})


def test_external_reference_and_published_rows_are_checked_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "RESULT_DIR", tmp_path)
    monkeypatch.setattr(run, "PUBLISHED_TABLES", ("external-baselines",))
    for folder, value in [("paper", "10.09"), ("experiment/tests/fixtures", "9.45")]:
        directory = tmp_path / folder
        directory.mkdir(parents=True)
        (directory / "external-baselines.tex").write_text(value, encoding="utf-8")
    with ZipFile(tmp_path / "experiment_results.zip", "w") as archive:
        archive.writestr("paper_assets/external-baselines.tex", "9.45")
    run.verify_results()
    with pytest.raises(SystemExit, match="differs from paper"):
        run.verify_results(published=True)
    with ZipFile(tmp_path / "experiment_results.zip", "w") as archive:
        archive.writestr("paper_assets/external-baselines.tex", "9.46")
    with pytest.raises(SystemExit, match="differs from experiment/tests/fixtures"):
        run.verify_results()
