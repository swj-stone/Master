"""Isolation and integrity tests using temporary synthetic data only."""

import json
from hashlib import sha256

import dispatch_fit as driver
import numpy as np
import pandas as pd
import pytest


def test_redaction_independent_of_test_values():
    fold = np.arange(27) % 5
    y = np.arange(len(fold), dtype=float)
    changed = y.copy()
    changed[fold == 3] = np.nan
    safe = driver.masked_labels(y, fold, 3)
    np.testing.assert_array_equal(safe, driver.masked_labels(changed, fold, 3))
    np.testing.assert_array_equal(safe[fold != 3], y[fold != 3])
    assert not safe[fold == 3].any()


def test_phases_on_synthetic_data(tmp_path, monkeypatch):
    """A separate fixture using the eight-column binary preparation path."""
    name, fold = "breast_cancer", 0
    filename = f"{name}-{fold}.json"
    for attribute in ("BASE", "CACHE", "GROUPS"):
        folder = tmp_path / attribute
        folder.mkdir()
        monkeypatch.setattr(driver, attribute, folder)
    monkeypatch.setattr(driver, "ALL", {filename})
    base = driver.BASE
    for folder in ("validation", "external", "decisions", "meta", "test_meta"):
        (base / folder).mkdir()
    (base / "PLAN.md").write_text("synthetic fixture")
    plan_hash = driver.digest(base / "PLAN.md")
    rng = np.random.default_rng(731)
    features = pd.DataFrame(rng.normal(size=(200, 8)), columns=list("abcdefgh"))
    y = np.arange(200) % 2
    folds = np.arange(200) % 5
    data = (features, y, folds)
    parts, units, labels = driver.prepare(name, *data, fold, 8)
    x = parts["fit"][0]
    center = x.mean(axis=0)
    gram = (x - center).T @ (x - center)
    z, pc = driver.projections(parts, gram, center)
    prior = dict(
        labels=labels,
        columns=units,
        groups=[[c] for c in labels],
        pca=pc,
        score_metadata=dict(fit_median=float(np.median(z["fit"]))),
        folds_sha256=sha256(folds.astype("uint8").tobytes()).hexdigest(),
    )
    driver.write(driver.GROUPS / filename, prior)
    # Poison the synthetic held-out labels. Fitting must still succeed.
    hidden = y.astype(float)
    hidden[folds == fold] = np.nan
    driver.fit(name, fold, (features, hidden, folds), plan_hash)
    path = driver.CACHE / f"{name}-{fold}.npz"
    with np.load(path, allow_pickle=False) as cache:
        assert set(cache.files) == {"predictions", "ids", "z"}
        assert cache["predictions"].shape == (256, 40, 1)
        assert np.isfinite(cache["predictions"]).all()
    assert not (base / "external" / filename).exists()
    with pytest.raises(FileNotFoundError):
        driver.require_lock(base)
    driver.write(base / "lock.json", {"hashes": {}})
    with pytest.raises(ValueError, match="decision files"):
        driver.require_lock(base)
    chosen = base / "decisions" / filename
    fixture = dict(
        dataset=name,
        fold=fold,
        plan=plan_hash,
        validation=driver.digest(base / "validation" / filename),
    )
    decision_hash = driver.write(chosen, fixture)
    driver.write(base / "lock.json", {"hashes": {filename: decision_hash}})
    locked = driver.require_lock(base)
    driver.external(name, fold, data, locked)
    table = json.loads((base / "external" / filename).read_bytes())["regimes"]
    driver.check_tables(table)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="predictions changed"):
        driver.external(name, fold, data, locked)
    driver.write(chosen, {"fixture": False})
    with pytest.raises(ValueError, match="decision changed"):
        driver.require_lock(base)
