"""Independent Gaussian ridge experiments. No policy decisions or comparisons."""

import hashlib
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "analysis" / "regret"
START = {"independent": 731100, "substitutes": 731200}
N = 8
BASE = np.array([1.0, 0.0, 0.75, 0.0, 0.5, 0.0, 0.25, 0.0])
CHECK_MASKS = (0, 1, 16, 45, 85, 132, 170, 254, 255)
VALIDATION = ("dataset", "fold", "n", "task", "first", "second", "var_y")


def sample(design, seed):
    # Child generators keep the permutation and each of the three samples separate.
    perm, fit, first, second = np.random.default_rng(seed).spawn(4)
    order = perm.permutation(N)
    rho = {"independent": 0.0, "substitutes": 0.95}[design]
    original = np.kron(np.eye(4), [[1.0, rho], [rho, 1.0]])
    cov = original[np.ix_(order, order)]
    beta = BASE[order]
    factor = np.linalg.cholesky(cov)

    def draw(generator, rows):
        x = generator.standard_normal((rows, N)) @ factor.T
        return x, x @ beta + generator.standard_normal(rows)

    return beta, cov, draw(fit, 128), draw(first, 64), draw(second, 64)


def fit_all(x, y):
    """Row m is the zero-padded fit for mask m, with bit zero indexing column zero."""
    gram, target = x.T @ x + np.eye(N), x.T @ y
    weights = np.zeros((1 << N, N))
    for mask in range(1, 1 << N):
        cols = [j for j in range(N) if mask & (1 << j)]
        weights[mask, cols] = np.linalg.solve(gram[np.ix_(cols, cols)], target[cols])
    return weights


def simulate(design, seed):
    beta, cov, (x, y), (a, u), (b, v) = sample(design, seed)
    var_y = float(1.0 + beta @ cov @ beta)
    weights = fit_all(x, y)
    sse1 = np.square(u[:, None] - a @ weights.T).sum(axis=0)
    sse2 = np.square(v[:, None] - b @ weights.T).sum(axis=0)
    diff = weights - beta
    risk = 1.0 + np.sum((diff @ cov) * diff, axis=1)
    values = np.stack(
        (
            1 - sse1 / (64 * var_y),
            1 - sse2 / (64 * var_y),
            1 - risk / var_y,
            (sse1 + sse2) / 128,
        ),
        axis=1,
    )
    if var_y != 2.875 or not np.isfinite(values).all() or values[0, 2] != 0:
        raise ValueError(f"Invalid simulation for {design}-{seed}")

    # Independent augmented least squares. Population error is recomputed
    # by the four correlated blocks instead of matrix multiplication.
    err = np.zeros(5)
    for m in CHECK_MASKS:
        cols = [j for j in range(N) if (m >> j) & 1]
        k = len(cols)
        w = np.zeros(N)
        if k:
            augmented = np.vstack((x[:, cols], np.eye(k)))
            w[cols] = np.linalg.lstsq(augmented, np.r_[y, np.zeros(k)], rcond=None)[0]
        e1, e2 = u - a @ w, v - b @ w
        d = beta - w
        total = 1 + sum(d**2)
        total += 2 * sum(d[i] * d[j] * cov[i, j] for i in range(N) for j in range(i))
        ref = [
            1 - np.mean(e1**2) / var_y,
            1 - np.mean(e2**2) / var_y,
            1 - total / var_y,
            np.mean(np.r_[e1, e2] ** 2),
        ]
        err = np.maximum(err, np.r_[max(abs(w - weights[m])), abs(ref - values[m])])
    if not np.all(err < 1e-11):
        raise ArithmeticError(f"Reference fit mismatch for {design}-{seed}")
    table = dict(
        dataset=design,
        fold=seed,
        n=N,
        task="regression",
        first=values[:, 0].tolist(),
        second=values[:, 1].tolist(),
        population=values[:, 2].tolist(),
        mse=values[:, 3].tolist(),
        var_y=var_y,
        beta=beta.tolist(),
        cov=cov.tolist(),
    )
    return table, err


def write(path, record):
    payload = (
        json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    path.write_bytes(payload)
    if json.loads(path.read_bytes()) != record:
        raise IOError(f"Readback failed for {path}")
    return hashlib.sha256(payload).hexdigest()


def main():
    for folder in ("simulation", "validation"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    errors = np.zeros(5)
    checks = {}
    for design, start in START.items():
        for seed in range(start, start + 100):
            filename = f"{design}-{seed}.json"
            table, err = simulate(design, seed)
            errors = np.maximum(errors, err)
            public = {key: table[key] for key in VALIDATION}
            checks[filename] = {
                "simulation": write(OUT / "simulation" / filename, table),
                "validation": write(OUT / "validation" / filename, public),
            }
    report = dict(
        numpy=np.__version__,
        seeds={key: [s, s + 99] for key, s in START.items()},
        generator="default_rng(seed).spawn(4): permutation, fit, first, second",
        sample_sizes=[128, 64, 64],
        penalty=1,
        intercept=False,
        standardized=False,
        clipped=False,
        tables=len(checks),
        masks_per_table=1 << N,
        pooled_mse="(first SSE + second SSE)/128",
        validation_fields=VALIDATION,
        reference="augmented least squares with direct residual and risk calculation",
        checked_masks=CHECK_MASKS,
        reference_fits=len(checks) * len(CHECK_MASKS),
        max_abs_error=dict(
            zip(
                ("weights", "first", "second", "population", "mse"),
                errors.tolist(),
                strict=True,
            )
        ),
        tolerance=1e-11,
        files_sha256=checks,
    )
    report["validation_fields"] = list(VALIDATION)
    report["checked_masks"] = list(CHECK_MASKS)
    write(OUT / "sim_checks.json", report)
    print(
        {
            k: report[k]
            for k in ("tables", "masks_per_table", "reference_fits", "max_abs_error")
        }
    )


if __name__ == "__main__":
    main()
