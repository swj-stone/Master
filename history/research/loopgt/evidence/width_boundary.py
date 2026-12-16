"""Reproduce the floating-point ceiling example using the published selector.

Run from history/: .\\thesis-python.ps1 -m research.loopgt.evidence.width_boundary
A different summation implementation may round the quotient differently.
"""

import json
import platform
from fractions import Fraction
from hashlib import sha256

import numpy as np

from research.fast_single import ablation, selector
from research.single_reproduction import paper_evidence as paper


def report():
    # The three nonzero columns all have unit population variance and mean zero.
    z = np.array([-1.0, 1.0, -1.0, 1.0])
    matrix = np.zeros((4, 33))
    matrix[:, :3] = z[:, None]
    response = np.array([0.0, 0.0, 0.0, 1.0])
    selected, info = selector.select_fast(matrix, response, task="regression", seed=4)
    scores = info["rank"]
    b = info["null_scale"]
    assert np.all(info["peers"] >= 3)
    assert scores[0] > 0 and np.all(scores[:3] == scores[0]) and np.all(scores[3:] == 0)

    # All three gains, and b, are 8/9 in the exact standardized regression problem.
    # Any vector with exactly three equal positive components has effective width 3.
    exact_score = Fraction(8, 9)
    exact_weight = exact_score**2 / (exact_score + Fraction(8, 9))
    exact = (3 * exact_weight)**2 / (3 * exact_weight**2)
    assert exact == 3

    scaled = scores / scores.max()
    reliability = np.divide(scores, scores + b, out=np.zeros_like(scores), where=scores > 0)
    weights = scaled * reliability
    raw = float(scaled.sum()**2 / (scaled @ scaled))
    adjusted = float(weights.sum()**2 / (weights @ weights))
    k_raw = ablation.raw_width(scores)
    assert k_raw == min(matrix.shape[1], int(np.ceil(raw)))
    assert len(selected) == min(matrix.shape[1], int(np.ceil(adjusted)))

    source = paper.EVIDENCE / "evidence/ablation-cases.csv"
    archive = paper.read(source)
    assert len(archive) == 331 and (archive.p > 32).all()
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": [platform.system(), platform.machine()],
        "input": {"n": 4, "p": 33, "seed": 4, "response": response.tolist(),
                  "first_three_columns_each": z.tolist(), "remaining_columns": "zero"},
        "zero_based_peers": info["peers"].tolist(),
        "exact_positive_scores": str(exact_score),
        "exact_adjusted_positive_weights": str(exact_weight),
        "exact_effective_width_before_and_after": int(exact),
        "binary64_positive_score": float(scores[0]),
        "binary64_null_reference": float(b),
        "binary64_raw_before_ceiling": raw,
        "binary64_adjusted_before_ceiling": adjusted,
        "unadjusted_k": k_raw,
        "deployed_k": len(selected),
        "deployed_indices_zero_based": selected.tolist(),
        "archived_benchmark_at_fixed_ranking": {
            "wider_configurations": len(archive),
            "smaller": int((archive.k_fast < archive.k_unadjusted).sum()),
            "equal": int((archive.k_fast == archive.k_unadjusted).sum()),
            "larger": int((archive.k_fast > archive.k_unadjusted).sum()),
            "csv_sha256": sha256(source.read_bytes()).hexdigest(),
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))

