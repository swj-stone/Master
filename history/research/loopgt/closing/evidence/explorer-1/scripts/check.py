"""Check a fixed partition on disjoint blocks of identical rational rows."""

import fractions
import json
import pathlib

Q = fractions.Fraction


def _dot(x: list, y: list) -> Q:
    return sum((Q(a) * b for a, b in zip(x, y, strict=True)), Q(0))


def main() -> None:
    """Save the exact arrays and the observed losses for this partition."""
    data = {}
    for repeats in (1, 96):
        u = [-1, -1, 1, 1] * repeats
        v = [-1, 1, -1, 1] * repeats
        pairs = list(zip(u, v))
        columns = [u, [a + b for a, b in pairs], [2*a + b for a, b in pairs],
                   [a*b for a, b in pairs]]
        y = [7*a - 9*b for a, b in pairs]
        assert all(sum(x) == 0 for x in columns + [y])
        # Unit scaling on A and C divides the product by the A sum of squares.
        slopes = [_dot(x, y) / _dot(x, x) for x in columns]
        assert slopes == [7, -1, 1, 0]
        r, h1, h2, low = [[a*b for b in x] for a, x in zip(slopes, columns)]
        high = [a+b for a, b in zip(h1, h2)]
        residual = [a-b*_dot(high, r)/_dot(r, r) for a, b in zip(high, r)]
        assert high == u and not any(residual) and not any(low)
        # Give the raw tail columns separate coefficients.
        assert [-25*a + 16*b for a, b in zip(*columns[1:3])] == y
        error = [a-b for a, b in zip(y, r)]
        assert _dot(error, u) == 0
        delta = _dot(error, error) / _dot(y, y)
        assert delta == Q(81, 130)
        data = dict(columns_R_H1_H2_L=[x[:4] for x in columns], y=y[:4],
                    repeats_per_block=[1, 96], blocks=['A', 'C'],
                    slopes=list(map(str, slopes)), compressed_gain=0,
                    raw_H_coefficients=[-25, 16], raw_relative_gain=str(delta),
                    trust='L5', review='draft', scope='fixed partition')
        print(len(y), 'rows in each block, proxy gain 0, raw gain', delta)
    output = pathlib.Path(__file__).resolve().parents[1] / 'finding.json'
    output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
