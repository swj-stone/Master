"""Count paired switches from one retrospective timing panel."""

import csv
import fractions
import hashlib
import io
import json
import pathlib
import platform

RUN = pathlib.Path(__file__).resolve().parents[1]
SOURCE = RUN.parents[1] / 'notes/sources/v16/paired.csv'
ARMS = ('v8', 'v16', 'marginal_fixed', 'marginal_v16', 'full')
KEYS = ('dataset', 'seed', 'train_sha', 'target_sha', 'test_sha', 'truth_sha',
        'p', 'metric')
EQUAL = ('k', 'cols_sha', 'score', 'pred_sha', 'decision_sha')
Row = dict[str, str]


def _hit(row: Row, full: Row, saving: int) -> bool:
    """Require reduced width, raw score retention and both time wins."""
    frac = fractions.Fraction
    loss = frac(full['score']) - frac(row['score'])
    return (int(row['k']) < int(row['p'])
            and loss <= frac('0.020000000001')
            and all(100 * frac(row[t]) < (100 - saving) * frac(full[t])
                    for t in ('total_ms1', 'total_ms2')))


def _summarize(pairs: list[tuple[int, bool, bool]]) -> dict:
    """Return a paired contingency table with discordant case identifiers."""
    gains = [i for i, a, b in pairs if a and not b]
    losses = [i for i, a, b in pairs if b and not a]
    return dict(n=len(pairs), v16=sum(a for _, a, _ in pairs),
                v8=sum(b for _, _, b in pairs),
                both=sum(a and b for _, a, b in pairs),
                neither=sum(not (a or b) for _, a, b in pairs),
                gained=len(gains), lost=len(losses), gained_ids=gains,
                lost_ids=losses, net=len(gains) - len(losses))


def main() -> None:
    """Validate matching and write exact counts for both thresholds.

    Raises:
        ValueError: If inputs, supports or predictions fail a check.
    """
    raw = SOURCE.read_bytes()
    data = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        arm = row['arm']
        if arm not in ARMS:
            continue
        key = int(row['case_id']), arm
        if key in data:
            raise ValueError(key)
        data[key] = row
    if set(data) != {(i, a) for i in range(426) for a in ARMS}:
        raise ValueError('Coverage mismatch')
    findings = dict(level='L5', review='draft', seed=None,
                    python=platform.python_version(),
                    source_sha256=hashlib.sha256(raw).hexdigest(),
                    score_loss_limit='0.020000000001',
                    same_support_and_matching_output_checks='exact text')
    for cutoff in (0, 10):
        panels = {k: [] for k in ('all', 'same', 'changed', 'control')}
        for i in range(426):
            b, a, d, c, f = (data[i, arm] for arm in ARMS)
            if any(x[k] != f[k] for x in (a, b, c, d) for k in KEYS):
                raise ValueError((i, 'input'))
            if c['k'] != a['k'] or d['k'] != b['k']:
                raise ValueError((i, 'width'))
            same = a['cols_sha'] == b['cols_sha']
            if same and any(a[k] != b[k] for k in EQUAL):
                raise ValueError((i, 'predictions'))
            pair = (i, _hit(a, f, cutoff), _hit(b, f, cutoff))
            panels['all'].append(pair)
            panels['same' if same else 'changed'].append(pair)
            if c['k'] == d['k']:
                if any(c[k] != d[k] for k in EQUAL):
                    raise ValueError((i, 'control'))
                panels['control'].append(
                    (i, _hit(c, f, cutoff), _hit(d, f, cutoff)))
        result = {k: _summarize(p) for k, p in panels.items()}
        for k, r in result.items():
            arms = ARMS[2:4] if k == 'control' else ARMS[:2]
            fields = ('score', 'total_ms1', 'total_ms2')
            i = r['gained_ids'][0]
            example = {a: {t: str(fractions.Fraction(data[i, a][t]))
                           for t in fields} for a in (*arms, 'full')}
            r['example'] = dict(case_id=i, measurements=example)
        findings[f'saving_gt_{cutoff}_pct'] = result
        for k, r in result.items():
            print(cutoff, k, {x: y for x, y in r.items()
                              if isinstance(y, int)})
    (RUN / 'finding.json').write_text(
        json.dumps(findings, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
