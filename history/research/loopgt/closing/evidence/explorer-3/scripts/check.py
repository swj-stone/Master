import collections
import csv
import decimal
import json
import pathlib

D = decimal.Decimal
EPS = D('1e-12')
ROOT = pathlib.Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'notes/sources/v16'
KEY = 'cohort dataset fold seed metric task p n_train n_test'.split()
HASHES = 'train_sha target_sha test_sha truth_sha'.split()


def _read(name: str) -> list[dict]:
    with (SOURCE / (name + '.csv')).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def _key(row: dict) -> tuple:
    return tuple(row[k] for k in KEY)


def _summarize(rows: list[dict]) -> dict:
    checked = [r for r in rows if r['checked'] == '1']
    delta = [D(r['v16']) - D(r['budget']) for r in checked]
    widths = [int(r['k_v16']) - int(r['k_budget']) for r in checked]
    assert all(k >= 0 for k in widths)
    result = dict(n=len(rows), checked=len(checked),
                  wtl=[sum(x > EPS for x in delta),
                       sum(abs(x) <= EPS for x in delta),
                       sum(x < -EPS for x in delta)],
                  changed=sum(k > 0 for k in widths), added=sum(widths))
    if delta:
        for which, value in [('best', max(delta)), ('worst', min(delta))]:
            r = checked[delta.index(value)]
            result[which] = [r['case_id'], r['dataset'], r['metric'], str(value)]
    for tol in ['0.005', '0.01', '0.02']:
        before, after = [
            {r['case_id'] for r in checked
             if D(r['v8']) - D(r[arm]) >= D(tol) - EPS}
            for arm in ['budget', 'v16']]
        result[tol] = dict(budget=len(before), v16=len(after),
                           recovered=sorted(before - after, key=int),
                           new=sorted(after - before, key=int))
    return result


def main() -> None:
    """Compare untimed ablations by provenance, retaining unmatched cases."""
    cases = {_key(r): r for r in _read('all-cases')}
    paired = {(r['arm'], r['case_id']): r for r in _read('paired')}
    audit = _read('audit')
    assert len(cases) == 387 and len(paired) == 426 * 24
    assert len(audit) == len({r['case_id'] for r in audit}) == 426
    assert sum(r['dataset'] == 'null' for r in audit) == 5
    groups = collections.defaultdict(list)
    sources = collections.defaultdict(list)
    for r in audit:
        case = r['case_id']
        p = paired['v16', case]
        for arm in ['v8', 'v15', 'v16']:
            ref = paired[arm, case]
            assert _key(ref) == _key(p)
            assert abs(D(r[arm]) - D(ref['score'])) <= EPS
            assert r['k_' + arm] == ref['k']
        assert all(r[k] == p[k] for k in r.keys() & p.keys())
        if r['checked'] == '0':
            assert abs(D(r['v16']) - D(r['budget'])) <= EPS
            assert r['k_v16'] == r['k_budget']
        meta = cases.pop(_key(p), None)
        if meta:
            assert all(p[k] == meta[k] for k in HASHES)
            groups[meta['source_kind']].append(r)
            sources[(meta['source_kind'], meta['source'])].append(r)
        else:
            groups['additional'].append(r)
            sources[('additional', p['dataset'])].append(r)
    assert not cases and len(groups['additional']) == 39
    groups['all'] = audit
    summary = {k: _summarize(v) for k, v in groups.items()}
    print(json.dumps(summary))
    result = dict(trust='L5', review='draft', groups=summary, by_source={
        '/'.join(k): _summarize(v) for k, v in sources.items()})
    out = pathlib.Path(__file__).resolve().parents[1] / 'finding.json'
    out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
