"""Paired deployment of the paper rule, marginal controls and stability candidate.

Run two sequential, separate Python invocations with OUTPUT --process 1 then 2.
Use OUTPUT --summarize --out EVIDENCE to verify and export the measured clocks.
"""
import argparse
import csv
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from research.block_selection.fresh import fresh_cases
from research.fast_single import runner, selector, transfer
from research.pair_selection.benchmark import external_cases
from research.peer_crossover import runner as clock
from research.wide_blocks import panels
from research.wide_blocks.benchmark import compare_arrays


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / 'research/fast_single/evidence-extension/all-405.csv'
ABLATION = ROOT / 'research/fast_single/evidence/ablation-cases.csv'
TRANSFER = ROOT / 'results/minpi-study/fast-single-transfer-20261121b'
REPEATS = 3
QUALITY = ['k', 'score', *clock.HASHES]
META = ['panel', 'case_id', *panels.KEY, 'p', 'task', 'metric', 'n_train', 'n_test', *panels.HASHES]
FIELDS = [*META, 'process', 'repeat', 'position', 'arm', 'timed_arm', *QUALITY, 'select_ms', 'total_ms']
GROUPS = ['fast', 'marginal_fixed', 'marginal_own', 'stable', 'full', 'F_fast', 'random_fast', 'F_stable', 'random_stable']


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, float_precision='round_trip')


def cases(pending):
    frozen = read_csv(FROZEN).set_index(panels.KEY)
    main = frozen.loc[frozen.case_id.lt(387) & frozen.case_id.isin(pending)]
    for case in panels.cases(main.index):
        yield case, main.loc[case.key], 'main'
    extra = frozen.loc[frozen.case_id.ge(387) & frozen.case_id.isin(pending)]
    if not extra.empty:
        for item in [*external_cases(), *fresh_cases()]:
            if item.key in extra.index:
                row = extra.loc[item.key]
                case = panels.Case(item.key, item.X, item.y, item.Xt, item.truth, item.task,
                                   row.metric, FROZEN, 'training_means' if item.impute else '',
                                   item.predict, item.score)
                if panels.input_hashes(case) != tuple(row[list(panels.HASHES)]):
                    raise ValueError(f'Changed extension inputs at {item.key}')
                yield case, row, 'main'
    for i, (name, seed) in enumerate(transfer.REGISTRY):
        case_id = 405 + i
        if case_id in pending:
            row = json.loads((TRANSFER / f'input-{i:03d}.json').read_text(encoding='utf8'))
            case = transfer.case_for(name, seed)
            if (row['dataset'], row['seed']) != (name, seed) or panels.input_hashes(case) != tuple(row[k] for k in panels.HASHES):
                raise ValueError(f'Changed transfer inputs at {case.key}')
            row['case_id'] = case_id
            yield case, row, 'transfer'


def protocol():
    from research.peer_validation import greedy, marginal

    config = runner.protocol(REPEATS, selector)
    marginal.prepare()
    greedy.prepare()
    inputs = [Path(__file__), FROZEN, ABLATION, Path(transfer.__file__),
              *(file for files in transfer.FILES.values() for file in files)]
    for prefix in ('marginal', 'stable', 'greedy'):
        inputs.extend(p for p in HERE.glob(prefix + '*') if p.suffix in ('.py', '.c', '.h'))
    config['hashes'].update({p.relative_to(ROOT).as_posix(): panels.bench.checksum(p) for p in inputs})
    config.update(arms=GROUPS + ['greedy_rls'], repetitions=REPEATS,
                  greedy_eligibility='n_train * p**2 * responses <= 8000000',
                  fixed_width='Sampled single-peer K supplied before timing to marginal_fixed, greedy_rls, F_fast and random_fast; stable K to F_stable and random_stable.',
                  timing='Per-process per-case warm-up for each distinct arm, followed by three rotated orders; reverse each order in process 2. Timer includes selection, slicing, preprocessing, fitting and prediction. Scoring and output checks run outside the timer.')
    return config


def algorithms(case, fast_k):
    from research.peer_validation import greedy, marginal, stable

    methods = dict(fast=selector.select_fast, stable=stable.select_stable,
                   marginal_own=marginal.select_marginal,
                   marginal_fixed=partial(marginal.select_marginal, width=fast_k))
    if greedy.eligible(case.X, case.y, case.task):
        methods['greedy_rls'] = partial(greedy.select_greedy, width=fast_k)
    return methods


def measure(case, row, panel, old_marginal, process, folder):
    case_id = int(row['case_id'])
    meta = dict(zip(panels.KEY, case.key), panel=panel, case_id=case_id, p=row['p'],
                metric=row['metric'], task=row['task'], n_train=len(case.y), n_test=len(case.truth),
                **{column: row[column] for column in panels.HASHES})
    fast_k = int(row['k_fast'])
    # All fixed-width arms receive their budget before their own timer starts.
    methods = algorithms(case, fast_k)
    arms = GROUPS + (['greedy_rls'] if 'greedy_rls' in methods else [])
    widths = {'fast': fast_k}
    quality, refs, aliases, calls = {}, {}, {}, {}
    for arm in arms:
        alias = arm
        if arm.endswith('_stable') and widths['stable'] == fast_k:
            alias = arm.replace('_stable', '_fast')
        aliases[arm] = alias
        if alias != arm:
            continue
        if arm in methods:
            calls[arm] = partial(clock.deploy, case, 'single', None, methods[arm])
        else:
            k = widths.get(arm.partition('_')[2])
            calls[arm] = partial(clock.deploy, case, arm, k, None)
        arrays, _, _ = calls[arm]()
        cols, pred, decision = arrays
        if (len(cols) == 0 or len(cols) > case.X.shape[1] or not np.array_equal(np.unique(cols), cols)
                or cols[0] < 0 or cols[-1] >= case.X.shape[1]):
            raise ValueError(f'Invalid selected columns: {case.key}, {arm}')
        if arm in ('fast', 'marginal_fixed', 'greedy_rls') and len(cols) != fast_k:
            raise ValueError(f'Width mismatch: {case.key}, {arm}')
        if arm == 'stable':
            widths['stable'] = len(cols)
        if arm.startswith(('F_', 'random_')) and len(cols) != widths[arm.partition('_')[2]]:
            raise ValueError(f'Invalid control width: {case.key}, {arm}')
        stats = dict(k=len(cols), score=float(case.score(pred, decision)), **dict(zip(
            clock.HASHES, (panels.bench.digest(a) if a is not None else '' for a in arrays))))
        if not np.isfinite(stats['score']):
            raise ValueError(f'Nonfinite score: {case.key}, {arm}')
        published = row if arm in ('fast', 'full', 'F_fast', 'random_fast') else None
        label = arm
        if arm == 'marginal_fixed' and case_id in old_marginal.index:
            published, label = old_marginal.loc[case_id], 'marginal'
        if published is not None:
            for field in QUALITY:
                expected = published[f'{field}_{label}']
                agrees = (abs(stats[field] - expected) <= 2e-12) if field == 'score' else stats[field] == expected
                if not agrees:
                    raise ValueError(f'{case.key} {arm} {field}: {stats[field]} != archived {expected}')
        quality[arm], refs[arm] = stats, arrays
    name = f'case-{case_id:03d}.csv'
    if process == 2:
        previous = clock.read_quality(folder.parent / 'pass1' / name)
        current = {a: tuple(quality[physical][k] for k in QUALITY) for a, physical in aliases.items()}
        if current != previous:
            raise ValueError(f'Independent process predictions differ at {case.key}')
    order = np.random.default_rng([216712, *case.key[2:]]).permutation(list(calls))
    pending = folder / (name + '.tmp')
    with pending.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for rep in range(REPEATS):
            schedule = np.roll(order, rep * len(order) // REPEATS)
            for pos, arm in enumerate(schedule if process == 1 else schedule[::-1]):
                arrays, selection, total = calls[arm]()
                compare_arrays(arrays, refs[arm])
                if not 0 <= selection <= total or total <= 0:
                    raise ValueError(f'Invalid time: {case.key}, {arm}')
                for label, physical in aliases.items():
                    if physical == arm:
                        writer.writerow(dict(**meta, **quality[arm], arm=label, timed_arm=arm,
                                             process=process, repeat=rep, position=pos,
                                             select_ms=selection, total_ms=total))
    os.replace(pending, folder / name)


def now():
    return datetime.now(timezone.utc).isoformat()


def run(base, process):
    folder = base / f'pass{process}'
    folder.mkdir(parents=True, exist_ok=True)
    spec = protocol()
    manifest = base / 'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf8')) != spec:
            raise ValueError('Protocol changed; choose a fresh output directory')
    else:
        if process != 1:
            raise ValueError('First process required')
        manifest.write_text(json.dumps(spec, indent=2), encoding='utf8')
    if any(item['num_threads'] != 1 for item in threadpool_info()):
        raise ValueError('Single-threaded numerical libraries required')
    old = read_csv(ABLATION).set_index('case_id')
    pending = {i for i in range(417) if not (folder / f'case-{i:03d}.csv').exists()}
    trace = dict(pid=os.getpid(), started=now(), executable=sys.executable, threads=threadpool_info(),
                 pending=len(pending), process=process)
    receipt = folder / f'process-{os.getpid()}.json'
    receipt.write_text(json.dumps(trace, indent=2), encoding='utf8')
    seen = set()
    for case, row, panel in cases(pending):
        i = int(row['case_id'])
        if i in seen or i not in pending:
            raise ValueError(f'Unexpected case {i}')
        measure(case, row, panel, old, process, folder)
        seen.add(i)
        if len(seen) % 20 == 0:
            print(f'{now()} pass {process}: {len(seen)}/{len(pending)}, {case.key}', flush=True)
    if seen != pending:
        raise ValueError(f'Missing cases: {pending - seen}')
    trace.update(finished=now(), cases=len(seen))
    receipt.write_text(json.dumps(trace, indent=2), encoding='utf8')
    print(f'pass {process}: all 417 configurations complete', flush=True)


def summarize(base, out):
    frames, processes = [], []
    for process in (1, 2):
        folder = base / f'pass{process}'
        files = [folder / f'case-{i:03d}.csv' for i in range(417)]
        frames.extend(read_csv(path) for path in files)
        processes.extend(json.loads(p.read_text(encoding='utf8')) for p in sorted(folder.glob('process-*.json')))
    raw = pd.concat(frames, ignore_index=True)
    key = ['case_id', 'arm']
    if raw.duplicated(key + ['process', 'repeat']).any() or set(raw['repeat']) != set(range(REPEATS)):
        raise ValueError('Missing or repeated observations')
    if not raw.groupby(key, sort=False).size().eq(2 * REPEATS).all():
        raise ValueError('Incomplete set of clock readings')
    constants = raw[[*META, 'arm', *QUALITY]].drop_duplicates()
    if constants.duplicated(key).any() or len(constants['case_id'].unique()) != 417:
        raise ValueError('Case outputs or inputs differ between repetitions')
    times = raw.groupby(key + ['process'])[['select_ms', 'total_ms']].median().unstack()
    times.columns = [f'{name}{int(proc)}' for name, proc in times.columns]
    paired = constants.merge(times, on=key, validate='one_to_one').sort_values(key)
    if not paired.loc[paired.arm.isin(GROUPS)].groupby('case_id').size().eq(len(GROUPS)).all():
        raise ValueError('Missing arm')
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out/'paired.csv', index=False)
    raw[['case_id', 'arm', 'timed_arm', 'process', 'repeat', 'position', 'select_ms', 'total_ms']].to_csv(
        out/'raw-timings.csv.gz', index=False, compression={'method':'gzip', 'mtime':0})
    spec = json.loads((base/'protocol.json').read_text(encoding='utf8'))
    spec.update(processes=processes, cases=417, case_arms=len(paired), raw_rows=len(raw),
                exporter_sha256=panels.bench.checksum(Path(__file__)),
                paired_sha256=panels.bench.checksum(out/'paired.csv'), raw_sha256=panels.bench.checksum(out/'raw-timings.csv.gz'))
    (out/'protocol.json').write_text(json.dumps(spec, indent=2)+'\n', encoding='utf8')
    print(f'{len(paired)} case-method rows and {len(raw)} clock records')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--process', type=int, choices=(1,2))
    action.add_argument('--summarize', action='store_true')
    cli.add_argument('--out', type=Path, default=HERE/'evidence')
    args = cli.parse_args()
    if args.summarize:
        summarize(args.base, args.out)
    else:
        with threadpool_limits(limits=1):
            run(args.base, args.process)
