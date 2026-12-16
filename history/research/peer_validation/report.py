"""Summarize within-configuration comparisons from the fresh paired clocks."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
EPS = 1e-12
PAIRS = [
    ('fast', 'marginal_fixed'), ('fast', 'marginal_own'), ('fast', 'greedy_rls'),
    ('stable', 'fast'), ('stable', 'marginal_own'), ('stable', 'F_stable'),
    ('stable', 'random_stable'), ('fast', 'F_fast'), ('fast', 'random_fast'),
]


def time_ratio(a, b, clock='total'):
    return np.maximum(a[f'{clock}_ms1'] / b[f'{clock}_ms1'],
                      a[f'{clock}_ms2'] / b[f'{clock}_ms2'])


def breakdown(index):
    main = index.panel.eq('main')
    yield 'main', main
    yield 'transfer', ~main
    yield 'p<=32', main & index.p.le(32)
    yield 'p>32', main & index.p.gt(32)
    yield 'p>2048', main & index.p.gt(2048)
    yield 'wide-regression', main & index.p.gt(32) & index.task.eq('regression')
    for task in ('binary', 'multiclass', 'regression'):
        yield f'main/{task}', main & index.task.eq(task)
    for cohort in index.loc[main, 'cohort'].unique():
        yield f'cohort/{cohort}', main & index.cohort.eq(cohort)
    for (panel, data), group in index.groupby(['panel', 'dataset']):
        yield f'{panel}/dataset/{data}', index.index.isin(group.index)


def compare(arm_a, arm_b, full):
    ids = arm_a.index.intersection(arm_b.index)
    a, b, ref = arm_a.loc[ids], arm_b.loc[ids], full.loc[ids]
    gain = a.score - b.score
    loss = ref.score - a.score
    ratio = time_ratio(a, b)
    reduced = a.k < a.p
    both = reduced & (time_ratio(a, ref) < 1)
    identical = a.cols_sha.eq(b.cols_sha)
    wins, ties = gain.gt(EPS), gain.abs().le(EPS)
    return dict(n=len(a), same_support=int(identical.sum()), same_k=int(a.k.eq(b.k).sum()),
                k_less=int(a.k.lt(b.k).sum()), k_more=int(a.k.gt(b.k).sum()),
                median_retained=a.k.div(a.p).median(), median_k=a.k.median(),
                score_wins=int(wins.sum()), score_ties=int(ties.sum()), score_losses=int(gain.lt(-EPS).sum()),
                gain_002=int(gain.ge(.02-EPS).sum()), loss_002=int(gain.le(-.02+EPS).sum()),
                median_score_gain=gain.median() if a.metric.nunique()==1 else np.nan,
                median_loss_full=loss.median() if a.metric.nunique()==1 else np.nan,
                p90_loss_full=loss.quantile(.9) if a.metric.nunique()==1 else np.nan,
                faster=int(ratio.lt(1).sum()), slower_both=int(time_ratio(b, a).lt(1).sum()),
                higher_faster=int((wins & ratio.lt(1)).sum()), median_time_ratio=ratio.median(),
                median_selection_ratio=time_ratio(a, b, 'select').median() if (b.select_ms1.gt(0) & b.select_ms2.gt(0)).all() else np.nan,
                median_select_ms=((a.select_ms1+a.select_ms2)/2).median(),
                median_total_ms=((a.total_ms1+a.total_ms2)/2).median(), reduced=int(reduced.sum()),
                reduced_faster_full=int(both.sum()), joint_full=int((both & loss.le(.02+EPS)).sum()))


def summarize(folder):
    rows = pd.read_csv(folder/'paired.csv', float_precision='round_trip', keep_default_na=False)
    arms = {key: group.set_index('case_id').sort_index() for key, group in rows.groupby('arm')}
    full = arms['full']
    if len(full) != 417 or full.index.has_duplicates:
        raise ValueError('Expected 405 main and 12 transfer configurations')
    comparisons = PAIRS + [(arm, 'full') for arm in arms if arm != 'full']
    output = []
    for scope, mask in breakdown(full):
        ids = full.loc[mask].index
        ref = full.loc[ids]
        for name_a, name_b in comparisons:
            a = arms[name_a].loc[arms[name_a].index.intersection(ids)]
            b = arms[name_b].loc[arms[name_b].index.intersection(ids)]
            if len(a.index.intersection(b.index)):
                output.append(dict(scope=scope, method=name_a, comparator=name_b, **compare(a, b, ref)))
    pd.DataFrame(output).to_csv(folder/'comparison.csv', index=False)
    # Input combinations with several selection seeds or predictors get total
    # weight one here. This is a descriptive sensitivity check, not a CI.
    weighted = []
    ids = full.index[full.panel.eq('main')]
    ref = full.loc[ids]
    inputs = ['train_sha', 'target_sha', 'test_sha', 'truth_sha']
    for name in ('fast', 'marginal_fixed', 'marginal_own', 'stable', 'F_fast', 'random_fast'):
        arm = arms[name].loc[ids]
        indicator = (arm.k.lt(arm.p) & time_ratio(arm, ref).lt(1)
                     & (ref.score - arm.score).le(.02 + EPS))
        grouped = arm[inputs].assign(success=indicator).groupby(inputs).success.mean()
        weighted.append(dict(method=name, configurations=len(ids), input_combinations=len(grouped),
                             per_configuration=indicator.mean(), per_input_combination=grouped.mean()))
    pd.DataFrame(weighted).to_csv(folder/'input-weighting.csv', index=False)
    # This archived quality-only arm uses the original peer panel and raw weights.
    # Pair it with the new variant to isolate the change beyond removing shrinkage.
    original = pd.read_csv(HERE.parent/'fast_single/evidence/ablation-cases.csv',
                           float_precision='round_trip').set_index('case_id')
    paired = arms['stable'].loc[original.index]
    if len(paired) != 331 or not (paired.p.to_numpy() == original.p.to_numpy()).all():
        raise ValueError('Ablation does not match the wider benchmark')
    bridge = paired[['cohort','dataset','fold','seed','metric','p','k','score','cols_sha']].copy()
    for field in ('k', 'score', 'cols_sha'):
        bridge[f'{field}_original_unadjusted'] = original[f'{field}_unadjusted']
    bridge['same_support'] = bridge.cols_sha.eq(bridge.cols_sha_original_unadjusted)
    bridge['score_delta'] = bridge.score - bridge.score_original_unadjusted
    bridge.to_csv(folder/'width-components.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'evidence')
    summarize(parser.parse_args().evidence)
