"""Score 32 new uniform subsets at the paper width on all p>2048 main cases."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.wide_blocks.panels import KEY, bench, cases

HERE = Path(__file__).resolve().parent


def run():
    table = pd.read_csv(HERE.parent/'fast_single/evidence-extension/all-405.csv',
                        float_precision='round_trip').set_index(KEY)
    wide = table.loc[table.p.gt(2048)]
    records = []
    for case in cases(wide.index):
        item = wide.loc[case.key]
        for draw in range(32):
            rng = np.random.default_rng([20261205, int(item.case_id), draw])
            cols = np.sort(rng.choice(int(item.p), size=int(item.k_fast), replace=False))
            prediction, decision = case.predict(cols)
            records.append(dict(case_id=int(item.case_id), dataset=case.key[1], draw=draw,
                                k=len(cols), cols_sha=bench.digest(cols),
                                score=case.score(prediction, decision), sampled_score=item.score_fast))
    frame = pd.DataFrame(records).sort_values(['case_id', 'draw'])
    if set(frame.case_id) != set(wide.case_id) or not frame.groupby('case_id').size().eq(32).all():
        raise ValueError('Incomplete highest-dimension panel')
    frame.to_csv(HERE/'evidence/random-32.csv', index=False)
    grouped = frame.groupby('case_id').agg(sampled=('sampled_score', 'first'),
                                            median_random=('score', 'median'))
    diff = grouped.sampled - grouped.median_random
    print(f'{len(grouped)} configurations; above, tied, below median random: '
          f'{(diff > 1e-12).sum()}, {(diff.abs() <= 1e-12).sum()}, {(diff < -1e-12).sum()}')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
