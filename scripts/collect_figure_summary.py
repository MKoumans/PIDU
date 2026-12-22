"""Collect MAPE, precision/recall and inference times into outputs/fig-summary/figure_summary_data.csv."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from pidu.hub import RELEASED_CHECKPOINT, released_checkpoint_name  # noqa: E402
from research.analysis import metrics as fm  # noqa: E402
from research.analysis.utils import runs_dir  # noqa: E402

FIG, TIMINGS = ROOT / 'outputs' / 'fig-summary', ROOT / 'paper' / 'timings'
TRF = {'TRF (unit)': 'baseline', 'TRF (random)': 'random', 'TRF (noisy)': 'noisy'}
NETS = {'CNN': 'CNN', 'DU': 'DU', 'PIDU (ours)': 'PIDU'}
NET_SPLIT = {1: 'test_test', 2: 'test_exp'}
NET_DATASET = {1: ROOT / 'data/datasets/usecase1/case1_test_n2_10_nwsn.npz',
               2: ROOT / 'data/datasets/usecase2/case2_experimental.npz'}
NET_SYSTEMS = {1: ('system1',), 2: ('system1', 'system2')}
TRF_RUNS = {c: runs_dir(c) for c in (1, 2)}
TIME_COLS = ['time_b1_ms', 'time_b1_std_ms', 'time_batch_ms', 'time_batch_std_ms']
RUNS = {c: (1, RELEASED_CHECKPOINT[c]) for c in (1, 2)}


def _summ(m, prec, rec):
    return dict(mape_mean=np.nanmean(m), mape_std=np.nanstd(m),
                precision=np.mean(prec), recall=np.mean(rec),
                precision_std=np.std(prec) if len(prec) > 1 else np.nan,
                recall_std=np.std(rec) if len(rec) > 1 else np.nan)


def _pick_times(df, batch_size: int, aggregate: bool, err: str) -> dict:
    row = {}
    for bs, key in ((1, 'time_b1'), (batch_size, 'time_batch')):
        sub = df[df['batch_size'] == bs]
        if sub.empty or (not aggregate and len(sub) != 1):
            raise SystemExit(f'{err} at batch size {bs}')
        row[f'{key}_ms'] = sub['mean_ms'].mean() if aggregate else sub['mean_ms'].iloc[0]
        row[f'{key}_std_ms'] = sub['mean_ms'].std(ddof=0) if aggregate else sub['std_ms'].iloc[0]
    return row


def run_dir(root: Path, prefix: str, seed, case: int) -> Path:
    trail, ckpt = RUNS[case]
    return root / (f'loss_{prefix}_{seed}_best_{trail:03d}' if ckpt == 'best' else f'loss_{prefix}_{seed}_{trail:03d}')


N_SEEDS = 8  # seeds per network in the paper


def common_seeds(root: Path, split: str, case: int) -> list[int]:
    """Seeds 0..N_SEEDS-1, after checking that every network has an export for each of them."""
    missing = [str(run_dir(root, p, s, case) / split / 'last_unfold.xlsx')
               for p in NETS.values() for s in range(N_SEEDS)
               if not (run_dir(root, p, s, case) / split / 'last_unfold.xlsx').exists()]
    if missing:
        raise SystemExit(f'Case {case}: {len(missing)} network exports missing, e.g. {missing[:3]}; '
                         f'download them with: python -m pidu.hub download --what runs --usecase {case}')
    return list(range(N_SEEDS))


def timing_set_times(timings: Path, case: int, label: str, batch_size: int) -> dict:
    if label in TRF:
        t = pd.read_csv(timings / f'trf_case{case}_{TRF[label]}.csv')['total_time_ms']
        return dict(time_b1_ms=t.mean(), time_b1_std_ms=t.std(ddof=0), time_batch_ms=np.nan, time_batch_std_ms=np.nan)
    name = Path(released_checkpoint_name(case, NETS[label])).stem
    nn = pd.read_csv(timings / f'nn_case{case}.csv')
    sub = nn[nn['method'] == name]
    if sub.empty:
        sub = nn[nn['method'] == f'{name}-best']
    return _pick_times(sub, batch_size, False, f'nn_case{case}.csv lacks {name}')


def network_rows(case: int, batch_size: int, tol: float, seeds=None, run_timings=True) -> dict:
    root = TRF_RUNS[case]
    seeds = list(seeds) if seeds else common_seeds(root, NET_SPLIT[case], case)
    print(f'Case {case}: seeds {seeds}')
    timing = pd.read_csv(FIG / f'timing_case{case}.csv') if run_timings else None
    out = {}
    for label, prefix in NETS.items():
        res = [fm.network_result(run_dir(root, prefix, s, case) / NET_SPLIT[case], NET_DATASET[case], tol, NET_SYSTEMS[case])
               for s in seeds]
        row = _summ([np.nanmean(r.mape_per_spectrum) for r in res],
                    [r.tp / r.n_pred for r in res], [r.tp / r.n_gt for r in res])
        row.update(n_seeds=len(seeds), mape_unit='percent')
        if timing is not None:
            t = timing[timing['method'].isin([f'{prefix}-seed{s}' for s in seeds])]
            if t['method'].nunique() != len(seeds):
                raise SystemExit(f'timing_case{case}.csv lacks checkpoints {prefix}-seed<i> for seeds {seeds}')
            row.update(_pick_times(t, batch_size, True, f'timing_case{case}.csv lacks {prefix}'))
        out[label] = row
    return out


def trf_row(case: int, scheme: str, tol: float):
    run = TRF_RUNS[case] / f'loss_lma_{scheme}'
    split, t_csv = next(iter(sorted(run.glob('test_*/gt.xlsx'))), None), run / 'timing_per_sample.csv'
    missing = [str(p) for p, ok in ((run / 'test_*/gt.xlsx', split is not None), (t_csv, t_csv.exists())) if not ok]
    if missing:
        raise SystemExit(f'TRF run {run} is incomplete, missing: {", ".join(missing)}. '
                         f'Download it with: python -m pidu.hub download --what lma --usecase {case}')
    n_expected = len(np.load(NET_DATASET[case], allow_pickle=True)['data_x_sys_tr_system1'])
    r = fm.trf_result(split.parent, tol)
    if len(r.mape_per_spectrum) < n_expected:
        raise SystemExit(f'TRF run {split.parent} covers {len(r.mape_per_spectrum)} of {n_expected} spectra')
    t = pd.read_csv(t_csv)['total_time_ms']
    return dict(**_summ(r.mape_per_spectrum, [r.tp / max(r.n_pred, 1)], [r.tp / r.n_gt]), n_seeds=1,
                mape_unit='percent', time_b1_ms=t.mean(), time_b1_std_ms=t.std(ddof=0),
                time_batch_ms=np.nan, time_batch_std_ms=np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--trail', type=int, nargs=2, default=[1, 1], metavar=('CASE1', 'CASE2'))
    ap.add_argument('--checkpoint', nargs=2, default=[RELEASED_CHECKPOINT[1], RELEASED_CHECKPOINT[2]],
                    choices=['last', 'best'], metavar=('CASE1', 'CASE2'))
    ap.add_argument('--tol', type=float, default=0.2)
    ap.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'fig-summary' / 'figure_summary_data.csv')
    ap.add_argument('--timings', default=str(TIMINGS))
    ap.add_argument('--timings-only', action='store_true')
    a = ap.parse_args()
    RUNS.update({c: (t, k) for c, t, k in zip((1, 2), a.trail, a.checkpoint)})
    print('Network runs (trail, checkpoint) per case:', RUNS)
    timings = None if a.timings == 'runs' else Path(a.timings)

    if a.timings_only:
        if timings is None:
            raise SystemExit('--timings-only needs a timing set directory')
        src = a.out if a.out.exists() else ROOT / 'scripts' / 'figure_summary_data.csv'
        lines = src.read_text().splitlines(keepends=True)
        df = pd.read_csv(src, comment='#')
        for i, r in df.iterrows():
            for k, v in timing_set_times(timings, r['case'], r['method'], int(r['batch_size'])).items():
                df.at[i, k] = v
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(''.join(l for l in lines if l.startswith('#')) + df.to_csv(index=False))
        print(df[['case', 'method', *TIME_COLS]].to_string())
        return

    rows = []
    for case in (1, 2):
        nets = network_rows(case, a.batch_size, a.tol, a.seeds, run_timings=timings is None)
        for label in [*TRF, *NETS]:
            new = nets[label] if label in NETS else trf_row(case, TRF[label], a.tol)
            if timings is not None:
                new.update(timing_set_times(timings, case, label, a.batch_size))
            rows.append(dict(case=case, method=label, **new, batch_size=a.batch_size, tol=a.tol, source='runs'))
    df = pd.DataFrame(rows)
    header = ('# Generated by scripts/collect_figure_summary.py. mape_*: percent; time_*: ms per spectrum; '
              'time_batch_*: batch_size spectra per call.\n')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(header + df.to_csv(index=False))
    print(df.to_string())


if __name__ == '__main__':
    main()
