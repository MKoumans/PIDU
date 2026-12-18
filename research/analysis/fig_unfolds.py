"""Fig. S7: Effect of the number of unfolding iterations on train and validation loss (Case 1, PIDU).

Reads the run logs of the unfolds sweep (``python -m pidu.hub download --what sweeps --usecase 1``):
    <case_dir>/runs/loss_<model>_unfolds_<unfolds>_<seed>_<trail:03d>.txt

For each unfold count and split (train, val), computes the per-seed mean loss over the last
``--last-epochs`` epochs (default 5), then summarises across seeds with mean ± std and minimum
loss. If the corresponding test exports (``<case_dir>/outputs/loss_<model>_unfolds_<u>_<seed>_<trail:03d>/test_test``)
are present, test MAPE, precision, and recall are also included in the exported tables.

Writes to ``outputs/fig-s7/`` (overridable with ``--output-dir``):
    fig_s7_unfolds.png   two-panel (train / validation) publication plot (300 DPI)
    fig_s7_unfolds.pdf   vector version of the same plot
    fig_s7_unfolds.csv   per-unfold summary table
    fig_s7_unfolds.xlsx  multi-sheet workbook (summary, per_seed, train_curves, val_curves)

Usage:
    python -m research.analysis.fig_unfolds [--trail 11] [--unfolds 1 2 3 4 5 6 7 8] [--seeds 0 1 ... 7]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import DATASETS_DIR, ROOT, case_dir

DEFAULT_OUT = ROOT / 'outputs' / 'fig-s7'
DEFAULT_TEST_DATASET = DATASETS_DIR / 'usecase1' / 'case1_test_n2_10_nwsn.npz'
SPLITS = ('train', 'val')
PANEL_LABELS = {'train': '(a) Train', 'val': '(b) Validation'}


def load_run_log(path: Path) -> pd.DataFrame:
    """Read a training run log CSV, skipping the metadata header above the ``dataset,`` row."""
    with open(path) as f:
        skip = next(i for i, line in enumerate(f) if line.startswith('dataset,'))
    return pd.read_csv(path, skiprows=skip)


def _seed_split_curve(df: pd.DataFrame, split: str) -> pd.Series:
    """Return per-epoch mean loss for one split, indexed by epoch."""
    sub = df[df['dataset'] == split]
    return sub.groupby('epoch')['loss'].mean().sort_index()


def collect_unfold_runs(
    runs_dir: Path,
    outputs_dir: Path,
    model: str,
    trail: int,
    unfolds: list[int],
    seeds: list[int],
    last_epochs: int,
    pool_batches: bool = False,
    test_dataset: Path = DEFAULT_TEST_DATASET,
    tol: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[int, pd.DataFrame]]]:
    """Load run logs (and optional test metrics) across all requested unfolds and seeds."""
    summary_rows: list[dict] = []
    seed_rows: list[dict] = []
    curves: dict[str, dict[int, pd.DataFrame]] = {split: {} for split in SPLITS}

    has_test_dataset = test_dataset.is_file()
    metrics_mod = None
    if has_test_dataset:
        from research.analysis import metrics as metrics_mod  # lazy import (loads torch/scipy)

    for u in unfolds:
        split_frames: dict[str, list[pd.Series]] = {split: [] for split in SPLITS}
        batch_pools: dict[str, list[np.ndarray]] = {split: [] for split in SPLITS}
        found_seeds: list[int] = []
        test_mapes, test_precs, test_recs = [], [], []

        for seed in seeds:
            run_stem = f'loss_{model}_unfolds_{u}_{seed}_{trail:03d}'
            log_path = runs_dir / f'{run_stem}.txt'
            if not log_path.is_file():
                raise SystemExit(f'Missing sweep log {log_path}; download it with: python -m pidu.hub download --what sweeps --usecase 1')

            df = load_run_log(log_path)
            found_seeds.append(seed)
            seed_entry: dict = {'unfolds': u, 'seed': seed}

            for split in SPLITS:
                curve = _seed_split_curve(df, split)
                curve.name = f'seed_{seed}'
                split_frames[split].append(curve)

                tail_epochs = curve.index[-last_epochs:]
                seed_tail_mean = float(curve.loc[tail_epochs].mean())
                seed_entry[f'{split}_last{last_epochs}_mean'] = seed_tail_mean

                sub_tail = df[(df['dataset'] == split) & (df['epoch'].isin(tail_epochs))]
                batch_pools[split].append(sub_tail['loss'].to_numpy(dtype=float))

            if metrics_mod is not None:
                test_split_dir = outputs_dir / run_stem / 'test_test'
                if (test_split_dir / 'last_unfold.xlsx').is_file():
                    res = metrics_mod.network_result(test_split_dir, test_dataset, tol, ('system1',))
                    mape = float(np.nanmean(res.mape_per_spectrum))
                    prec = float(res.tp / res.n_pred) if res.n_pred else np.nan
                    rec = float(res.tp / res.n_gt) if res.n_gt else np.nan
                    seed_entry.update(test_mape=mape, test_precision=prec, test_recall=rec)
                    test_mapes.append(mape)
                    test_precs.append(prec)
                    test_recs.append(rec)

            seed_rows.append(seed_entry)

        if not found_seeds:
            raise SystemExit(f'No logs found for unfolds={u} (trail={trail:03d})')

        row: dict = {'unfolds': u, 'n_runs': len(found_seeds)}
        for split in SPLITS:
            table = pd.concat(split_frames[split], axis=1)
            curves[split][u] = table

            per_seed_last = table.tail(last_epochs).mean(axis=0).to_numpy(dtype=float)
            row[f'{split}_mean'] = float(np.mean(per_seed_last))
            row[f'{split}_std'] = float(np.std(per_seed_last, ddof=1)) if len(per_seed_last) > 1 else 0.0
            row[f'{split}_min'] = float(np.min(per_seed_last))

            pooled = np.concatenate(batch_pools[split])
            row[f'{split}_batch_std'] = float(np.std(pooled, ddof=1)) if len(pooled) > 1 else 0.0
            row[f'{split}_batch_min'] = float(np.min(pooled))

            if pool_batches:
                row[f'{split}_plot_std'] = row[f'{split}_batch_std']
                row[f'{split}_plot_min'] = row[f'{split}_batch_min']
            else:
                row[f'{split}_plot_std'] = row[f'{split}_std']
                row[f'{split}_plot_min'] = row[f'{split}_min']

        if test_mapes:
            row['test_mape_mean'] = float(np.nanmean(test_mapes))
            row['test_mape_std'] = float(np.nanstd(test_mapes, ddof=1)) if len(test_mapes) > 1 else 0.0
            row['test_mape_min'] = float(np.nanmin(test_mapes))
            row['test_precision_mean'] = float(np.nanmean(test_precs))
            row['test_recall_mean'] = float(np.nanmean(test_recs))

        summary_rows.append(row)

    if not summary_rows:
        raise SystemExit(
            f'No matching run logs found in {runs_dir} for pattern '
            f'loss_{model}_unfolds_<U>_<seed>_{trail:03d}.txt'
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(seed_rows), curves


def _draw_gradient_series(
    ax: plt.Axes,
    unfolds: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    mins: np.ndarray,
    colors: np.ndarray,
    mean_label: str | None = None,
    min_label: str | None = None,
) -> None:
    """Plot blue-gradient mean ± SD (filled circles) and minimum (open triangles) series."""
    for idx in range(len(unfolds) - 1):
        ax.plot(unfolds[idx : idx + 2], means[idx : idx + 2], color=colors[idx], lw=1.2, zorder=2)
        ax.plot(unfolds[idx : idx + 2], mins[idx : idx + 2], color=colors[idx], lw=1.0, zorder=2)

    for idx, (u, mean_val, std_val, min_val) in enumerate(zip(unfolds, means, stds, mins)):
        c = colors[idx]
        is_last = idx == len(unfolds) - 1
        ax.errorbar(
            u,
            mean_val,
            yerr=std_val,
            fmt='o',
            color=c,
            ecolor=c,
            elinewidth=1.1,
            capsize=2.5,
            markersize=4.5,
            zorder=3,
            label=mean_label if is_last else None,
        )
        ax.plot(
            u,
            min_val,
            marker='^',
            markersize=4.5,
            markerfacecolor='white',
            markeredgecolor=c,
            markeredgewidth=1.0,
            linestyle='none',
            zorder=4,
            label=min_label if is_last else None,
        )

    ax.set_xlabel('Unfolds')
    ax.set_xticks(unfolds)
    ax.set_xlim(unfolds[0] - 0.7, unfolds[-1] + 0.7)
    ax.tick_params(direction='in', top=True, right=True, which='both')
    ax.grid(axis='y', alpha=0.25, linestyle='--', lw=0.6)


def plot_fig_s7(
    summary: pd.DataFrame,
    output_dir: Path,
    last_epochs: int,
    ymax: float | None = None,
    include_mape: bool = True,
) -> Path:
    """Render Figure S7: train/val loss (shared y-axis) and optional test MAPE panel."""
    unfolds = summary['unfolds'].to_numpy(dtype=int)
    colors = plt.cm.Blues(np.linspace(0.32, 0.92, len(unfolds)))
    show_mape = include_mape and 'test_mape_mean' in summary.columns and summary['test_mape_mean'].notna().all()

    if show_mape:
        fig = plt.figure(figsize=(9.6, 3.1))
        gs_loss = fig.add_gridspec(1, 2, left=0.07, right=0.61, bottom=0.16, top=0.87, wspace=0.05)
        ax_tr = fig.add_subplot(gs_loss[0, 0])
        ax_va = fig.add_subplot(gs_loss[0, 1], sharey=ax_tr)
        ax_va.tick_params(labelleft=False)
        # Equal-width panel (c) with room for its own MAPE y-axis label
        gs_mape = fig.add_gridspec(1, 1, left=0.71, right=0.975, bottom=0.16, top=0.87)
        ax_mape = fig.add_subplot(gs_mape[0, 0])
        loss_axes = (ax_tr, ax_va)
    else:
        fig, loss_axes = plt.subplots(
            1,
            2,
            figsize=(6.8, 3.0),
            sharey=True,
            gridspec_kw={'wspace': 0.04},
        )
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.88)
        ax_mape = None

    y_upper = 0.0
    for idx, (ax, split) in enumerate(zip(loss_axes, SPLITS)):
        means = summary[f'{split}_mean'].to_numpy(dtype=float)
        stds = summary[f'{split}_plot_std'].to_numpy(dtype=float)
        mins = summary[f'{split}_plot_min'].to_numpy(dtype=float)
        y_upper = max(y_upper, float(np.max(means + stds)))

        _draw_gradient_series(
            ax,
            unfolds,
            means,
            stds,
            mins,
            colors,
            mean_label=f'Mean ± SD (last {last_epochs} epochs)' if idx == 0 else None,
            min_label='Minimum' if idx == 0 else None,
        )
        ax.text(0.04, 0.94, PANEL_LABELS[split], transform=ax.transAxes, ha='left', va='top', fontsize=9)

    loss_axes[0].set_ylabel('Loss')
    loss_axes[0].set_ylim(0.0, ymax if ymax is not None else y_upper * 1.15)
    loss_axes[0].legend(loc='upper right', frameon=False, fontsize=7.5)

    if ax_mape is not None:
        m_means = summary['test_mape_mean'].to_numpy(dtype=float)
        m_stds = summary['test_mape_std'].to_numpy(dtype=float)
        m_mins = summary['test_mape_min'].to_numpy(dtype=float)
        _draw_gradient_series(ax_mape, unfolds, m_means, m_stds, m_mins, colors)
        ax_mape.set_ylabel('Test MAPE (%)')
        ax_mape.set_ylim(0.0, float(np.max(m_means + m_stds)) * 1.18)
        ax_mape.text(0.04, 0.94, '(c) Test set', transform=ax_mape.transAxes, ha='left', va='top', fontsize=9)

    fig.suptitle('Effect of the number of unfolds on performance', fontsize=10, y=0.98)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / 'fig_s7_unfolds'
    for ext in ('png', 'pdf'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)
    return stem


def export_tables(
    summary: pd.DataFrame,
    per_seed: pd.DataFrame,
    curves: dict[str, dict[int, pd.DataFrame]],
    stem: Path,
) -> None:
    """Save CSV and multi-sheet Excel summary of the unfold sweep."""
    export_cols = [c for c in summary.columns if not c.endswith(('_plot_std', '_plot_min'))]
    summary[export_cols].to_csv(f'{stem}.csv', index=False, float_format='%.6g')

    with pd.ExcelWriter(f'{stem}.xlsx') as writer:
        summary[export_cols].to_excel(writer, sheet_name='summary', index=False)
        per_seed.to_excel(writer, sheet_name='per_seed', index=False)
        for split in SPLITS:
            if not curves[split]:
                continue
            mean_curves = pd.DataFrame(
                {f'unfolds_{u}': df.mean(axis=1) for u, df in curves[split].items()}
            )
            mean_curves.index.name = 'epoch'
            mean_curves.to_excel(writer, sheet_name=f'{split}_curves')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--usecase', type=int, default=1, help='Use case number (default: 1)')
    parser.add_argument('--model', type=str, default='PIDU', help='Model type (default: PIDU)')
    parser.add_argument('--trail', type=int, default=11, help='Sweep trail ID (default: 11, the released sweep)')
    parser.add_argument('--unfolds', type=int, nargs='+', default=list(range(1, 9)))
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--last-epochs', type=int, default=5, help='Trailing epochs to average (default: 5)')
    parser.add_argument(
        '--pool-batches',
        action='store_true',
        help='Compute SD/min over individual batches in the last epochs (matches legacy Fig. S7) instead of across seeds',
    )
    parser.add_argument('--ymax', type=float, default=None, help='Optional upper y-axis limit')
    parser.add_argument('--no-mape', action='store_true', help='Omit the third Test MAPE panel')
    parser.add_argument('--runs-dir', type=Path, default=None, help='Override runs directory')
    parser.add_argument('--outputs-dir', type=Path, default=None, help='Override outputs directory')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--tol', type=float, default=0.2, help='Relative w0 tolerance for test MAPE matching')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cdir = case_dir(args.usecase)
    runs_dir = args.runs_dir if args.runs_dir is not None else cdir / 'runs'
    outputs_dir = args.outputs_dir if args.outputs_dir is not None else cdir / 'outputs'

    summary, per_seed, curves = collect_unfold_runs(
        runs_dir=runs_dir,
        outputs_dir=outputs_dir,
        model=args.model,
        trail=args.trail,
        unfolds=args.unfolds,
        seeds=args.seeds,
        last_epochs=args.last_epochs,
        pool_batches=args.pool_batches,
        tol=args.tol,
    )

    stem = plot_fig_s7(
        summary,
        args.output_dir,
        last_epochs=args.last_epochs,
        ymax=args.ymax,
        include_mape=not args.no_mape,
    )
    export_tables(summary, per_seed, curves, stem)

    display_cols = [
        c
        for c in (
            'unfolds',
            'n_runs',
            'train_mean',
            'train_std',
            'train_min',
            'val_mean',
            'val_std',
            'val_min',
            'test_mape_mean',
            'test_mape_std',
        )
        if c in summary.columns
    ]
    print(summary[display_cols].round(2).to_string(index=False))
    print(f'Wrote {stem}.{{png,pdf,csv,xlsx}}')


if __name__ == '__main__':
    main()

