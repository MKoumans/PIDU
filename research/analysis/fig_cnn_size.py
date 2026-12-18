"""Fig. S8: Effect of CNN network width (``--cnn-size``) on validation and test/experimental loss.

Reads the run logs of the CNN size sweep (``python -m pidu.hub download --what sweeps --usecase 1``):
    <case_dir>/runs/loss_CNN_size_<size_tag>_<seed>_<trail:03d>.txt

Renders a two-panel log-scale loss-curve figure (matching the original Fig. S8 layout):
    (a) Validation loss vs. epoch (solid min, dashed mean across seeds + PIDU reference)
    (b) Test loss (Case 1) or Experimental loss (Case 2) vs. epoch (min & mean + PIDU reference)

Writes to ``outputs/fig-s8/case<N>/`` (overridable with ``--output-dir``):
    fig_s8_cnn_size.{png,pdf,csv,xlsx}

Usage:
    python -m research.analysis.fig_cnn_size [--usecase 1] [--trail 21] [--pidu-trail 1]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidu.paths import ROOT, case_dir

DEFAULT_SIZES = ['0.10', '0.25', '0.50', '1.00']
COLORS = ['#9E9A84', '#6E7F91', '#D95F59', '#4C7BC0', '#3BA39C', '#E5B13A']
EVAL_META = {
    1: {
        'second_split': 'test',
        'second_label': 'Test loss',
        'second_panel': '(b) Test set',
    },
    2: {
        'second_split': 'exp',
        'second_label': 'Experimental loss',
        'second_panel': '(b) Experimental set',
    },
}


def load_run_log(path: Path) -> pd.DataFrame:
    """Read a run log CSV, skipping the metadata header above the ``dataset,`` row."""
    with open(path) as f:
        skip = next(i for i, line in enumerate(f) if line.startswith('dataset,'))
    return pd.read_csv(path, skiprows=skip)


def _split_curve(df: pd.DataFrame, split: str) -> pd.Series | None:
    sub = df[df['dataset'] == split]
    if sub.empty:
        return None
    return sub.groupby('epoch')['loss'].mean().sort_index()


def _load_pidu_reference(
    runs_dir: Path,
    second_split: str,
    pidu_trail: int,
    pidu_unfolds: int | None,
    seeds: list[int],
    last_epochs: int,
) -> dict[str, float]:
    """Load mean final val and test/exp loss of the reference PIDU runs if present."""
    ref: dict[str, float] = {}
    val_finals, sec_finals = [], []

    for seed in seeds:
        prefix = f'loss_PIDU_unfolds_{pidu_unfolds}_{seed}' if pidu_unfolds is not None else f'loss_PIDU_{seed}'
        log_path = runs_dir / f'{prefix}_{pidu_trail:03d}.txt'
        if not log_path.is_file():
            raise SystemExit(f'Missing reference PIDU loss log {log_path} (the PIDU line of Fig. S8). '
                             'Download it with: python -m pidu.hub download --what history --usecase 1')
        df = load_run_log(log_path)
        vc = _split_curve(df, 'val')
        sc = _split_curve(df, second_split)
        if vc is not None:
            val_finals.append(float(vc.tail(last_epochs).mean()))
        if sc is not None:
            sec_finals.append(float(sc.tail(last_epochs).mean()))

    if val_finals:
        ref['val_loss'] = float(np.mean(val_finals))
    if sec_finals:
        ref['second_loss'] = float(np.mean(sec_finals))
    return ref


def collect_cnn_sizes(
    runs_dir: Path,
    second_split: str,
    trail: int,
    sizes: list[str],
    seeds: list[int],
    last_epochs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """Load all CNN size run logs and compute per-seed and aggregated loss curves."""
    summary_rows: list[dict] = []
    seed_rows: list[dict] = []
    curves: dict[str, dict[str, pd.DataFrame]] = {'val': {}, second_split: {}}

    for size_str in sizes:
        size_val = float(size_str)
        size_tag = size_str.replace('.', 'p')
        val_series, sec_series = [], []

        for seed in seeds:
            log_path = runs_dir / f'loss_CNN_size_{size_tag}_{seed}_{trail:03d}.txt'
            if not log_path.is_file():
                raise SystemExit(f'Missing sweep log {log_path}; download it with: python -m pidu.hub download --what sweeps --usecase 1')

            df = load_run_log(log_path)
            entry: dict = {'cnn_size': size_val, 'size_label': size_str, 'seed': seed}

            vc = _split_curve(df, 'val')
            if vc is not None:
                vc.name = f'seed_{seed}'
                val_series.append(vc)
                entry[f'val_last{last_epochs}_mean'] = float(vc.tail(last_epochs).mean())

            sc = _split_curve(df, second_split)
            if sc is not None:
                sc.name = f'seed_{seed}'
                sec_series.append(sc)
                entry[f'{second_split}_last{last_epochs}_mean'] = float(sc.tail(last_epochs).mean())

            seed_rows.append(entry)

        if not val_series:
            raise SystemExit(f'No validation loss in the logs for cnn_size={size_str} (trail={trail:03d})')

        val_df = pd.concat(val_series, axis=1)
        curves['val'][size_str] = val_df
        val_tail = val_df.tail(last_epochs).mean(axis=0).to_numpy(dtype=float)

        row: dict = {
            'cnn_size': size_val,
            'size_label': size_str,
            'n_runs': val_df.shape[1],
            'val_mean': float(np.mean(val_tail)),
            'val_std': float(np.std(val_tail, ddof=1)) if len(val_tail) > 1 else 0.0,
            'val_min': float(np.min(val_tail)),
        }

        if sec_series:
            sec_df = pd.concat(sec_series, axis=1)
            curves[second_split][size_str] = sec_df
            sec_tail = sec_df.tail(last_epochs).mean(axis=0).to_numpy(dtype=float)
            row[f'{second_split}_mean'] = float(np.mean(sec_tail))
            row[f'{second_split}_std'] = float(np.std(sec_tail, ddof=1)) if len(sec_tail) > 1 else 0.0
            row[f'{second_split}_min'] = float(np.min(sec_tail))

        summary_rows.append(row)

    if not summary_rows:
        raise SystemExit(
            f'No matching run logs found in {runs_dir} for pattern '
            f'loss_CNN_size_<tag>_<seed>_{trail:03d}.txt'
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(seed_rows), curves


def plot_fig_s8(
    summary: pd.DataFrame,
    curves: dict[str, dict[str, pd.DataFrame]],
    meta: dict,
    pidu_ref: dict[str, float],
    output_dir: Path,
) -> Path:
    """Render two-panel Figure S8 (validation and test/experimental loss vs. epoch)."""
    second_split = meta['second_split']
    size_labels = summary['size_label'].tolist()

    fig, (ax_val, ax_sec) = plt.subplots(
        1,
        2,
        figsize=(7.0, 3.1),
        sharey=True,
        gridspec_kw={'wspace': 0.05},
    )

    for idx, label in enumerate(size_labels):
        c = COLORS[idx % len(COLORS)]
        vdf = curves['val'][label]
        ep = vdf.index.to_numpy(dtype=int) + 1
        ax_val.plot(ep, vdf.min(axis=1), color=c, lw=1.3, label=f'Size={label}')
        ax_val.plot(ep, vdf.mean(axis=1), color=c, lw=1.0, ls='--', alpha=0.75)

        if label in curves[second_split]:
            sdf = curves[second_split][label]
            ep_s = sdf.index.to_numpy(dtype=int) + 1
            ax_sec.plot(ep_s, sdf.min(axis=1), color=c, lw=1.3)
            ax_sec.plot(ep_s, sdf.mean(axis=1), color=c, lw=1.0, ls='--', alpha=0.75)

    for ax, tag, ref_key in (
        (ax_val, '(a) Validation', 'val_loss'),
        (ax_sec, meta['second_panel'], 'second_loss'),
    ):
        if ref_key in pidu_ref:
            y_ref = pidu_ref[ref_key]
            ax.axhline(y_ref, color='#4C7BC0', ls=':', lw=1.2)
            ax.text(
                0.04,
                y_ref * 1.15,
                'PIDU (mean)',
                transform=ax.get_yaxis_transform(),
                fontsize=7.5,
                color='#4C7BC0',
            )
        ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.tick_params(direction='in', top=True, right=True, which='both')
        ax.grid(axis='y', alpha=0.25, linestyle='--', lw=0.6)
        ax.text(0.04, 0.94, tag, transform=ax.transAxes, ha='left', va='top', fontsize=9)

    ax_val.set_ylabel('Loss')
    ax_val.legend(loc='upper right', frameon=False, fontsize=7.5)
    ax_sec.plot([], [], color='0.35', lw=1.3, label='Min (solid)')
    ax_sec.plot([], [], color='0.35', lw=1.0, ls='--', label='Mean (dashed)')
    ax_sec.legend(loc='upper right', frameon=False, fontsize=7.5)

    fig.suptitle('Effect of CNN width scaling on loss', fontsize=10, y=0.98)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.88)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / 'fig_s8_cnn_size'
    for ext in ('png', 'pdf'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)
    return stem


def export_tables(
    summary: pd.DataFrame,
    per_seed: pd.DataFrame,
    curves: dict[str, dict[str, pd.DataFrame]],
    stem: Path,
) -> None:
    """Save CSV and multi-sheet Excel summary of the CNN size sweep."""
    summary.to_csv(f'{stem}.csv', index=False, float_format='%.6g')
    with pd.ExcelWriter(f'{stem}.xlsx') as writer:
        summary.to_excel(writer, sheet_name='summary', index=False)
        per_seed.to_excel(writer, sheet_name='per_seed', index=False)
        for split, by_size in curves.items():
            if not by_size:
                continue
            mean_df = pd.DataFrame({f'size_{k}_mean': df.mean(axis=1) for k, df in by_size.items()})
            min_df = pd.DataFrame({f'size_{k}_min': df.min(axis=1) for k, df in by_size.items()})
            out_df = pd.concat([mean_df, min_df], axis=1)
            out_df.index.name = 'epoch'
            out_df.to_excel(writer, sheet_name=f'{split}_curves')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--usecase', type=int, choices=(1, 2), default=1)
    parser.add_argument('--trail', type=int, default=21, help='CNN size sweep trail ID (default: 21, the released sweep)')
    parser.add_argument('--pidu-trail', type=int, default=1, help='Reference PIDU trail ID (default: 1)')
    parser.add_argument(
        '--pidu-unfolds',
        type=int,
        default=None,
        help='If reference PIDU comes from an unfold sweep, specify unfold count (e.g. 3)',
    )
    parser.add_argument('--sizes', type=str, nargs='+', default=DEFAULT_SIZES)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--last-epochs', type=int, default=5)
    parser.add_argument('--output-dir', type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = EVAL_META[args.usecase]
    runs_dir = case_dir(args.usecase) / 'runs'
    out_dir = args.output_dir if args.output_dir is not None else ROOT / 'outputs' / 'fig-s8' / f'case{args.usecase}'

    summary, per_seed, curves = collect_cnn_sizes(
        runs_dir=runs_dir,
        second_split=meta['second_split'],
        trail=args.trail,
        sizes=args.sizes,
        seeds=args.seeds,
        last_epochs=args.last_epochs,
    )
    pidu_ref = _load_pidu_reference(
        runs_dir=runs_dir,
        second_split=meta['second_split'],
        pidu_trail=args.pidu_trail,
        pidu_unfolds=args.pidu_unfolds,
        seeds=args.seeds,
        last_epochs=args.last_epochs,
    )

    stem = plot_fig_s8(summary, curves, meta, pidu_ref, out_dir)
    export_tables(summary, per_seed, curves, stem)

    print(summary.round(2).to_string(index=False))
    print(f'Wrote {stem}.{{png,pdf,csv,xlsx}}')


if __name__ == '__main__':
    main()
