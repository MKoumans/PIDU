"""Plot Fig. 2: MAPE versus inference time per spectrum."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / 'outputs' / 'fig-summary'
GENERATED_DATA = DEFAULT_OUT / 'figure_summary_data.csv'
DEFAULT_DATA = GENERATED_DATA if GENERATED_DATA.exists() else HERE / 'figure_summary_data.csv'
CASE_TITLES = {1: '(a) Case 1: numerical', 2: '(b) Case 2: experimental'}
XLIM, YLIM, CLIP_Y = (3e-3, 1e5), (2.0, 100.0), 72.0
STYLE = {
    'TRF (unit)':   ('#5B5B5B', 'o', 0.0, 4.5, -6,  0, 'right'),
    'TRF (random)': ('#5B5B5B', 'o', 0.5, 4.5, -6,  0, 'right'),
    'TRF (noisy)':  ('#5B5B5B', 'o', 1.0, 4.5, -6,  0, 'right'),
    'CNN':          ('#0072B2', 's', 1.0, 4.5,  6, -1, 'left'),
    'DU':           ('#009E73', 'D', 1.0, 4.0,  6,  1, 'left'),
    'PIDU (ours)':  ('#D55E00', '*', 1.0, 9.5,  7, -2, 'left'),
}
LABEL = {
    1: {'TRF (unit)': (-8, 0, 'right'), 'TRF (random)': (-8, -10, 'right'), 'TRF (noisy)': (10, -12, 'left'),
        'DU': (8, 14, 'left'), 'CNN': (0, 12, 'center'), 'PIDU (ours)': (0, -14, 'center')},
    2: {'TRF (random)': (-8, -10, 'right'), 'TRF (noisy)': (14, -22, 'right'), 'DU': (-6, 12, 'right'),
        'CNN': (-6, 12, 'right'), 'PIDU (ours)': (-8, -14, 'right')},
}


def load_summary(path: Path = DEFAULT_DATA) -> pd.DataFrame:
    df = pd.read_csv(path, comment='#')
    bad = df[df['source'] != 'runs']
    if not bad.empty:
        raise ValueError(f'{path} has rows not computed from the runs: {bad[["case", "method", "source"]].values.tolist()}; '
                         'rerun scripts/collect_figure_summary.py')
    scale = df['mape_unit'].map({'fraction': 100.0, 'percent': 1.0})
    if scale.isna().any():
        raise ValueError("mape_unit must be 'fraction' or 'percent'")
    df['mape_pct'], df['mape_pct_std'] = df['mape_mean'] * scale, df['mape_std'] * scale
    return df


def _errbar(mean, std):
    return None if pd.isna(std) else np.array([[min(std, 0.9 * mean)], [std]])


def plot_summary(df: pd.DataFrame, out_dir: Path) -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6,
    })
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 6.5 / 2.54), sharey=True)

    for ax, case in zip(axes, (1, 2)):
        ax.set_xscale('log'), ax.set_yscale('log')
        ax.set_xlim(*XLIM), ax.set_ylim(*YLIM)
        ax.grid(True, which='major', color='0.88', lw=0.5), ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel('Inference time per spectrum (ms)')
        ax.text(0.5, 1.04, CASE_TITLES[case], transform=ax.transAxes, fontweight='bold', va='bottom', ha='center')

        for _, r in df[df['case'] == case].iterrows():
            color, marker, fill, size, dx0, dy0, ha0 = STYLE[r['method']]
            face = (*plt.matplotlib.colors.to_rgb(color), fill)
            ours = r['method'].startswith('PIDU')
            name = r['method']
            x, y = r['time_b1_ms'], r['mape_pct']
            if y > YLIM[1]:
                val = f'{y:.0f}' if y < 1e4 else f'${y / 10 ** int(np.log10(y)):.1f}\\times10^{{{int(np.log10(y))}}}$'
                ax.plot(x, CLIP_Y, '^', ms=5, mfc='white', mec=color, mew=0.9, zorder=4)
                ax.annotate(f'{name}: {val} %', (x, CLIP_Y), xytext=(-6, 0), textcoords='offset points',
                            ha='right', va='center', fontsize=7.5, zorder=6)
                continue
            ecolor = (*plt.matplotlib.colors.to_rgb(color), 0.35 if r['mape_pct_std'] > y else 1.0)
            ax.errorbar(x, y, xerr=_errbar(x, r['time_b1_std_ms']), yerr=_errbar(y, r['mape_pct_std']),
                        fmt='none', ecolor=ecolor, elinewidth=0.7, capsize=1.5, zorder=3)
            ax.plot(x, y, marker, ms=size, mfc=face, mec=color, mew=0.9, ls='none', zorder=5 if ours else 4)
            if pd.notna(r['time_batch_ms']):
                x2 = r['time_batch_ms']
                ax.plot([x, x2], [y, y], '-', color=color, lw=0.5, alpha=0.6, zorder=2)
                ax.errorbar(x2, y, xerr=_errbar(x2, r['time_batch_std_ms']), yerr=_errbar(y, r['mape_pct_std']),
                            fmt='none', ecolor=color, elinewidth=0.7, capsize=1.5, zorder=3)
                ax.plot(x2, y, marker, ms=size, mfc='white', mec=color, mew=0.9, zorder=4)
            dx, dy, ha, *leader = LABEL[case].get(r['method'], (dx0, dy0, ha0))
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=7.5,
                        arrowprops=dict(arrowstyle='-', color='0.5', lw=0.5, shrinkA=1, shrinkB=6) if leader else None,
                        fontweight='bold' if ours else 'normal', color='black', zorder=6)

    axes[0].set_ylabel('MAPE (%)')
    fig.tight_layout(w_pad=1.2)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / 'figure-summary.pdf')
    fig.savefig(out_dir / 'figure-summary.png', dpi=300)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    plot_summary(load_summary(a.data), a.output_dir)
    print(f'Wrote {a.output_dir}/figure-summary.pdf and .png')
