import argparse
from fnmatch import fnmatch
from pathlib import Path

from pidu.checkpoints import EXPERIMENTS, checkpoint_name
from pidu.paths import DATASETS_DIR, MODELS_DIR, PACKAGE_CONFIGS_DIR, ROOT, load_yaml_config

_CFG = load_yaml_config(PACKAGE_CONFIGS_DIR / 'hub.yaml')

DATA_REPO: str = _CFG['data_repo']
MODEL_REPO: str = _CFG['model_repo']
USECASES: tuple[int, ...] = tuple(int(u) for u in _CFG['usecases'])
TRAIL: int = int(_CFG['trail'])
EXCLUDE: list[str] = list(_CFG['exclude'])
RELEASED_SEEDS: dict[int, dict[str, int]] = {int(k): v for k, v in _CFG['released_seeds'].items()}
RELEASED_CHECKPOINT: dict[int, str] = {int(k): v for k, v in _CFG['released_checkpoint'].items()}
RUN_TRAILS: dict[str, list[int]] = _CFG['run_trails']
LMA_SCHEMES: tuple[str, ...] = tuple(_CFG['lma_schemes'])
PAPER_DATASETS: dict[int, list[str]] = {int(k): list(v) for k, v in _CFG['paper_datasets'].items()}
SWEEP_DATASETS: list[str] = list(_CFG['sweep_datasets'])
RETIRED_DATASETS: dict[int, list[str]] = {int(k): list(v) for k, v in _CFG['retired_datasets'].items()}
DEFAULT_ARTIFACTS: tuple[str, ...] = tuple(_CFG['default_artifacts'])

_EXP_FILES = _CFG['experimental_files']
_SWEEP_PATTERNS = list(_CFG['sweep_patterns'])
_METRICS_FILES = _CFG['metrics_files']
_EVAL_SPLIT = {int(k): v for k, v in _METRICS_FILES['eval_split'].items()}


def checkpoint_suffix(usecase: int) -> str:
    return '-best' if RELEASED_CHECKPOINT[usecase] == 'best' else ''


def released_checkpoint_name(usecase: int, model_type: str) -> str:
    seed = RELEASED_SEEDS[usecase][model_type]
    best = RELEASED_CHECKPOINT[usecase] == 'best'
    return f'models/usecase{usecase}/{checkpoint_name(model_type, TRAIL, seed, best)}'


def _run_patterns(fmt: str):
    return lambda uc: [fmt.format(uc=uc, m=m, t=t) for m, ts in RUN_TRAILS.items() for t in ts]


def _expand_patterns(pattern_fn, usecases) -> list[str]:
    return [pattern for uc in usecases for pattern in pattern_fn(uc)]


ARTIFACTS = {
    'data': (DATA_REPO, 'dataset', lambda uc: [*PAPER_DATASETS[uc], 'data/labels/*.xlsx']),
    'experimental': (DATA_REPO, 'dataset', lambda uc: list(_EXP_FILES['all']) if uc == 2 else []),
    'lma': (DATA_REPO, 'dataset', lambda uc: [f'outputs/case{uc}/outputs/loss_lma_{s}/**' for s in LMA_SCHEMES]),
    'runs': (DATA_REPO, 'dataset', _run_patterns('outputs/case{uc}/outputs/loss_{m}_*_{t:03d}/**')),
    'loss': (DATA_REPO, 'dataset', _run_patterns('outputs/case{uc}/loss/loss_{m}_*_{t:03d}/**')),
    'history': (DATA_REPO, 'dataset', _run_patterns('outputs/case{uc}/runs/loss_{m}_*_{t:03d}.txt')),
    'logs': (DATA_REPO, 'dataset', lambda uc: [f'outputs/case{uc}/logs/train_{m}_*.log' for m in RUN_TRAILS]),
    'checkpoints': (
        DATA_REPO,
        'dataset',
        lambda uc: [f'models/usecase{uc}/{EXPERIMENTS[t]}/{m}-seed*.pt' for m, ts in RUN_TRAILS.items() for t in ts],
    ),
    'sweeps': (DATA_REPO, 'dataset', lambda uc: [*_SWEEP_PATTERNS, *SWEEP_DATASETS] if uc == 1 else []),
    'models': (
        MODEL_REPO,
        'model',
        lambda uc: (
            [released_checkpoint_name(uc, m) for m in RELEASED_SEEDS[uc]]
            + [f'outputs/case{uc}/logs/train_{m}_{i}.log' for m, i in RELEASED_SEEDS[uc].items()]
        ),
    ),
}

METRICS_PATTERNS = {
    'data': lambda uc: PAPER_DATASETS[uc],
    'experimental': lambda uc: list(_EXP_FILES['metrics']) if uc == 2 else [],
    'lma': lambda uc: [
        p
        for s in LMA_SCHEMES
        for p in (
            *(f'outputs/case{uc}/outputs/loss_lma_{s}/*/{f}' for f in _METRICS_FILES['lma']),
            f'outputs/case{uc}/outputs/loss_lma_{s}/timing_per_sample.csv',
        )
    ],
    'runs': lambda uc: [
        f'outputs/case{uc}/outputs/loss_{m}_*_{t:03d}/{_EVAL_SPLIT[uc]}/{f}'
        for m, ts in RUN_TRAILS.items()
        for t in ts
        for f in _METRICS_FILES['runs']
    ],
    'loss': lambda uc: [
        f'outputs/case{uc}/loss/loss_{m}_*_{TRAIL:03d}/{f}'
        for m in RUN_TRAILS
        for f in _METRICS_FILES['loss']
    ],
    'history': lambda uc: [
        *(f'outputs/case{uc}/runs/loss_{m}_*_{TRAIL:03d}.txt' for m in RUN_TRAILS),
        *([f'outputs/case2/runs/loss_PIDU_*_{t:03d}.txt' for t in RUN_TRAILS['PIDU'] if t != TRAIL] if uc == 2 else []),
    ],
}

MIRRORED = {
    'data': lambda uc: [*PAPER_DATASETS[uc], *RETIRED_DATASETS[uc], 'data/labels/*.xlsx'],
    'models': lambda uc: [f'models/usecase{uc}/*', f'outputs/case{uc}/logs/*'],
}


def released_checkpoint(
    usecase: int,
    model_type: str = 'PIDU',
    download_missing: bool = True,
) -> Path:
    repo_path = released_checkpoint_name(usecase, model_type)
    path = MODELS_DIR / Path(repo_path).relative_to('models')
    if not path.exists() and download_missing:
        from huggingface_hub import hf_hub_download

        print(f"[hub] {path.name} not found locally; downloading from {MODEL_REPO}")
        hf_hub_download(MODEL_REPO, repo_path, local_dir=MODELS_DIR.parent)
    return path


def dataset_file(name: str, download_missing: bool = True) -> Path:
    path = DATASETS_DIR / f'{name}.npz'
    repo_path = f'data/datasets/{name}.npz'
    is_excluded = any(fnmatch(repo_path, pattern) for pattern in EXCLUDE)
    if not path.exists() and download_missing and not is_excluded:
        from huggingface_hub import hf_hub_download

        print(f"[hub] {name} not found locally; downloading from {DATA_REPO}")
        hf_hub_download(
            DATA_REPO,
            repo_path,
            repo_type='dataset',
            local_dir=DATASETS_DIR.parent.parent,
        )
    return path


def download(what=None, usecases=USECASES, local_dir=ROOT, max_workers=8, include_all=False):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    if what is None:
        what = tuple(ARTIFACTS) if include_all else DEFAULT_ARTIFACTS

    by_repo: dict[tuple[str, str], list[tuple[str, list[str]]]] = {}
    for name in what:
        repo_id, repo_type, full_patterns = ARTIFACTS[name]
        patterns = full_patterns if include_all else METRICS_PATTERNS.get(name, full_patterns)
        allow = _expand_patterns(patterns, usecases)
        if allow:
            by_repo.setdefault((repo_id, repo_type), []).append((name, allow))

    api = HfApi()
    for (repo_id, repo_type), items in by_repo.items():
        repo_files = api.list_repo_files(repo_id, repo_type=repo_type)
        counts: list[tuple[str, int]] = []
        combined_allow: list[str] = []
        for name, allow in items:
            files = list(filter_repo_objects(repo_files, allow_patterns=allow))
            if not files:
                raise SystemExit(
                    f"[hub] {repo_id} has no {name} files for use case(s) {list(usecases)}"
                )
            counts.append((name, len(files)))
            for pat in allow:
                if pat not in combined_allow:
                    combined_allow.append(pat)

        snapshot_download(
            repo_id,
            repo_type=repo_type,
            local_dir=local_dir,
            allow_patterns=combined_allow,
            max_workers=max_workers,
        )
        for name, n_files in counts:
            print(f"[hub] {name}: {n_files} files from {repo_id} -> {local_dir}")


def upload(what=tuple(ARTIFACTS), usecases=USECASES, local_dir=ROOT):
    from huggingface_hub import HfApi

    api = HfApi()
    for name in what:
        repo_id, repo_type, patterns = ARTIFACTS[name]
        allow = _expand_patterns(patterns, usecases)
        if not allow:
            continue
        api.create_repo(repo_id, repo_type=repo_type, exist_ok=True)
        mirrored = _expand_patterns(MIRRORED.get(name, patterns), usecases)
        api.upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=local_dir,
            allow_patterns=allow,
            ignore_patterns=EXCLUDE,
            delete_patterns=mirrored,
            commit_message=f"Upload {name} (use cases {list(usecases)})",
        )
        print(f"[hub] {name}: {local_dir} -> {repo_id}")


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['download', 'upload', 'data'])
    parser.add_argument('--what', nargs='+', choices=list(ARTIFACTS), default=None)
    parser.add_argument('--usecase', nargs='+', type=int, choices=USECASES, default=list(USECASES))
    parser.add_argument(
        '--all',
        dest='include_all',
        action='store_true',
        help='include auxiliary files not needed to recalculate paper metrics',
    )
    args = parser.parse_args()
    if args.action == 'upload':
        upload(tuple(ARTIFACTS) if args.what is None else args.what, args.usecase)
    else:
        download(args.what, args.usecase, include_all=args.include_all)


if __name__ == '__main__':
    main()
