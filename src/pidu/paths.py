import os
from pathlib import Path
from typing import Any

import yaml


def _find_root() -> Path:
    env = os.environ.get('PIDU_ROOT')
    if env:
        return Path(env).resolve()
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / 'pyproject.toml').is_file():
        return checkout
    return Path.cwd()


ROOT = _find_root()
CONFIGS_DIR = ROOT / 'configs'  # run configs passed with --config (configs/case<N>.yaml)
PACKAGE_CONFIGS_DIR = Path(__file__).resolve().parent / 'configs'  # settings shipped with the package
DATA_DIR = ROOT / 'data'
DATASETS_DIR = DATA_DIR / 'datasets'
LABELS_DIR = DATA_DIR / 'labels'
EXPERIMENTAL_DIR = DATA_DIR / 'experimental_data'
MODELS_DIR = ROOT / 'models'
OUTPUTS_DIR = ROOT / 'outputs'


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_absolute():
        target = ROOT / target
    with open(target, 'r') as f:
        return yaml.safe_load(f) or {}


def case_dir(usecase: int) -> Path:
    env = os.environ.get('PIDU_CASE_DIR')
    return Path(env).resolve() if env else OUTPUTS_DIR / f'case{usecase}'


def case_outputs_dir(usecase: int) -> Path:
    return case_dir(usecase) / 'outputs'
