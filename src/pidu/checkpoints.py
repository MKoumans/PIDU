from __future__ import annotations

from pathlib import Path

from pidu.paths import MODELS_DIR, PACKAGE_CONFIGS_DIR, load_yaml_config

_HUB_CFG = load_yaml_config(PACKAGE_CONFIGS_DIR / 'hub.yaml')
EXPERIMENTS: dict[int, str] = {int(k): v for k, v in _HUB_CFG['experiments'].items()}
CNN_SIZES: dict[int, str] = {int(k): v for k, v in _HUB_CFG['cnn_sizes'].items()}


def checkpoint_name(model_type: str, trail: int, model_id: int, best: bool = False) -> str:
    trail, model_id = int(trail), int(model_id)
    suffix = '-best.pt' if best else '.pt'
    folder = EXPERIMENTS.get(trail)
    if folder is None:
        return f'trail{trail:02d}/{model_type}-id{model_id:02d}{suffix}'
    if trail == 11:
        return f'{folder}/{model_type}-unfolds{model_id // 100}-seed{model_id % 100}{suffix}'
    if trail == 21:
        return f'{folder}/{model_type}-size{CNN_SIZES[model_id // 100]}-seed{model_id % 100}{suffix}'
    return f'{folder}/{model_type}-seed{model_id}{suffix}'


def checkpoint_path(
    usecase: int,
    model_type: str,
    trail: int,
    model_id: int,
    best: bool = False,
    models_dir: Path = MODELS_DIR,
) -> Path:
    return Path(models_dir) / f'usecase{usecase}' / checkpoint_name(model_type, trail, model_id, best)


def next_model_id(usecase: int, model_type: str, trail: int, models_dir: Path = MODELS_DIR) -> int:
    model_id = 0
    while checkpoint_path(usecase, model_type, trail, model_id, models_dir=models_dir).exists():
        model_id += 1
    return model_id
