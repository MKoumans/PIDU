import os

ACTIVE_MODELS_BY_USECASE: dict[int, tuple[str, ...]] = {
    1: ('system1',),
    2: ('system1', 'system2_0', 'system2_1'),
}

usecase = int(os.environ.get('PIDU_USECASE', 2))

if usecase not in ACTIVE_MODELS_BY_USECASE:
    raise ValueError(f"PIDU_USECASE must be 1 or 2, got {usecase}")

active_models = list(ACTIVE_MODELS_BY_USECASE[usecase])
noise_calibration = os.environ.get('PIDU_NOISE_CALIB', 'all')
noise_file_suffix = '' if noise_calibration == 'all' else f'_{noise_calibration}'
