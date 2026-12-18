import os
import pickle
import types
from typing import Any

import torch

from pidu.paths import MODELS_DIR

MODEL_DIR = str(MODELS_DIR)

LEGACY_MODULES = {
    'data.Physics': 'pidu.data.physics',
    'data.Simulation': 'pidu.data.simulation',
    'data.DataImporter': 'pidu.data.importer',
    'data.models': 'pidu.data.optical_parameters',
    'data.utils': 'pidu.data.utils',
    'model.Trainers': 'pidu.model.trainer',
    'model.Optimisation': 'pidu.model.optimisation',
    'model.Initializer': 'pidu.model.initializer',
    'model.utils': 'pidu.model.utils',
    'model.networks': 'pidu.model.networks',
    'config': 'pidu.config',
}

_RETARGET_SKIP_TYPES = (torch.Tensor, str, bytes, int, float, type(None))


def _rename(module: str) -> str:
    for old in sorted(LEGACY_MODULES, key=len, reverse=True):
        if module == old or module.startswith(f"{old}."):
            return LEGACY_MODULES[old] + module[len(old):]
    return module


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        return super().find_class(_rename(module), name)


def _legacy_load(file: Any, **kwargs: Any) -> Any:
    return _LegacyUnpickler(file, **kwargs).load()


legacy_pickle = types.ModuleType('pidu_legacy_pickle')
legacy_pickle.Unpickler = _LegacyUnpickler
legacy_pickle.load = _legacy_load
legacy_pickle.__dict__.update({
    k: getattr(pickle, k) for k in ('dump', 'dumps', 'loads', 'HIGHEST_PROTOCOL')
})


def _retarget_devices(obj: Any, device: torch.device, seen: set) -> None:
    obj_id = id(obj)
    if obj_id in seen or isinstance(obj, _RETARGET_SKIP_TYPES):
        return
    seen.add(obj_id)

    if isinstance(obj, (list, tuple)):
        for item in obj:
            _retarget_devices(item, device, seen)
        return

    if isinstance(obj, dict):
        container = obj
    elif hasattr(obj, '__dict__') and not isinstance(obj, type):
        container = vars(obj)
    else:
        return

    for key, value in list(container.items()):
        if isinstance(value, torch.device):
            container[key] = device
        else:
            _retarget_devices(value, device, seen)


def load_checkpoint(path: Any, map_location: Any = None) -> torch.nn.Module:
    model = torch.load(
        path,
        map_location=map_location,
        weights_only=False,
        pickle_module=legacy_pickle,
    )
    if map_location is not None:
        _retarget_devices(model, torch.device(map_location), set())
    return model


def save_pt_model(model: torch.nn.Module, name: str) -> None:
    os.makedirs(os.path.join(MODEL_DIR, 'full_model', name.split('/')[0]), exist_ok=True)
    torch.save(model, os.path.join(MODEL_DIR, 'full_model', f"{name}.pt"))


def load_pt_model(name: str | None = None) -> torch.nn.Module | None:
    if name is None:
        return None
    return load_checkpoint(os.path.join(MODEL_DIR, 'full_model', f"{name}.pt"))
