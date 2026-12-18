import argparse
import random

import numpy as np
import torch

from pidu import config
from pidu.checkpoints import checkpoint_path
from pidu.config import noise_file_suffix, usecase
from pidu.data.simulation import create_dataset, init_usecase, load_sim_ds
from pidu.model.networks.cnn_basic import CNNBasic
from pidu.model.networks.framework import MultiModelFramework
from pidu.model.networks.io import load_checkpoint, load_pt_model
from pidu.model.trainer import Trainer
from pidu.model.utils import (
    create_masks_osc,
    create_masks_sys,
    print_memory_usage,
    save_model_by_trail,
)
from pidu.paths import DATASETS_DIR, PACKAGE_CONFIGS_DIR, ROOT, case_dir, load_yaml_config

PROJECT_DIR = str(ROOT)

torch.set_printoptions(precision=2, sci_mode=False)

MODEL_REGISTRY = {
    'PIDU': (MultiModelFramework, True),
    'DU': (MultiModelFramework, False),
    'CNN': (CNNBasic, False),
}

_STRUCTURED_NOISE_BY_USECASE: dict[int, tuple[bool, ...]] = {
    2: (False, True),
    3: (True, True),
}

DEFAULT_CONFIG_PATH = PACKAGE_CONFIGS_DIR / 'defaults.yaml'


def _load_or_create_split(
    spec: str | int | None,
    *,
    split: str,
    default_n: int,
    usecase: int,
    sys_pars,
    p_gen_params,
    structured_noise: list[bool],
    device,
    verbose: bool,
    load_kwargs: dict,
):
    if isinstance(spec, str):
        return load_sim_ds(spec, device=device, **load_kwargs)
    n_exp = spec if isinstance(spec, int) else default_n
    return create_dataset(
        usecase=usecase,
        setname=f"case{usecase}_{split}_n2_{n_exp}{noise_file_suffix if usecase == 2 else ''}",
        n_samples=2**n_exp,
        system_params=sys_pars,
        p_gen_params=p_gen_params,
        verbose=verbose,
        export=True,
        structured_noise=structured_noise,
        device=device,
    )


def _eval_splits(exp_ds: bool) -> list[str]:
    return ['val', 'test', 'exp'] if exp_ds else ['val', 'test']


def get_dataset(
    usecase: int,
    trainset: str | int | None = None,
    valset: str | int | None = None,
    testset: str | int | None = None,
    expset: str | None | bool = None,
    **kwargs,
):
    n_train = kwargs.get('n_train', 12)
    n_val = kwargs.get('n_val', 8)
    n_test = testset if isinstance(testset, int) else kwargs.get('n_test', 10)
    device = kwargs.get('device')
    verbose = kwargs.get('verbose', True)
    no_structured_noise = kwargs.get('no_structured_noise', False)
    noise_free = kwargs.get('noise_free', False)

    p_gen_params, sys_pars = init_usecase(usecase=usecase, device=device)
    y_mode = 'normal' if noise_free else 'noised'

    if no_structured_noise or usecase not in _STRUCTURED_NOISE_BY_USECASE:
        structured_noise = [False] * len(sys_pars)
    else:
        structured_noise = list(_STRUCTURED_NOISE_BY_USECASE[usecase])

    common_kwargs = dict(
        usecase=usecase,
        sys_pars=sys_pars,
        p_gen_params=p_gen_params,
        structured_noise=structured_noise,
        device=device,
        verbose=verbose,
    )
    trainset = _load_or_create_split(
        trainset, split='train', default_n=n_train, load_kwargs={'y_return_mode': y_mode}, **common_kwargs
    )
    valset = _load_or_create_split(
        valset, split='val', default_n=n_val, load_kwargs={'y_return_mode': y_mode}, **common_kwargs
    )
    testset = _load_or_create_split(
        testset,
        split='test',
        default_n=n_test,
        load_kwargs={'y_return_mode': y_mode} if noise_free else {},
        **common_kwargs,
    )

    if isinstance(expset, str):
        expset = load_sim_ds(expset, device=device)
    elif expset is False:
        expset = None
    else:
        expset = create_dataset(
            usecase=usecase,
            setname=f"case{usecase}_experimental",
            n_samples=2**n_test,
            system_params=sys_pars,
            p_gen_params=p_gen_params,
            verbose=verbose,
            export=True,
            structured_noise=structured_noise,
            device=device,
        )

    _device, dtype = trainset.get_device_dtype()
    dataset_info = trainset.get_info_for_model()

    assert device == _device, f"Device mismatch between datasets and specified device: {_device} vs {device}"
    assert trainset.device == valset.device == testset.device, "Datasets are not on the same device."
    if expset is not None:
        assert trainset.device == expset.device, "Datasets are not on the same device."

    to_return = {'train': trainset, 'val': valset, 'test': testset}
    if expset is not None:
        to_return['exp'] = expset
    return to_return, dataset_info, device, dtype


def get_model(
    model_name: str | None = None,
    model_type: str | None = None,
    ds_info=None,
    device=None,
    dtype=None,
    usecase: int = usecase,
    **kwargs,
):
    if model_name is not None:
        return load_pt_model(model_name)

    p_gen_params, sys_pars = init_usecase(usecase=usecase, device=device)
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_type: {model_type}")

    model_cls, use_physics = MODEL_REGISTRY[model_type]

    model_info = {
        'physics': use_physics,
        'backbone_act_func': 'tanh',
        'backbone_norm': 'instancenorm',
        'dropout_rate': 0.2,
        'cnn_size': kwargs.get('cnn_size', 1.0),
        'active_models': kwargs.get('active_models', ['system1']),
        'mask_x_sys': create_masks_sys(
            usecase=usecase,
            n_layers=ds_info['n_layers'],
            n_sys_pars=ds_info['n_system_parameters'],
            dt=dtype,
            dv=device,
        ),
        'mask_x_osc': create_masks_osc(
            n_layers=ds_info['n_layers'],
            n_scales=ds_info['n_scales'],
            n_regions_max=ds_info['n_regions_per_scale_max'],
            n_attribs_label=ds_info['n_attribs_label'],
            std_val={'system1': 1, 'system2': 1},
            dt=dtype,
            dv=device,
        ),
        'create_wn_mask': True,
        'use_residual': True,
        'conf_threshold': 0.75,
    }
    system_info = {
        'p_gen': p_gen_params,
        'dataset_info': ds_info,
        'systems': sys_pars,
    }

    framework = model_cls(
        n_unfolds=kwargs.get('unfolds', 3),
        system_info=system_info,
        model_info=model_info,
        dtype=dtype,
        device=device,
        verbose=0,
    )
    framework.summary()
    return framework


def perform_training(
    usecase: int,
    model_type: str,
    outputname: str,
    headless: bool = False,
    *,
    n_epochs: int,
    datasets: dict,
    dataset_info: dict,
    training_system: dict,
    active_models: list[str],
    **kwargs,
) -> tuple[torch.nn.Module, dict]:
    print(print_memory_usage(verbose=1))
    model = get_model(
        model_name=kwargs.get('model_name', None),
        model_type=model_type,
        ds_info=dataset_info,
        device=kwargs.get('device'),
        dtype=kwargs.get('dtype'),
        usecase=usecase,
        active_models=active_models,
        cnn_size=kwargs.get('cnn_size', 1.0),
        unfolds=kwargs.get('unfolds', 3),
    )

    print(print_memory_usage(verbose=1))
    train_config = {
        'save_epoch': [] if headless else np.arange(0, n_epochs, 10),
        'save_idx': [] if headless else kwargs.get('save_idx', []),
        'save_model': None,
        'plot_intermediate': not headless,
        'plot_dir': str(case_dir(usecase) / "intermediate"),
        'history_save_intermediate': True,
        'outputname_history': outputname,
        'save_trail_id': kwargs.get('save_trail_id', None),
    }

    trainer = Trainer(model, training_system=training_system, loss_matrix=True)
    trainer.load_dataset(to_import=datasets)

    raw_trail = kwargs.get('save_trail_id', 0)
    trail = 0 if raw_trail is None else int(raw_trail)
    model_id = kwargs.get('model_id', None)
    model_to_save = trainer.base_model

    def save_best(epoch: int, val_loss: float):
        best_path = save_model_by_trail(
            model=model_to_save,
            usecase=usecase,
            model_type=model_type,
            trail=trail,
            model_id=model_id,
            suffix='-best',
        )
        print(f"  New best validation loss {val_loss:.4f} (epoch {epoch}) -> {best_path}")

    history = trainer.train(n_epochs, **train_config, on_best_val=save_best)
    history.info(plt_loss=True, show_fig=False, plt_grads=True, save_fig=True, yscale='log')

    save_path = save_model_by_trail(
        model=model_to_save,
        usecase=usecase,
        model_type=model_type,
        trail=trail,
        model_id=model_id,
    )
    print(f"Saved model to: {save_path}")

    exp_ds = kwargs.get('exp_ds', False)
    trainer.test(_eval_splits(exp_ds), to_export=True)

    if trainer.best_val[0] is not None and model_id is not None:
        print(f"Best validation epoch: {trainer.best_val[0]} (loss {trainer.best_val[1]:.4f})")
        perform_evaluation(
            usecase,
            model_type,
            f"{outputname}_best",
            n_epochs=n_epochs,
            datasets=datasets,
            training_system=training_system,
            trail=trail,
            model_id=model_id,
            checkpoint='best',
            device=kwargs.get('device'),
            exp_ds=exp_ds,
        )

    return model, history


def perform_evaluation(
    usecase: int,
    model_type: str,
    outputname: str,
    *,
    n_epochs: int,
    datasets: dict,
    training_system: dict,
    trail: int,
    model_id: int,
    **kwargs,
) -> torch.nn.Module:
    path = checkpoint_path(usecase, model_type, trail, model_id, best=kwargs.get('checkpoint', 'last') == 'best')
    print(f"Evaluating checkpoint: {path}")
    model = load_checkpoint(path, map_location=kwargs.get('device'))

    trainer = Trainer(model, training_system={**training_system, 'init_mode': None}, loss_matrix=True)
    trainer.load_dataset(to_import={k: v for k, v in datasets.items() if k != 'train'})
    trainer.init_evaluation(
        n_epochs,
        history_save_intermediate=True,
        outputname_history=outputname,
        save_trail_id=trail,
    )
    trainer.test(_eval_splits(kwargs.get('exp_ds', False)), to_export=True)
    return model


def load_config(config_path: str) -> dict:
    cfg = load_yaml_config(config_path)
    return {k.replace('-', '_'): v for k, v in cfg.items()}


def build_training_system(cfg: dict, run_folder: str) -> dict:
    defaults = load_config(DEFAULT_CONFIG_PATH)

    def get(key: str):
        val = cfg.get(key)
        return defaults[key] if val is None else val

    return {
        'wgn_factor': float(get('wgn')),
        'verbose': get('verbose'),
        'lr': float(get('lr')),
        'scheduler_type': get('scheduler_type'),
        'scheduler_step_size1': get('scheduler_step_size1'),
        'scheduler_gamma1': get('scheduler_gamma1'),
        'optimisation_mode': get('optimisation_mode'),
        'optimiser': get('optimiser'),
        'optimiser_algo': get('optimiser_algo'),
        'betas': tuple(get('betas')),
        'eps': float(get('eps')),
        'weight_decay': float(get('weight_decay')),
        'clip_grad_norm': get('clip_grad_norm'),
        'init_mode': cfg.get('initialiser') or get('init_mode'),
        'batch_size': get('batch_size'),
        'shuffle': get('shuffle'),
        'track_gradient': get('track_gradient'),
        'run_folder': run_folder,
        'loss_alpha': get('loss_alpha'),
        'mixed_precision': get('mixed_precision'),
    }


def parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument('--config', type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()

    defaults = load_config(DEFAULT_CONFIG_PATH)
    defaults['usecase'] = usecase
    defaults['device'] = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if pre_args.config is not None:
        defaults.update(load_config(pre_args.config))

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None, help='Path to a YAML config file')
    parser.add_argument('--usecase', type=int, help='Usecase number (1|2)')
    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--model', type=str, help='Model type (PIDU|DU|CNN)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--verbose', type=int, help='Verbosity level (0|1|2)')
    parser.add_argument('--device', type=str, help='Device (cpu|cuda)')
    parser.add_argument('--sm', dest='headless', action='store_true', help='Headless mode')
    parser.add_argument('--load-ds', type=str, help='Dataset name template')
    parser.add_argument('--ds-sizes', type=int, nargs=3, metavar=('N_TRAIN', 'N_VAL', 'N_TEST'))
    parser.add_argument('--exp-ds', action='store_true', help='Include experimental dataset')
    parser.add_argument('--nwsn', action='store_true', help='Use datasets without structured noise')
    parser.add_argument('--noise-free', action='store_true', help='Use clean spectra')
    parser.add_argument('--unfolds', type=int, help='Number of unfolds')
    parser.add_argument('--run-folder', type=str, help='Override run folder path')
    parser.add_argument('--save_idx', type=int, nargs='+', help='Sample indices for intermediate saves')
    parser.add_argument('--output-name', type=str, help='Output file base name')
    parser.add_argument('--trail-id', type=int, help='Training trail ID')
    parser.add_argument('--model-id', type=int, help='Model run index')
    parser.add_argument('--seed', type=int, help='Random seed')
    parser.add_argument('--checkpoint', choices=['last', 'best'], help='Checkpoint to evaluate')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate saved checkpoint without training')
    parser.set_defaults(**defaults)
    return parser.parse_args()


def assert_args(args):
    assert not (args.optimisation_mode == 'complete' and args.optimiser_algo in ('pcgrad', 'nash')), (
        "Optimisation mode 'complete' returns single objective, cannot be used with "
        f"multi-objective optimiser '{args.optimiser_algo}'"
    )


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve_dataset_names(
    args: argparse.Namespace,
    usecase_id: int,
) -> tuple[str | None, str | None, str | None, str | bool]:
    ds_names = ('train', 'val', 'test')
    ds_set_names = [
        args.load_ds.format(usecase=usecase_id, ds_name=name, number=args.ds_sizes[i])
        if args.load_ds is not None
        else None
        for i, name in enumerate(ds_names)
    ]
    if args.nwsn:
        ds_set_names = [f"{n}_nwsn" if n is not None else None for n in ds_set_names]
    trainset_name, valset_name, testset_name = ds_set_names

    expset_name: str | bool = False
    if args.exp_ds and usecase_id == 2:
        candidate = f'usecase{usecase_id}/case{usecase_id}_experimental'
        if (DATASETS_DIR / f'{candidate}.npz').is_file():
            expset_name = candidate
        else:
            print(
                f"Experimental dataset {candidate}.npz not found (pidu-hub download --what experimental --usecase 2); "
                "continuing without it."
            )

    return trainset_name, valset_name, testset_name, expset_name


def main():
    args = parse_args()
    assert_args(args)

    if args.seed is not None:
        seed_everything(args.seed)
        print(f"Seeded RNGs with seed: {args.seed}")

    if args.debug:
        print(f"Debug mode enabled. Arguments: {args}")

    if args.config is None:
        assert config.usecase == args.usecase, (
            f"Usecase mismatch between PIDU_USECASE and CLI argument: {config.usecase} vs {args.usecase}"
        )

    usecase_id = args.usecase
    active_models = list(config.ACTIVE_MODELS_BY_USECASE[usecase_id])
    device = torch.device(args.device)
    run_folder = args.run_folder if args.run_folder is not None else (case_dir(usecase_id) / 'runs').as_posix()

    training_system = build_training_system(vars(args), run_folder=run_folder)
    trainset_name, valset_name, testset_name, expset_name = _resolve_dataset_names(args, usecase_id)

    print(
        f"Loading datasets:\n"
        f" Trainset: {trainset_name}\n"
        f"   Valset: {valset_name}\n"
        f"  Testset: {testset_name}\n"
        f"  Exp. set: {expset_name}"
    )
    print(f"Model: {args.model}, Usecase: {usecase_id}, Device: {device}, Epochs: {args.epochs}")
    print(print_memory_usage(verbose=1))

    datasets, dataset_info, device, dtype = get_dataset(
        usecase=usecase_id,
        trainset=trainset_name,
        valset=valset_name,
        testset=testset_name,
        expset=expset_name,
        device=device,
        no_structured_noise=args.nwsn,
        noise_free=args.noise_free,
    )

    if args.evaluate:
        assert args.trail_id is not None and args.model_id is not None, "--evaluate needs --trail-id and --model-id"
        perform_evaluation(
            usecase_id,
            args.model,
            args.output_name,
            n_epochs=args.epochs,
            datasets=datasets,
            training_system=training_system,
            trail=args.trail_id,
            model_id=args.model_id,
            device=device,
            exp_ds=bool(expset_name),
            checkpoint=args.checkpoint,
        )
        return

    perform_training(
        usecase_id,
        args.model,
        args.output_name,
        headless=args.headless,
        n_epochs=args.epochs,
        datasets=datasets,
        dataset_info=dataset_info,
        device=device,
        dtype=dtype,
        save_idx=args.save_idx,
        save_trail_id=args.trail_id,
        model_id=args.model_id,
        exp_ds=bool(expset_name),
        cnn_size=args.cnn_size,
        unfolds=args.unfolds,
        training_system=training_system,
        active_models=active_models,
    )


if __name__ == '__main__':
    main()
