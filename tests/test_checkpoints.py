import pytest

from pidu.checkpoints import checkpoint_name, checkpoint_path, next_model_id


@pytest.mark.parametrize('args, expected', [
    (('PIDU', 1, 3), 'main/PIDU-seed3.pt'),
    (('CNN', 1, 0, True), 'main/CNN-seed0-best.pt'),
    (('PIDU', 2, 5), 'ablation-noise/white/PIDU-seed5.pt'),
    (('PIDU', 3, 5), 'ablation-noise/none/PIDU-seed5.pt'),
    (('PIDU', 4, 5), 'ablation-noise/profile/PIDU-seed5.pt'),
    (('PIDU', 11, 503), 'sweep-unfolds/PIDU-unfolds5-seed3.pt'),
    (('CNN', 21, 203), 'sweep-cnn-size/CNN-size0p25-seed3.pt'),
    (('DU', 7, 12), 'trail07/DU-id12.pt'),
])
def test_checkpoint_name(args, expected):
    assert checkpoint_name(*args) == expected


def test_paper_names_are_unique():
    names = [checkpoint_name(m, 1, i, b) for m in ('CNN', 'DU', 'PIDU') for i in range(8) for b in (False, True)]
    names += [checkpoint_name('PIDU', t, i) for t in (2, 3, 4) for i in range(8)]
    names += [checkpoint_name('PIDU', 11, u * 100 + i) for u in range(1, 9) for i in range(8)]
    names += [checkpoint_name('CNN', 21, k * 100 + i) for k in range(1, 5) for i in range(8)]
    assert len(names) == len(set(names))


def test_next_model_id(tmp_path):
    assert next_model_id(2, 'PIDU', 1, models_dir=tmp_path) == 0
    for i in (0, 1):
        path = checkpoint_path(2, 'PIDU', 1, i, models_dir=tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    checkpoint_path(2, 'PIDU', 1, 2, best=True, models_dir=tmp_path).touch()  # a best checkpoint alone does not count
    assert next_model_id(2, 'PIDU', 1, models_dir=tmp_path) == 2


def test_released_checkpoint_name():
    from pidu.hub import released_checkpoint_name

    assert released_checkpoint_name(2, 'PIDU') == 'models/usecase2/main/PIDU-seed0.pt'
