import json
import numpy as np
import pytest
from PIL import Image

from greencover.data import TileDataset, augment_pair, make_splits, load_splits, tile_grid, tile_name


def test_splits_are_disjoint_and_complete():
    scenes = [f"s{i}" for i in range(10)]
    sp = make_splits(scenes, seed=1)
    all_s = sp["train"] + sp["val"] + sp["test"]
    assert sorted(all_s) == sorted(scenes)
    assert len(set(all_s)) == len(all_s)
    assert sp == make_splits(scenes, seed=1)  # deterministic


def test_too_few_scenes_rejected():
    with pytest.raises(ValueError):
        make_splits(["a", "b"], seed=0)


def test_tile_grid_skips_partial_edges():
    tiles = list(tile_grid(1100, 1030))
    assert len(tiles) == 2 * 2
    assert all(y + 512 <= 1100 and x + 512 <= 1030 for _, _, y, x in tiles)


def test_augmentation_keeps_mask_aligned():
    np.random.seed(3)
    img = np.zeros((64, 64, 3), np.float32)
    tgt = np.zeros((64, 64), np.float32)
    img[:32, :32, 1] = 0.9  # green block = woodland
    tgt[:32, :32] = 1.0
    for _ in range(20):
        a, b = augment_pair(img, tgt)
        green_on_target = a[..., 1][b == 1].mean()
        green_off_target = a[..., 1][b == 0].mean()
        assert green_on_target > green_off_target + 0.3


def test_dataset_loads_and_binarises(tmp_path):
    for scene in ("a", "b"):
        (tmp_path / "images").mkdir(exist_ok=True)
        (tmp_path / "masks").mkdir(exist_ok=True)
        name = tile_name(scene, 0, 0)
        Image.fromarray(np.full((512, 512, 3), 100, np.uint8)).save(tmp_path / "images" / f"{name}.png")
        lab = np.zeros((512, 512), np.uint8)
        lab[:10] = 2
        lab[10:20] = 1  # building must NOT count as woodland
        Image.fromarray(lab, mode="L").save(tmp_path / "masks" / f"{name}.png")
    ds = TileDataset(tmp_path, ["a"])
    x, y = ds[0]
    assert tuple(x.shape) == (3, 512, 512) and tuple(y.shape) == (1, 512, 512)
    assert set(np.unique(y.numpy())) == {0.0, 1.0}
    assert y.sum().item() == 10 * 512


def test_missing_mask_fails_loudly(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(np.zeros((512, 512, 3), np.uint8)).save(tmp_path / "images" / "x_r000_c000.png")
    with pytest.raises(FileNotFoundError):
        TileDataset(tmp_path, ["x"])


def test_split_file_rejects_overlap(tmp_path):
    p = tmp_path / "splits.json"
    p.write_text(json.dumps({"train": ["a"], "val": ["a"], "test": ["b"]}))
    with pytest.raises(ValueError):
        load_splits(p)
