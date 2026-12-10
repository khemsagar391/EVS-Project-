import numpy as np

from greencover.indices import exg_mask, exg_value, vari_mask, vari_value


def solid(r, g, b, n=4):
    return np.full((n, n, 3), (r, g, b), dtype=np.uint8)


def test_exg_values_on_pure_colours():
    assert np.allclose(exg_value(solid(0, 255, 0)), 510)
    assert np.allclose(exg_value(solid(255, 0, 0)), -255)
    assert np.allclose(exg_value(solid(128, 128, 128)), 0)


def test_exg_mask_threshold():
    assert exg_mask(solid(0, 255, 0), 0).all()
    assert not exg_mask(solid(255, 0, 0), 0).any()
    assert not exg_mask(solid(128, 128, 128), 0).any()  # 0 > 0 is False


def test_vari_values_on_pure_colours():
    assert np.allclose(vari_value(solid(0, 255, 0)), 1.0)
    assert np.allclose(vari_value(solid(255, 0, 0)), -1.0)
    assert np.allclose(vari_value(solid(128, 128, 128)), 0.0)


def test_vari_zero_denominator_is_guarded():
    # G + R - B == 0 for pure blue: value must be finite (0), not NaN.
    v = vari_value(solid(0, 0, 255))
    assert np.isfinite(v).all()
    assert np.allclose(v, 0.0)
    assert vari_mask(solid(0, 0, 255), -0.1).all()
