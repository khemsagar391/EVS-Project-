import torch

from greencover.model import UNet, count_parameters


def test_output_shape_and_parameter_count():
    model = UNet(base_channels=16).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 512, 512))
    assert out.shape == (1, 1, 512, 512)
    assert count_parameters(model) == 1_942_577
