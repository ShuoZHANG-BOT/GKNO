"""Structural properties of GKNO, checked on random inputs with an untrained model."""
import math

import torch

from gkno import GKNO, pair_features, query_grid


def setup(m=5, t=6, q=72):
    torch.manual_seed(0)
    model = GKNO(dim=32, width=16).double().eval()
    torch.nn.init.normal_(model.frame_score, std=.5)          # make the frame weights non-trivial
    spectra = torch.randn(2, m, 256, t, dtype=torch.complex128)
    pos = 0.05 * torch.randn(2, m, 2, dtype=torch.float64)
    return model, spectra, pos, query_grid(q).double()


def field(model, spectra, pos, theta):
    with torch.no_grad():
        return model(*pair_features(spectra, pos), theta)


def test_invariance_to_the_order_of_the_pairs():
    model, spectra, pos, theta = setup()
    a = field(model, spectra, pos, theta)
    C, dr, mask = pair_features(spectra, pos)
    shuffle = torch.randperm(C.shape[1])
    with torch.no_grad():
        b = model(C[:, shuffle], dr[:, shuffle], mask[:, shuffle], theta)
    assert torch.allclose(a, b, atol=1e-9)


def test_variable_number_of_microphones_and_masking():
    model, spectra, pos, theta = setup(m=6)
    C, dr, mask = pair_features(spectra[:, :4], pos[:, :4])
    a = model(C, dr, mask, theta)
    pad = 5                                                    # padded pairs must not change the output
    Cp = torch.cat([C, torch.randn(2, pad, *C.shape[2:], dtype=C.dtype)], 1)
    drp = torch.cat([dr, torch.randn(2, pad, 2, dtype=dr.dtype)], 1)
    maskp = torch.cat([mask, torch.zeros(2, pad, dtype=torch.bool)], 1)
    with torch.no_grad():
        assert torch.allclose(a, model(Cp, drp, maskp, theta), atol=1e-9)


def test_rotation_equivariance_on_the_grid():
    model, spectra, pos, theta = setup(q=72)
    steps = 7                                                  # rotate the array by 7 grid steps (35 degrees)
    phi = steps * 2 * math.pi / len(theta)
    R = torch.tensor([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]], dtype=torch.float64)
    a = field(model, spectra, pos, theta)
    b = field(model, spectra, pos @ R.T, theta)
    assert torch.allclose(b, a.roll(steps, -1), atol=1e-8)


def test_any_query_resolution_and_signal_length():
    model, spectra, pos, _ = setup(t=9)
    for q in (36, 120, 360):
        assert field(model, spectra, pos, query_grid(q).double()).shape == (2, q)
    assert field(model, spectra[..., :3], pos, query_grid(72).double()).shape == (2, 72)
