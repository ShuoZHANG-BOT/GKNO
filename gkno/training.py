"""Training target, geometry augmentation and loss."""
import math

import torch
import torch.nn.functional as F

SIGMA_DEG = 4.0   # width of the Gaussian target
TRAIN_Q = 120     # training grid (3 degree spacing); any uniform grid can be used at inference


def query_grid(q, device=None):
    return torch.arange(q, device=device, dtype=torch.float32) * 2 * math.pi / q


def heatmap(az, theta, sigma=math.radians(SIGMA_DEG)):
    """Wrapped Gaussian target. az (B, K_max) in radians, NaN for absent sources; theta (Q,) -> (B, Q)."""
    d = torch.remainder(theta[None, None] - az[..., None] + math.pi, 2 * math.pi) - math.pi
    return torch.nan_to_num(torch.exp(-0.5 * (d / sigma) ** 2), 0.).amax(1)


def augment(C, dr, az):
    """Random rotation of the array together with the sources, and random reversal of each pair.

    Both act on the geometry only: rotating dr and az, and (C, dr) -> (conj C, -dr) for a reversed pair.
    """
    phi = 2 * math.pi * torch.rand(len(dr), device=dr.device)
    rotation = torch.stack([torch.stack([phi.cos(), -phi.sin()], -1),
                            torch.stack([phi.sin(), phi.cos()], -1)], -2)
    dr, az = torch.einsum("bij,bpj->bpi", rotation, dr), az + phi[:, None]
    sign = torch.where(torch.rand(dr.shape[:2], device=dr.device) < .5, -1., 1.)
    dr = dr * sign[..., None]
    C = torch.stack([C[..., 0], C[..., 1] * sign.reshape(*sign.shape, *([1] * (C.ndim - 3)))], -1)
    return C, dr, az


def loss_fn(model, C, dr, mask, az, q=TRAIN_Q, sigma_deg=SIGMA_DEG, use_augment=True):
    """Binary cross-entropy between the predicted field and the target on the training grid."""
    theta = query_grid(q, C.device)
    if use_augment:
        C, dr, az = augment(C, dr, az)
    logits = model(C, dr, mask, theta)
    return F.binary_cross_entropy_with_logits(logits.float(), heatmap(az, theta, math.radians(sigma_deg)))
