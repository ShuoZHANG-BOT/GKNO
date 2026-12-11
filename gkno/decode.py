"""Peak picking on the direction field and error computation (one or two sources)."""
import math

import torch

MIN_SEP_DEG = 8.0


def angular_error(a, b):
    return (torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi).abs()


def decode(logits, K, theta, min_sep=math.radians(MIN_SEP_DEG)):
    """logits (B, Q), K (B,) in {1, 2}, theta (Q,) uniform grid -> azimuths (B, 2) in radians (NaN if K = 1).

    Global maximum, then the largest local maximum at least min_sep away; three-point parabolic refinement.
    """
    x = logits.float()
    left, right = x.roll(1, -1), x.roll(-1, -1)
    peak = (x >= left) & (x >= right)
    scores = x.masked_fill(~peak, -float("inf"))
    first = scores.argmax(-1)
    near = angular_error(theta[None], theta[first][:, None]) < min_sep
    secondary = scores.masked_fill(near, -float("inf"))
    # a broad single peak can leave no second local maximum: take the best separated grid point instead
    fallback = x.masked_fill(near, -float("inf")).argmax(-1)
    second = torch.where(torch.isfinite(secondary).any(-1), secondary.argmax(-1), fallback)
    top = torch.stack([first, second], 1)
    xl, xc, xr = left.gather(1, top), x.gather(1, top), right.gather(1, top)
    den = xl - 2 * xc + xr
    off = torch.where(den.abs() > 1e-9, .5 * (xl - xr) / den, torch.zeros_like(den)).clamp(-.5, .5)
    est = (theta[top] + off * 2 * math.pi / len(theta)) % (2 * math.pi)
    est[K == 1, 1] = float("nan")
    return est


def match_errors(est, az, K):
    """Errors in radians under the best assignment of estimates to sources; list of (K_b,) tensors."""
    direct = angular_error(est, az)
    swapped = angular_error(est.flip(1), az)
    direct[K == 1, 1] = 0
    swapped[K == 1] = float("inf")
    result = torch.where((direct.sum(1) <= swapped.sum(1))[:, None], direct, swapped)
    return [result[b, :int(K[b])] for b in range(len(K))]
