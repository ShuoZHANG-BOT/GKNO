"""Geometry-Kernel Neural Operator.

A recording made with an arbitrary planar array is mapped to a direction field on the azimuth circle:

    (PHAT cross-spectra of all microphone pairs, pair baselines)  ->  logit(theta),  theta in S^1

Stages (all learned weights are shared across pairs, frames and query directions):
  1. physical geometry kernel   parameter-free phase alignment of every pair to every query direction
  2. lift + pair attention      MLP on the aligned pair spectrum, self-attention across pairs, mean over pairs
  3. frame aggregation          bounded, direction-conditioned weights over time frames
  4. Fourier layers on S^1      periodic spectral convolutions over the query grid, pointwise decoder

The output is invariant to the order and number of microphones, equivariant to rotations of the array by
multiples of the grid spacing, and can be evaluated on a uniform grid of any size.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .features import FS, NFFT, N_BINS, SPEED_OF_SOUND


def mlp(sizes, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def masked_mean(x, mask, dim):
    m = mask.unsqueeze(-1).to(x.dtype)
    while m.dim() < x.dim():
        m = m.unsqueeze(-2)
    return (x * m).sum(dim) / m.sum(dim).clamp_min(1)


def steer(C, dr, theta, freqs):
    """Physical geometry kernel: multiply each pair spectrum by exp(-i 2 pi f tau), tau = dr . u(theta) / c.

    C (N, P, F, 2), dr (N, P, 2), theta (Q,), freqs (F,) in Hz  ->  (N, P, Q, F, 2)
    A direct-path component from direction theta becomes real and positive at every frequency.
    """
    u = torch.stack([theta.cos(), theta.sin()], -1).to(dr)
    tau = dr @ u.T / SPEED_OF_SOUND
    phase = 2 * math.pi * freqs.to(dr) * tau.unsqueeze(-1)
    cos, sin = phase.cos(), phase.sin()
    re, im = C[..., 0].unsqueeze(2), C[..., 1].unsqueeze(2)
    return torch.stack([re * cos + im * sin, im * cos - re * sin], -1)


class SpectralConv1d(nn.Module):
    """Periodic spectral convolution on the azimuth circle (independent of the grid size)."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.w = nn.Parameter(torch.randn(width, width, modes, 2) / (width * width))

    def forward(self, x):  # (B, W, Q)
        q = x.shape[-1]
        X = torch.fft.rfft(x.float(), dim=-1)
        m = min(self.modes, X.shape[-1])
        out = torch.zeros_like(X)
        out[..., :m] = torch.einsum("biq,ioq->boq", X[..., :m], torch.view_as_complex(self.w[..., :m, :].float()))
        return torch.fft.irfft(out, n=q, dim=-1).to(x.dtype)


class GKNO(nn.Module):
    """Default configuration (0.91M parameters): n_bins 256, dim 192, 4 heads, width 64, 3 layers, 24 modes.

    forward(C, dr, mask, theta):
        C     (B, P, T, F, 2)  PHAT cross-spectra of the P pairs (real, imaginary), see features.pair_features
        dr    (B, P, 2)        pair baselines r_i - r_j in metres
        mask  (B, P)           True for valid pairs (padding and failed microphones are False)
        theta (Q,)             uniform query grid on [0, 2 pi)
        ->    (B, Q)           logits of the direction field
    """

    def __init__(self, n_bins=N_BINS, dim=192, heads=4, width=64, modes=24, layers=3, frame_chunk=4,
                 checkpoint_chunks=True):
        super().__init__()
        self.frame_chunk, self.checkpoint_chunks = frame_chunk, checkpoint_chunks
        self.register_buffer("freqs", torch.arange(1, n_bins + 1) * FS / NFFT, persistent=False)
        self.psi = mlp([2 * n_bins + 2, dim, dim], last_act=True)       # lift
        self.attn_norm = nn.LayerNorm(dim)                              # pair attention (pre-norm)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.frame_score = nn.Parameter(torch.zeros(dim))               # frame weights, zero-init = uniform mean
        self.proj = nn.Conv1d(dim, width, 1)
        self.spec = nn.ModuleList(SpectralConv1d(width, modes) for _ in range(layers))
        self.pw = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(layers))
        self.dec = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, 1, 1))

    def _pair_integral(self, C, dr, mask, theta):
        """Kernel, lift, pair attention and mean over pairs for a chunk of frames -> (B, T, Q, dim)."""
        b, p, t, nf, _ = C.shape
        frames = C.permute(0, 2, 1, 3, 4).reshape(b * t, p, nf, 2)
        baselines = dr[:, None].expand(b, t, p, 2).reshape(b * t, p, 2)
        valid = mask[:, None].expand(b, t, p).reshape(b * t, p)
        q = len(theta)
        aligned = steer(frames, baselines, theta, self.freqs).flatten(3)
        u = torch.stack([theta.cos(), theta.sin()], -1).to(dr)
        # pair descriptor: baseline length and projected delay, in units of 0.1 m
        geometry = torch.stack([(baselines / .1).norm(dim=-1, keepdim=True).expand(b * t, p, q),
                                baselines @ u.T / .1], -1)
        h = self.psi(torch.cat([aligned, geometry.to(aligned.dtype)], -1))          # (bt, p, q, dim)
        x = h.permute(0, 2, 1, 3).reshape(b * t * q, p, -1)
        pad = (~valid)[:, None].expand(b * t, q, p).reshape(b * t * q, p)
        y = self.attn_norm(x)
        x = x + self.attn(y, y, y, key_padding_mask=pad, need_weights=False)[0]
        h = x.reshape(b * t, q, p, -1).permute(0, 2, 1, 3)
        return masked_mean(h, valid, 1).reshape(b, t, q, -1).float()

    def _frame_weights(self, tokens):
        """Direction-conditioned weights in [exp(-2), exp(2)] -> (B, T, Q)."""
        score = (F.layer_norm(tokens, (tokens.shape[-1],)) * self.frame_score).sum(-1)
        return (2 * torch.tanh(score / 2)).exp()

    def _weighted_chunk(self, C, dr, mask, theta):
        tokens = self._pair_integral(C, dr, mask, theta)
        weights = self._frame_weights(tokens)
        return (tokens * weights.unsqueeze(-1)).sum(1), weights.sum(1)

    def forward(self, C, dr, mask, theta):
        if C.ndim != 5 or C.shape[2] < 1:
            raise ValueError("Expected nonempty (B, P, T, F, 2) frame-wise PHAT")
        numerator = denominator = None
        for start in range(0, C.shape[2], self.frame_chunk):  # frames in chunks: memory independent of T
            chunk = C[:, :, start:start + self.frame_chunk]
            if self.training and torch.is_grad_enabled() and self.checkpoint_chunks:
                n, d = checkpoint(self._weighted_chunk, chunk, dr, mask, theta, use_reentrant=False)
            else:
                n, d = self._weighted_chunk(chunk, dr, mask, theta)
            numerator = n if numerator is None else numerator + n
            denominator = d if denominator is None else denominator + d
        z = numerator / denominator.clamp_min(1e-8).unsqueeze(-1)                    # (B, Q, dim)
        h = self.proj(z.transpose(1, 2))
        for spectral, pointwise in zip(self.spec, self.pw):
            h = F.gelu(spectral(h) + pointwise(h))
        return self.dec(h).squeeze(1)

    @torch.no_grad()
    def frame_weights(self, C, dr, mask, theta):
        """Normalized (B, T, Q) frame weights, for inspection."""
        w = torch.cat([self._frame_weights(self._pair_integral(C[:, :, s:s + self.frame_chunk], dr, mask, theta))
                       for s in range(0, C.shape[2], self.frame_chunk)], 1)
        return w / w.sum(1, keepdim=True)
