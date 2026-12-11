"""Input features: STFT, PHAT-normalized cross-spectra of all microphone pairs, and pair baselines."""
import itertools

import torch

FS = 16000              # sampling rate (Hz)
NFFT = 512              # periodic Hann window
HOP = 256
N_BINS = 256            # bins 1..256 (31.25 Hz ... 8 kHz); the DC bin is dropped
SPEED_OF_SOUND = 343.0  # m/s


def stft_frames(signals):
    """signals (..., M, N) at 16 kHz -> complex STFT (..., M, F, T), no centring, bins 1..256."""
    window = torch.hann_window(NFFT, periodic=True, device=signals.device, dtype=signals.dtype)
    frames = signals.unfold(-1, NFFT, HOP) * window          # (..., M, T, NFFT)
    return torch.fft.rfft(frames, dim=-1)[..., 1:N_BINS + 1].transpose(-1, -2)


def pair_features(spectra, positions, eps=1e-8):
    """PHAT cross-spectra and baselines for all pairs i < j of one array.

    spectra   (B, M, F, T) complex STFT
    positions (B, M, 2)    microphone coordinates in metres (planar array)
    returns   C (B, P, T, F, 2) real/imaginary parts, dr (B, P, 2), mask (B, P) all True, with P = M (M - 1) / 2
    """
    pairs = torch.tensor(list(itertools.combinations(range(spectra.shape[1]), 2)), device=spectra.device)
    i, j = pairs[:, 0], pairs[:, 1]
    cross = spectra[:, i] * spectra[:, j].conj()
    phat = cross / (cross.abs() + eps)
    C = torch.stack([phat.real, phat.imag], -1).permute(0, 1, 3, 2, 4).contiguous()
    dr = positions[:, i] - positions[:, j]
    mask = torch.ones(C.shape[:2], dtype=torch.bool, device=C.device)
    return C, dr, mask


def collate(items):
    """Pad arrays with different numbers of microphones into one batch.

    items: list of (C (P_b, T, F, 2), dr (P_b, 2)) -> C (B, P_max, T, F, 2), dr (B, P_max, 2), mask (B, P_max)
    """
    pmax = max(c.shape[0] for c, _ in items)
    C = items[0][0].new_zeros(len(items), pmax, *items[0][0].shape[1:])
    dr = items[0][1].new_zeros(len(items), pmax, 2)
    mask = torch.zeros(len(items), pmax, dtype=torch.bool, device=C.device)
    for b, (c, d) in enumerate(items):
        C[b, :len(c)], dr[b, :len(d)], mask[b, :len(c)] = c, d, True
    return C, dr, mask
