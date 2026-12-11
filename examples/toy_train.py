"""Minimal end-to-end example on synthetic free-field data (no room simulation, no dataset needed).

Each scene has a random planar array with 4 to 6 microphones and one or two white-noise sources in the far
field. The script trains a small GKNO for a few hundred steps and reports the localization error on new
scenes, including an array size never seen in training. It only illustrates the pipeline; the results in the
README were obtained with simulated reverberant speech.

    python examples/toy_train.py --steps 300
"""
import argparse
import math

import torch

from gkno import GKNO, decode, loss_fn, match_errors, pair_features, query_grid, stft_frames, FS, SPEED_OF_SOUND
from gkno.features import collate


def scene(m, k, n=FS // 2, snr_db=20., gen=None):
    """Far-field white-noise sources, fractional delays applied in the frequency domain."""
    radius = 0.03 + 0.04 * torch.rand(1, generator=gen)
    ang = 2 * math.pi * torch.rand(m, generator=gen)
    pos = radius * torch.sqrt(torch.rand(m, 1, generator=gen)) * torch.stack([ang.cos(), ang.sin()], -1)
    az = 2 * math.pi * torch.rand(1, generator=gen)
    az = torch.cat([az, az + math.radians(40) + math.radians(280) * torch.rand(1, generator=gen)])[:k] % (2 * math.pi)
    freqs = torch.fft.rfftfreq(n, 1 / FS)
    sig = torch.zeros(m, n)
    for a in az:
        tau = -(pos @ torch.stack([a.cos(), a.sin()])) / SPEED_OF_SOUND          # arrival-time offset per mic
        spec = torch.fft.rfft(torch.randn(n, generator=gen))
        sig += torch.fft.irfft(spec[None] * torch.exp(-2j * math.pi * freqs[None] * tau[:, None]), n=n)
    sig += torch.randn(m, n, generator=gen) * sig.std() * 10 ** (-snr_db / 20)
    C, dr, _ = pair_features(stft_frames(sig)[None], pos[None])
    target = torch.full((2,), float("nan"))
    target[:k] = az
    return C[0], dr[0], target, k


def batch(size, sizes, gen, device):
    items = [scene(sizes[int(torch.randint(len(sizes), (1,), generator=gen))], 1 + i % 2, gen=gen) for i in range(size)]
    C, dr, mask = collate([(c, d) for c, d, _, _ in items])
    az, k = torch.stack([a for _, _, a, _ in items]), torch.tensor([k for *_, k in items])
    return C.to(device), dr.to(device), mask.to(device), az.to(device), k.to(device)


@torch.no_grad()
def evaluate(model, sizes, gen, device, q=360, scenes=64):
    model.eval()
    C, dr, mask, az, k = batch(scenes, sizes, gen, device)
    theta = query_grid(q, device)
    est = decode(model(C, dr, mask, theta), k, theta)
    err = torch.cat(match_errors(est, az.nan_to_num(0.), k))
    model.train()
    return math.degrees(err.mean()), math.degrees(err.median())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    model = GKNO(dim=96, width=32).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    for step in range(1, a.steps + 1):
        C, dr, mask, az, _ = batch(a.batch, [4, 5, 6], gen, a.device)
        loss = loss_fn(model, C, dr, mask, az)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"step {step:4d}  loss {loss.item():.4f}")
    for name, sizes in [("training sizes (4-6 mics)", [4, 5, 6]), ("unseen size (8 mics)", [8])]:
        mae, med = evaluate(model, sizes, torch.Generator().manual_seed(1), a.device)
        print(f"{name}: MAE {mae:.2f} deg, median {med:.2f} deg")


if __name__ == "__main__":
    main()
