# GKNO: Geometry-Kernel Neural Operator

Core implementation of the Geometry-Kernel Neural Operator (GKNO) for **array-agnostic multi-source sound
source localization**. One trained model estimates the azimuths of one or two talkers with planar microphone
arrays of any size and layout, including layouts it has never seen.

![Overview of GKNO](assets/overview.png)

GKNO treats localization as operator learning. A recording and the microphone coordinates are mapped to a
direction field on the azimuth circle. The known physics, i.e. the far-field propagation delay, is placed in
a parameter-free kernel that phase-aligns every microphone pair to every query direction. Everything that is
learned acts on these aligned features and is shared across pairs, time frames and directions:

| Stage | What it does | Learned |
|---|---|---|
| Physical geometry kernel | aligns the PHAT cross-spectrum of each pair to a query direction | no |
| Lift and pair attention | MLP on the aligned pair spectrum, self-attention across pairs, mean over pairs | yes |
| Frame aggregation | bounded, direction-conditioned weights over time frames | yes |
| Fourier layers on the circle | periodic spectral convolutions over the query grid, pointwise decoder | yes |

By construction the output does not depend on the order or number of microphones, is equivariant to
rotations of the array by multiples of the grid spacing, and can be evaluated on a uniform grid of any size.
The default model has 0.91M parameters.

## Contents

```
gkno/model.py      the operator (kernel, lift, pair attention, frame weights, Fourier layers)
gkno/features.py   STFT, PHAT cross-spectra of all pairs, pair baselines, padding of mixed array sizes
gkno/training.py   Gaussian target, rotation / pair-reversal augmentation, loss
gkno/decode.py     peak picking with parabolic refinement, error under the best assignment
examples/toy_train.py   end-to-end example on synthetic free-field data
tests/test_properties.py   checks of the structural properties
```

This repository contains the method only. The data simulation, the baselines and the evaluation scripts of
the paper are not included, and no trained weights are provided.

## Usage

Requires Python 3.10+ and PyTorch 2.x.

```python
import torch
from gkno import GKNO, stft_frames, pair_features, query_grid, decode

model = GKNO()                                   # 0.91M parameters
signals = torch.randn(1, 6, 16000)               # (batch, microphones, samples) at 16 kHz
positions = 0.05 * torch.randn(1, 6, 2)          # microphone coordinates in metres

C, dr, mask = pair_features(stft_frames(signals), positions)
theta = query_grid(360)                          # any uniform grid
field = model(C, dr, mask, theta)                # (batch, 360) logits
azimuths = decode(field, torch.tensor([2]), theta)   # two sources, radians
```

Training uses `gkno.training.loss_fn`, which applies the geometry augmentation and the binary cross-entropy
against a Gaussian target of width 4 degrees on a 120-point grid. A complete loop on synthetic data:

```bash
PYTHONPATH=. python examples/toy_train.py --steps 300
```

The structural properties can be checked with:

```bash
PYTHONPATH=. python -m pytest -q tests
```

## Selected results

Simulated reverberant rooms (T60 0.2 to 0.7 s, SNR 10 to 30 dB), one or two talkers, 1 s signals. All models
are trained on circular and random arrays with 4 or 6 microphones. Mean absolute azimuth error in degrees,
mean over three training seeds.

| Method | Parameters | Training arrays, MAE (Q = 360) | Median (Q = 72) | Nine unseen layouts, mean MAE (Q = 72) |
|---|---|---|---|---|
| SRP-PHAT | 0 | 16.07 | 3.36 | 16.02 |
| IPDnet | 0.77M | 2.80 | 1.58 | 3.33 |
| SRP-DNN | 0.86M | 3.04 | 1.34 | 3.42 |
| **GKNO** | 0.91M | **2.78** | **1.15** | 3.42 |

In paired tests on identical scenes, GKNO and IPDnet are statistically tied in mean error on the training
arrays, GKNO is more accurate in 63% of the scenes, and it has a significantly lower error than IPDnet on
seven of the nine unseen layouts.

Without retraining, the same model handles conditions outside its training range (MAE in degrees, Q = 360):

| Condition | GKNO | IPDnet | SRP-DNN |
|---|---|---|---|
| 0.25 s signal | **9.65** | 13.57 | 18.80 |
| 4 s signal | **1.46** | 2.11 | 3.02 |
| 16-microphone circular array | **1.41** | 2.02 | 1.51 |

## License

Released under the MIT License, see [LICENSE](LICENSE).
