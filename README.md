# TorchTomo

**Differentiable 2D computed tomography in PyTorch — from projection to learned reconstruction and geometry calibration.**

[![PyPI](https://img.shields.io/pypi/v/torchtomo.svg?cacheSeconds=300)](https://pypi.org/project/torchtomo/)
[![Python](https://img.shields.io/pypi/pyversions/torchtomo)](https://pypi.org/project/torchtomo/)
[![Tests](https://github.com/itu-biai/torchtomo/actions/workflows/test.yml/badge.svg)](https://github.com/itu-biai/torchtomo/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.22915-b31b1b.svg)](https://arxiv.org/abs/2612.22915)

> **Paper:** [TorchTomo: Differentiable Scan Geometry for CT Self-Calibration and Motion Recovery](https://arxiv.org/abs/2612.22915),
> arXiv:2612.22915, 2026. If you use TorchTomo in your research, please [cite the paper](#citation).

TorchTomo provides parallel-beam and flat-detector fan-beam projectors, exact
discrete adjoints, and filtered backprojection (FBP). Use the same API on **CPU,
NVIDIA CUDA, and Apple Silicon (MPS)**, with gradients through images, sinograms,
and scan geometry. The default backend uses PyTorch operations; optional CUDA
kernels compile at first use with no separate build step.

[Quick start](#quick-start) · [Experimental 3D](#experimental-3d-cone-beam) · [Operators](#operators-and-tensor-shapes) ·
[Geometry gradients](#learn-the-scan-geometry) · [Backends](#choose-a-backend) ·
[Benchmarks](#benchmarks-and-examples) · [Implementation notes](docs/advanced.md) · [Citation](#citation)

![Shepp–Logan phantom, parallel-beam sinogram, and TorchTomo filtered backprojection](docs/images/reconstruction.png)

*256 × 256 Shepp–Logan phantom, 180 parallel-beam views, ramp-filtered reconstruction.
Generated with TorchTomo’s CPU backend.*

## Video

https://github.com/user-attachments/assets/8db26793-a738-4d54-9794-d34b3356c6f6

A narrated tour (2:38) of geometry calibration, motion recovery, 3D cone beam and
breast tomosynthesis. Scan data: [FIPS walnut](https://doi.org/10.5281/zenodo.1254206) and
[HTC 2022](https://doi.org/10.5281/zenodo.6984868) (CC BY 4.0), and the TCIA VICTRE trial (CC BY 3.0).
[Download the MP4](docs/videos/TorchTomo.mp4).

## Why TorchTomo?

- **Start with two dependencies:** PyTorch and NumPy; `pip install torchtomo` installs the library.
- **Build reconstruction networks:** batched `nn.Module` projectors and autograd support for learned primal-dual and other unrolled methods.
- **Use a matched operator pair:** `adjoint()` is the transpose of the implemented `forward()`, up to floating-point roundoff in exact mode.
- **Optimize the scanner geometry:** learn view angles, detector shifts, and fan-beam source shifts and distances as tensors.
- **Accelerate on CUDA:** optional runtime-compiled kernels for forward projection, adjoint, FBP, and first-order geometry gradients.
- **Explore 3D helical CT:** experimental cone beam forward/adjoint operators and an optional CT-PD reader.
- **Experiment immediately:** built-in phantoms and six FBP filters: `ramp`, `shepp-logan`, `cosine`, `hamming`, `hann`, and `none`.

## Installation

Requires **Python 3.10+**. Install a PyTorch build appropriate for your device, then:

```bash
pip install torchtomo
```

The default `backend="torch"` needs no compiler. The optional CUDA backend uses
NVRTC from a CUDA-enabled PyTorch installation; it does not require a separate
`nvcc` build or an additional Python dependency.

## Quick start

### Parallel beam

```python
import torch
from torchtomo import ParallelBeam, shepp_logan

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image = shepp_logan(size=256, device=device)  # [1, 1, 256, 256]
projector = ParallelBeam(
    img_size=256, n_angles=180, n_det=256, backend="auto"
).to(device)

sinogram = projector(image)                          # [1, 1, 180, 256]
reconstruction = projector.fbp(sinogram, filter_name="ramp")
print(reconstruction.shape)                          # torch.Size([1, 1, 256, 256])
```

To use Apple Silicon, set `device = torch.device("mps")` when
`torch.backends.mps.is_available()`. Move both the projector and its inputs to
the same device and dtype.

### Fan beam

```python
from torchtomo import FanBeam, shepp_logan

image = shepp_logan(size=256)
projector = FanBeam(img_size=256, n_angles=360, backend="auto")
sinogram = projector(image)                          # [1, 1, 360, 384]
reconstruction = projector.fbp(sinogram, filter_name="hann")
```

Fan beam uses a flat detector. At size 256, the defaults are 384 detector bins
and source-to-isocentre and isocentre-to-detector distances of 512 pixels.
Set `n_det`, `src_dist`, `det_dist`, and `det_spacing` or `det_width` for a
specific acquisition. Fan-beam lengths are in image pixels, the pitch of the
`linspace(-1, 1, img_size)` lattice, so for pixels of `p` mm pass millimetres
divided by `p`. `det_width` spans the first to the last bin centre, and
`det_spacing` is the bin pitch. The image spans `(img_size - 1) * p` mm, so
divide line integrals in millimetres by its half extent,
`(img_size - 1) / 2 * p`, and `fbp` returns attenuation in mm^-1.

## Experimental 3D Cone Beam

`ConeBeam` integrates a 3D volume along explicit source-to-detector segments and
provides their matched discrete adjoint. Source positions have shape
`[views, 3]`; detector element positions have shape `[views, rows, columns, 3]`.
Both use `(x, y, z)` coordinates. The volume shape and voxel spacing use
`(z, y, x)` order. Distances use the same physical unit throughout, and volume
values are attenuation coefficients in its inverse.

```python
from torchtomo import ConeBeam

projector = ConeBeam(
    volume_shape=(32, 128, 128),
    source_positions=sources,
    detector_positions=detector_elements,
    voxel_spacing=(4.0, 3.90625, 3.90625),
    volume_center=(0.0, 0.0, scan_center_z),
    n_samples=192,
    backend="auto",
)
projections = projector(volume)          # [B, 1, views, rows, columns]
adjoint_volume = projector.adjoint(projections)  # [B, 1, Z, Y, X]
reconstruction = projector.fdk(projections)      # flat panels only
```

Provide `sources`, `detector_elements`, and `scan_center_z` from the acquisition
geometry. The same interface handles circular and helical trajectories, flat and
curved detectors, and per-view source offsets. Gradients reach both the volume
and source/detector coordinate tensors. `backward()` aliases `adjoint()`.

`backend="cuda"` (or `"auto"`) runs float32 CUDA tensors on runtime-compiled
kernels: an exact matched forward and adjoint pair, with the geometry gradient
from a kernel of its own, storing nothing per sample. For a 256³ Shepp-Logan
phantom and 360 views of 384 × 384 on an RTX 2080 Ti, a forward projection takes
0.26 s, the adjoint 0.33 s, and a forward with the gradient of every source and
detector position 0.40 s, against 207 s, 232 s, and out of memory on the PyTorch
path ([comparison with ASTRA and LEAP](https://github.com/itu-biai/torchtomo-benchmark/blob/main/libraries/README.md#3d-cone-beam-and-breast-tomosynthesis)).
The default `"torch"` path integrates trilinearly in chunks of `ray_chunk` rays
on any device and dtype; its autograd retains interpolation stencils, so geometry
gradients there fit only small scans.

`fdk(projections, filter_name="ramp")` is Feldkamp-Davis-Kress reconstruction for
flat panels, with its weights derived from the explicit positions: views must be
in orbit order, and the filter runs along the detector axis the source moves
along. An orbit that closes a full turn is halved; shorter scans get no Parker
weights. It runs on both paths and is differentiable in the projections and, on
the PyTorch path, in the geometry. On the scan above it takes 58 ms on the
kernels, against 44 ms for ASTRA's FDK, and agrees with ASTRA's to 0.04%. The
[cone beam examples](benchmark/README.md) include a synthetic check and a TCIA
helical reconstruction pilot. The optional CT-PD reader requires
`pip install 'torchtomo[tcia]'`; it currently accepts uncompressed unsigned
16-bit, single-spectrum, cylindrical-detector data. Measured-data reconstruction
remains experimental.

`torchtomo.ctpd.read_projection(path)` returns a decoded view and its detector
line integrals. The view's `positions(rows, columns)` method generates physical
source and detector coordinates in the CT-PD manual's Cartesian frame.

### Digital breast tomosynthesis

`BreastTomosynthesis` builds a `ConeBeam` for a limited-angle arc: the source
moves on a circle about an axis between it and a stationary flat detector. Angle
0 puts the source above `(0, source_y)`, and positive angles move it toward `+x`,
the direction of increasing detector rows. `angular_range` is the angle from the
first view to the last, both included.

```python
import math

from torchtomo import BreastTomosynthesis

projector = BreastTomosynthesis(
    volume_shape=(57, 336, 408),     # (Z, Y, X)
    n_angles=25,
    angular_range=math.radians(50),
    detector_shape=(752, 384),       # (rows along X, columns along Y)
    pixel_size=0.34,
    source_to_detector=650.0,
    source_to_axis=600.0,
    source_y=-65.28,                 # above the chest-wall edge of the detector
    voxel_spacing=(1.0, 0.34, 0.34),
    volume_center=(x_center, y_center, z_center),
    n_samples=192,
)
```

The projector is differentiable in the volume, in its projections through
`adjoint()`, and in its geometry. `learnable_geometry=True` registers `angles`
(one per view) and `distances` (`source_to_detector`, `source_to_axis`,
`source_y`) as parameters, and positions are rebuilt on every call so optimiser
steps take effect at once. To calibrate only part of the geometry, zero the other
gradients or call `requires_grad_(True)` on one buffer of a fixed projector.

`torchtomo.victre` holds the published geometry of the
[TCIA VICTRE](https://www.cancerimagingarchive.net/collection/victre/) trial and
the projection conversion of the BIAI Lab DBT 2026v1 dataset.
`victre_projector(density, bin_factor=4)` returns the projector on that
dataset's grid, `read_projections(folder)` reads the 25 stored views, and
`convert_projections(views)` returns line integrals, a valid-ray mask, and the
per-view air levels. The readers need `pip install 'torchtomo[tcia]'`.
`backend="cuda"` selects `ConeBeam`'s kernels, including for the geometry
gradient. `fdk(projections, "hann")` filters along tube travel and backprojects;
on a VICTRE phantom it correlates 0.885 with the dataset's own FBP, as the
dataset's filter followed by `adjoint()` does. Like `ConeBeam`, it is
experimental; [`benchmark/dbt`](benchmark/README.md#breast-tomosynthesis)
reconstructs one VICTRE phantom with it.

## Operators and tensor shapes

The 2D projectors use square, single-channel images; the leading dimension batches independent slices.

| Tensor | Shape |
| --- | --- |
| Image | `[batch, 1, img_size, img_size]` |
| Sinogram | `[batch, 1, n_angles, n_det]` |
| Parallel-beam pose | `[n_angles, 2]`: angle, detector shift |
| Fan-beam pose | `[n_angles, 3]`: angle, detector shift, source shift |
| Fan-beam distances | `[3]`: source distance, detector distance, detector width |

| Operation | Meaning | Typical use |
| --- | --- | --- |
| `projector(image)` / `forward(image)` | Forward projection, $A x$ | Simulate measurements; compute data consistency |
| `adjoint(sinogram)` / `backward(sinogram)` | Exact discrete transpose, $A^T y$, in exact mode | Iterative reconstruction; learned primal-dual updates |
| `backproject(sinogram)` | Analytical backprojection with angular normalization and geometry weights | Analytical reconstruction |
| `fbp(sinogram, filter_name="ramp")` | Filtering followed by analytical backprojection | Reconstruct a sinogram; initialize a network |

The discrete adjoint satisfies

```math
\langle A x, y \rangle = \langle x, A^T y \rangle
```

up to floating-point roundoff. Analytical `backproject()` includes different
interpolation and normalization, so use `adjoint()` when an algorithm requires
the transpose of the forward operator.

Angles are in **radians**, and lateral shifts and fan-beam distances are in
**pixels**. Default views cover `[0, π)` for parallel beam and `[0, 2π)` for fan
beam, without repeating the endpoint. Supply `angles=` for explicit views.
`circle=True` masks the image to its inscribed circle. With `circle=False`
fan-beam rays cover the whole square image, corners included, and the default
`n_samples` grows with the longer rays.

## Differentiate through reconstruction

Both projection and adjoint operations participate in autograd. This example
computes an image gradient from a measurement-space loss:

```python
import torch
import torch.nn.functional as F
from torchtomo import ParallelBeam, shepp_logan

projector = ParallelBeam(img_size=64, n_angles=90)
measurements = projector(shepp_logan(size=64)).detach()
image = torch.zeros(1, 1, 64, 64, requires_grad=True)

loss = F.mse_loss(projector(image), measurements)
loss.backward()
print(image.grad.shape)  # torch.Size([1, 1, 64, 64])
```

`projector.adjoint(y)` also differentiates with respect to `y`, so gradients
reach the dual network in a learned primal-dual update. `projector.backward(y)`
is its equivalent operator method; `loss.backward()` is PyTorch’s autograd call.

## Learn the scan geometry

Each view of a 2D projector has a pose tensor. With `learnable_geometry=True`, it becomes an
`nn.Parameter` that an optimizer can update. Fan beam also registers its
`distances` tensor as a parameter.

```python
import torch
from torchtomo import ParallelBeam, shepp_logan

reference = ParallelBeam(img_size=64, n_angles=90)
reference.set_pose(detector_shift=3.0)
measurements = reference(shepp_logan(size=64)).detach()

projector = ParallelBeam(img_size=64, n_angles=90, learnable_geometry=True)
optimizer = torch.optim.Adam(projector.parameters(), lr=0.05)

optimizer.zero_grad()
reconstruction = projector.fbp(measurements)
loss = (projector(reconstruction) - measurements).square().mean()
loss.backward()
print(projector.pose.grad.shape)  # torch.Size([90, 2])
optimizer.step()
```

This demonstrates one optimization step. For a full centre-of-rotation recovery
experiment, run [`benchmark/calibrate_geometry.py`](benchmark/calibrate_geometry.py).
For measured scans and motion correction, see the
[geometry benchmarks](https://github.com/itu-biai/torchtomo-benchmark/tree/main/geometry)
and the [paper](https://arxiv.org/abs/2612.22915), which evaluates centre-of-rotation
calibration on seven measured scans and per-view motion recovery in simulation.

Fixed calibrated geometry can be written with `set_pose(...)` and, for fan
beam, `set_distances(...)`. Pose and distances are saved in the state dict.
See [the geometry notes](docs/advanced.md#differentiable-geometry) for gradients,
checkpoint compatibility, and measured calibration results.

## Choose a backend

| Backend | Geometries | Execution |
| --- | --- | --- |
| `"torch"` (default) | Parallel, fan, cone, tomosynthesis | PyTorch operations on CPU, CUDA, or MPS |
| `"auto"` | Parallel, fan, cone, tomosynthesis | Selects `"cuda"` when NVRTC loads; otherwise `"torch"` |
| `"cuda"` | Parallel, fan, cone, tomosynthesis | Runtime-compiled kernels for float32 CUDA tensors; PyTorch fallback for other devices/dtypes or unavailable NVRTC |
| `"triton"` | Parallel | Optional fused Triton kernels where supported; PyTorch fallback otherwise |

```python
from torchtomo import ParallelBeam

projector = ParallelBeam(img_size=512, n_angles=360, backend="auto")
print(projector.backend)  # Backend selected at construction
```

The CUDA backend compiles kernels on first use and caches them under
`~/.cache/torchtomo`. Set `TORCHTOMO_KERNEL_CACHE` to override the directory;
an empty value disables the disk cache. Geometry gradients on CUDA kernels
support first-order differentiation; use the PyTorch path for higher orders.

`approximate=True` with `"cuda"` or `"auto"` trades the exact transpose pair for
faster texture interpolation and pixel-driven backprojection. Keep the default
`False` for algorithms that depend on adjoint consistency. The
[implementation notes](docs/advanced.md) explain this tradeoff, Triton geometry
fallbacks, sparse adjoints, and the parallel-beam grid-cache budget.

## Benchmarks and examples

Recorded **0.4.0** operator timings: 512 × 512, batch 4, 360 views, RTX 2080 Ti,
PyTorch 2.4.0+cu121. Mean milliseconds per call after three warmups, over 20 calls:

| Geometry | Backend | Forward | Adjoint | FBP |
| --- | --- | ---: | ---: | ---: |
| Parallel | PyTorch | 17.852 | 37.426 | 14.292 |
| Parallel | CUDA, exact | 2.196 | 1.963 | 0.635 |
| Fan | PyTorch | 16.089 | 50.901 | 14.891 |
| Fan | CUDA, exact | 2.720 | 2.983 | 1.095 |

These are measurements on one setup. Find the configurations, raw JSON,
reconstruction figures, and comparisons with LEAP, torch-radon, and ASTRA in
[torchtomo-benchmark’s 0.4.0 results](https://github.com/itu-biai/torchtomo-benchmark/blob/main/libraries/results/0.4.0/README.md).

The core operator experiments use the library’s own dependencies:

```bash
make benchmark-speed      # Available devices and backends
make benchmark-adjoint    # 500 inner-product pairs in float64
make benchmark-calibrate  # Recover a simulated 3 px axis offset
make benchmark-angles     # Learn a 12-view sampling pattern
```

See [`benchmark/README.md`](benchmark/README.md) for details. The companion
[torchtomo-benchmark](https://github.com/itu-biai/torchtomo-benchmark) repository
also provides classical, supervised, and self-supervised reconstruction
pipelines on ellipse phantoms and CT slices, plus measured-scan calibration.
It holds the scripts and recorded results behind every table and figure of the
[paper](https://arxiv.org/abs/2612.22915); results from either repository should
be reported with a [citation](#citation) of the paper.

## Upgrading existing code

- **`backward()` computes the exact discrete adjoint.** Use `backproject()` to retain the earlier analytical-backprojection behavior. Models trained with the earlier operator may need retraining or step-size retuning.
- **Version 0.3 changed the FBP ramp filter.** FBP-based results from older versions are not directly comparable with current results.
- **Version 0.4 adds differentiable geometry.** Older checkpoints that stored only `angles` still load with `strict=True`.

Details and the recorded before/after measurements are in the
[migration and implementation notes](docs/advanced.md).

## Development and contributions

```bash
git clone https://github.com/itu-biai/torchtomo.git
cd torchtomo
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
make test
make lint
make build
```

Bug reports and contributions are welcome through
[GitHub issues](https://github.com/itu-biai/torchtomo/issues) and pull requests.
For an operator issue, include your TorchTomo/PyTorch versions, device, dtype,
geometry, backend, and a minimal reproducible example. CI tests Python 3.10–3.13;
release publishing is configured in [`.github/workflows/`](.github/workflows).

## Citation

If you use TorchTomo, its operators, or results from
[torchtomo-benchmark](https://github.com/itu-biai/torchtomo-benchmark) in a
publication, please cite:

> M. O. Unal, H. Taşkın, M. Ertas, and I. Yildirim, "TorchTomo: Differentiable
> Scan Geometry for CT Self-Calibration and Motion Recovery," arXiv:2612.22915, 2026.

```bibtex
@misc{unal2026torchtomo,
  title         = {{TorchTomo}: Differentiable Scan Geometry for {CT} Self-Calibration and Motion Recovery},
  author        = {Unal, Mehmet Ozan and Ta{\c{s}}k{\i}n, Hasan and Ertas, Metin and Yildirim, Isa},
  year          = {2026},
  eprint        = {2612.22915},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  doi           = {10.48550/arXiv.2612.22915},
  url           = {https://arxiv.org/abs/2612.22915}
}
```

GitHub's **Cite this repository** button reads the same reference from
[`CITATION.cff`](CITATION.cff). Please also state the TorchTomo version or commit
you used, since operator behaviour changes between releases (see
[Upgrading existing code](#upgrading-existing-code)).

## License and attribution

Developed by **BIAI Lab**. TorchTomo is licensed under
[Creative Commons Attribution–NonCommercial 4.0 International](LICENSE).
Non-commercial use, sharing, and adaptation require attribution. Commercial use
by third parties requires prior written permission from the authors.

Attribution in academic work means [citing the paper](#citation). Elsewhere,
link this repository and state the version or commit used.
