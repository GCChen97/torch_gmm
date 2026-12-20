# torch_gmm

Evaluate Gaussian mixtures at 3D points with PyTorch and optional CUDA kernels.

Given a point cloud and a set of Gaussian components, `torch_gmm` finds nearby
components for each point, sums their kernel weights, and blends their features.
The local operators store the matching point–component pairs, avoiding a dense
`[P, G]` weight matrix when neighborhoods are sparse.

## Installation

Use Python 3.8+ and PyTorch 2.0+. Install the PyTorch build for your platform
first, then run these commands from the repository root.

```bash
python -m pip install setuptools wheel
python -m pip install -e . --no-build-isolation
python -c "import torch_gmm as gmm; print(gmm.has_cuda_extension())"
```

The build uses the active environment's PyTorch. If PyTorch has CUDA support
and can see a GPU at build time, installation compiles `torch_gmm._C`. This
requires a compatible CUDA toolkit with `nvcc` and a C++ compiler. Otherwise,
installation skips the extension and the check prints `False`. The PyTorch
implementation works on CPU.

## Quick start

Two Gaussians carry different features. A point halfway between their centers
receives equal contributions from both.

```python
import torch
import torch_gmm as gmm

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], device=device)
m = torch.tensor([[0., 0., 0.], [2., 0., 0.]], device=device)
s = torch.ones_like(m)
R = torch.eye(3, device=device).repeat(2, 1, 1)
feat = torch.eye(2, device=device)

density, blended = gmm.local_agg_gmm(x, m, s, R, feat)
print(density)  # approximately [1.1353, 1.2131, 1.1353]
print(blended[1])  # approximately [0.5, 0.5]
```

Use float32 tensors on the same device. The example uses three query points
(`P`), two Gaussians (`G`), and two feature channels (`C`).

| Input | Shape | Meaning |
| --- | --- | --- |
| `x` | `[P, 3]` | Query positions |
| `m` | `[G, 3]` | Gaussian centers |
| `s` | `[G, 3]` | Positive standard deviations along local axes |
| `R` | `[G, 3, 3]` | Rotations with covariance `R @ diag(s²) @ R.T` per Gaussian |
| `feat` | `[G, C]` or `None` | Per-Gaussian features |

For each retained pair, the kernel weight is $w = \exp(-d^2/2)$, where $d$
is the Mahalanobis distance. The output `density` has shape `[P]` and sums
these weights. It can exceed one. The output `blended` has shape `[P, C]`
and contains the weighted mean by default.

- Set `normalize_feat=False` for the weighted sum.
- Pass `feat=None` to skip feature aggregation and return `(density, None)`.
- Set `ret_idx=True` to append the point and Gaussian index arrays to the result.

## Choosing a neighborhood

By default, `local_agg_gmm` uses an axis-aligned bounding box extending three
standard deviations along each world axis. Increase `num_sigma` to include
more distant contributions. Set `mahal_filter=True` to discard box corners
outside the corresponding ellipsoid.

To inspect the pairs directly, use the tensors from the quick start.

```python
covs = R @ torch.diag_embed(s.square()) @ R.transpose(-1, -2)
idx_pts, idx_gs = gmm.find_pairs_3D(
    x, m, covs, num_sigma=1.5, mahal_filter=True, backend="auto"
)
print(sorted(zip(idx_pts.tolist(), idx_gs.tolist())))
# [(0, 0), (1, 0), (1, 1), (2, 1)]
```

Each entry `k` links point `idx_pts[k]` to Gaussian `idx_gs[k]`. Pair order
can vary across backends. Both `find_pairs_3D` and `find_pairs_1D` accept
`backend="auto"`, `"torch"`, or `"cuda"`. The 1D operator takes vectors of
points, centers, and interval half-widths.

## Aggregation formulas

At a query point, let $K_j$ and $f_j$ be the density and feature of each neighboring Gaussian $j$.

**GMM** — density and normalized features

$$
D = \sum_j K_j, \qquad F = \frac{\sum_j K_j f_j}{D}.
$$

**GOF** — occupancy and semantics, with opacity $o_j$ and PDF factor $a_j$

$$
O = 1 - \prod_j (1 - K_j), \qquad S = \frac{\sum_j w_j f_j}{\sum_j w_j}, \qquad w_j = o_j a_j K_j.
$$

## Reusing weights across feature sets

When several feature sets share the same geometry, compute the pairs and
weights once. Recompute them whenever the points, Gaussian geometry, or
neighborhood settings change.

```python
density, weights, i, j = gmm.local_agg_gmm_density(x, m, s, R)
features = gmm.local_agg_gmm_feat(weights, density, feat, i, j)
colors = gmm.local_agg_gmm_feat(weights, density, torch.sigmoid(m), i, j)
torch.testing.assert_close(features, blended)
```

## Training and inference

`local_agg_gmm` selects the CUDA extension when it is loaded and all inputs
are CUDA tensors. Use `perf_mode="train"` (default) for forward and backward
passes or `perf_mode="infer"` for forward-only workloads. Use
`torch.inference_mode()` to disable gradient tracking during inference.

The local GMM backward pass computes gradients for Gaussian parameters and
features. It treats query positions and the discrete pair selection as fixed.

## Related operators

| Function | Use |
| --- | --- |
| `global_agg_gmm` | Evaluate all point–Gaussian combinations with optional opacity |
| `local_agg_gmm_torch` | Run the PyTorch implementation explicitly |
| `local_agg_sqmm` | Aggregate superquadrics with two shape parameters per component |
| `local_agg_gof` | Compute occupancy, weighted semantic features, and the raw kernel sum |

See the [public exports](src/torch_gmm/__init__.py) and [tests](tests/) for
additional entry points and examples.

## Development

```bash
python -m pip install pytest numpy
python -m pytest -q tests
```

Reinstall the package after editing [CUDA or C++ sources](csrc/). GPU tests
require a CUDA device. The optional [NPZ benchmark](tests/test_local_agg_gmm_npz_bench.py)
reads a local sample specified by `TORCH_GMM_NPZ_PATH` and skips missing data.

## License

`torch_gmm` is available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
It grants MIT-style permissions except to Anthropic and the other parties
defined in Section 2.
