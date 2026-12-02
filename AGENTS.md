# AGENTS.md

## What this repo is

A fork of Apple's [ml-cross-entropy](https://github.com/apple/ml-cross-entropy) (Cut Cross-Entropy, CCE). `cut_cross_entropy/` is upstream and untouched. `cut_harmax/` adds a memory-efficient harmonic loss (HarMax; Baek, Liu, Tyagi, Tegmark, arXiv 2502.01628) in the CCE style: tiled Triton kernels that never materialise the `[tokens, vocab]` matrix.

## Layout

- `cut_harmax/harmax.py`: public API `cut_harmax_loss`; materialising reference (`harmax_logits`, `harmax_loss_reference`) used by tests and as the CPU path; the autograd function.
- `cut_harmax/harmax_kernels.py`: Triton forward and backward kernels and their launchers. Block sizes are constants at the top, tuned on an RTX 4070 SUPER (100 KB shared memory).
- `cut_harmax/harmax_sampling_inference.py`: `harmax_sample`.
- `tests/test_harmax.py`: HarMax tests. `tests/test_cce_*.py` are upstream's.

## Running

Environment (worked here; Python 3.14, torch 2.15 cu132, triton 3.9):

```
uv venv -p /usr/bin/python .venv
uv pip install -p .venv/bin/python torch triton pytest numpy -e .
.venv/bin/python -m pytest tests/test_harmax.py
```

CUDA tests skip without a GPU; the CPU tests check the definition and the gradient formula. Triton prints a harmless `TRITON_DEFAULT_FP_FUSION` warning.

## Math contract

For a row `x` and prototypes `w_j`, with `d2_j = max(|x|^2 + |w_j|^2 - 2 x.w_j, 0) + eps`:

- harmonic logit `z_j = -n * log d_j = -(n/2) * log d2_j`, so `p_j = d_j^-n / sum_k d_k^-n = softmax(z)_j`.
- loss `= -log p_y = logsumexp(z) - z_y`. Plain cross-entropy on `z`.
- `n` defaults to `sqrt(D)` (paper's recommendation for large models; `n = 1` for small algorithmic tasks). `n` is the exponent on the distance `d`, not on `d2`. The authors' code (KindXiaoming/grow-crystals) raises the squared distance to `-pow_n`, i.e. our `n = 2 * pow_n`.
- Gradient: `G_bj = (p_bj - [j == y_b]) * (-n / d2_bj)`; `dx_b = sum_j G_bj (x_b - w_j) = (sum_j G_bj) x_b - (G W)_b`; `dw_j = sum_b G_bj (w_j - x_b) = (sum_b G_bj) w_j - (G^T X)_j`. No 3D tensors.
- Numerics: fp32 accumulation everywhere; the online log-sum-exp keeps a running max (tile maxima are combined in torch); `eps` (default 1e-6) is added to `d2` and keeps the loss and `1/d2` finite for `x == w_j`. `d2` comes from the expansion, so near `x ~ w_j` it has absolute noise ~ `|x|^2 * 1e-7`; `eps` does not cover that. `G` is rounded to the input dtype once and used for both the matmuls and the row/column sums.
- Ignored targets are dropped before the kernels (rows are gathered); `reduction="mean"` divides by the number of non-ignored targets; `shift=True` pairs `e[..., :-1, :]` with `targets[..., 1:]`.

## Working rules

- Do not commit, push, or open PRs without the maintainer's review; the maintainer pushes.
- Change only what the task needs; no cosmetic edits. Fix causes, not symptoms. Remove old shapes instead of working around them.
- Tests test behaviour (definition, gradient, kernel against reference), not implementation details. Change tests when the design changes, not to get back to green.
- Do not edit `cut_cross_entropy/`.
- Keep the GPU load modest in tests: it may be shared with training jobs.
