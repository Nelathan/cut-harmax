# PLAN.md

Open items for `cut_harmax`.

- **Backward performance and memory.** Measured on an RTX 4070 SUPER (bf16, B=4096, D=2048, V=32768, forward+backward): about 0.63 s against 0.45 s for the materialising torch reference, with about 0.3 GB peak extra memory against 3.7 GB. The backward is bound by fp32 `atomic_add` into `dE` and `dC`, and `dC` is a full `[V, D]` fp32 buffer. Options: CCE-style locked bf16 accumulation, grid over V tiles with a loop over B tiles so `dC` needs no atomics, split-K style partial buffers. Benchmark properly against CCE's cross-entropy at the same size, and tune block sizes per GPU (they currently fit 100 KB of shared memory).
- **Gradient filtering.** CCE skips tiles whose softmax contribution is below bf16 precision. With HarMax and `n ~ sqrt(D)` `p` is heavy-tailed, so this needs a measurement of how sparse `p` actually is before it is worth it. The term `p_j * n / d2_j` also depends on `d2_j`, so the filter threshold is not simply `p < eps`.
- **Near-match precision.** `d2` via the dot-product expansion has noise ~ `|x|^2 * 1e-7`; for `x ~ w_y` the loss and gradient are limited by that, not by `eps`. Check whether a difference-based second pass for the target column (and the closest column) is needed in training.
- **Exponent schedule.** `n` is a fixed float. The paper uses constant `n`; try annealing, and `n` per layer or learnable.
- **Integration with HF models.** A `transformers` patch like `cut_cross_entropy.transformers` (tied embeddings: the same matrix is input embedding and prototypes; the paper ties them).
- **Sampling.** `harmax_sample` materialises `[rows, V]`; a fused version (Gumbel-max over tiles) would avoid that for large batches.
- **Relation to ELSA.** Harmonic loss is a supervised prototype pull/push on the output (`x` toward `w_y`, away from the other `w_j`, weighted by `1/d2`). ELSA is an unsupervised centroid pull on internal activations. Topic for later: whether the same tiled kernel serves both.
