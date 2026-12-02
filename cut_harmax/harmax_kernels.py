"""Triton kernels for the HarMax loss.

With squared distance d2_bj = ||x_b||^2 + ||w_j||^2 - 2 x_b.w_j the harmonic logit is
z_bj = -n/2 * log(max(d2_bj, 0) + eps), and the loss is the cross-entropy on z. Neither
kernel materialises the [B, V] matrix: each program handles a [BLOCK_B, BLOCK_V] tile and
loops over D in BLOCK_D chunks.
"""

import torch
import triton
import triton.language as tl

BLOCK_B = 128
BLOCK_V = 128
BLOCK_D = 16
NUM_WARPS = 8
NUM_STAGES = 3  # fp32 inputs use one stage fewer to fit in shared memory


@triton.jit
def _logits_tile(
    E,
    C,
    offs_b,
    offs_v,
    mask_b,
    mask_v,
    D,
    n,
    eps,
    BLOCK_D: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """z = -n/2 log(d2 + eps) and d2 + eps for one tile, accumulated in fp32."""
    acc = tl.zeros((BLOCK_B, BLOCK_V), dtype=tl.float32)
    xx = tl.zeros((BLOCK_B,), dtype=tl.float32)
    ww = tl.zeros((BLOCK_V,), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        e = tl.load(
            E + offs_b[:, None] * D + offs_d[None, :],
            mask=mask_b[:, None] & mask_d[None, :],
            other=0.0,
        )
        c = tl.load(
            C + offs_v[:, None] * D + offs_d[None, :],
            mask=mask_v[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc = tl.dot(e, tl.trans(c), acc, input_precision="ieee")
        ef = e.to(tl.float32)
        cf = c.to(tl.float32)
        xx += tl.sum(ef * ef, axis=1)
        ww += tl.sum(cf * cf, axis=1)
    d2 = tl.maximum(xx[:, None] + ww[None, :] - 2.0 * acc, 0.0) + eps
    return -0.5 * n * tl.log(d2), d2


@triton.jit
def _forward_kernel(
    E,
    C,
    T,
    PARTIAL_MAX,
    PARTIAL_SUM,
    TARGET_Z,
    B,
    V,
    D,
    n,
    eps,
    BLOCK_B: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_v = tl.program_id(1)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_b = offs_b < B
    mask_v = offs_v < V

    z, _ = _logits_tile(
        E, C, offs_b, offs_v, mask_b, mask_v, D, n, eps, BLOCK_D, BLOCK_B, BLOCK_V
    )
    z = tl.where(mask_v[None, :], z, float("-inf"))
    m = tl.max(z, axis=1)
    s = tl.sum(tl.exp(z - m[:, None]), axis=1)
    tl.store(PARTIAL_MAX + pid_v * B + offs_b, m, mask=mask_b)
    tl.store(PARTIAL_SUM + pid_v * B + offs_b, s, mask=mask_b)

    # Exactly one V tile contains each row's target, so this store has a single writer.
    t = tl.load(T + offs_b, mask=mask_b, other=-1)
    hit = offs_v[None, :] == t[:, None]
    zt = tl.sum(tl.where(hit, z, 0.0), axis=1)
    in_tile = (t >= pid_v * BLOCK_V) & (t < (pid_v + 1) * BLOCK_V)
    tl.store(TARGET_Z + offs_b, zt, mask=mask_b & in_tile)


@triton.jit
def _backward_kernel(
    E,
    C,
    T,
    LSE,
    GRAD_OUT,
    DE,
    DC,
    B,
    V,
    D,
    n,
    eps,
    BLOCK_B: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_v = tl.program_id(1)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_b = offs_b < B
    mask_v = offs_v < V

    z, d2 = _logits_tile(
        E, C, offs_b, offs_v, mask_b, mask_v, D, n, eps, BLOCK_D, BLOCK_B, BLOCK_V
    )
    lse = tl.load(LSE + offs_b, mask=mask_b, other=0.0)
    go = tl.load(GRAD_OUT + offs_b, mask=mask_b, other=0.0)
    t = tl.load(T + offs_b, mask=mask_b, other=-1)

    # dz/dx = -n (x - w) / d2, so with G_bj = (p_bj - [j == y_b]) * (-n / d2_bj) * grad_out_b
    # the gradient is dx_b = sum_j G_bj (x_b - w_j).
    p = tl.exp(z - lse[:, None])
    y = (offs_v[None, :] == t[:, None]).to(tl.float32)
    g = (p - y) * (-n / d2) * go[:, None]
    g = tl.where(mask_b[:, None] & mask_v[None, :], g, 0.0)

    # Round G once and use the rounded value for both the matmuls and the row/column sums, so
    # that the result is the exact gradient of a slightly perturbed G.
    g = g.to(E.dtype.element_ty)
    gf = g.to(tl.float32)
    row_sum = tl.sum(gf, axis=1)
    col_sum = tl.sum(gf, axis=0)

    # dE_b = sum_j G_bj (x_b - w_j) = row_sum_b x_b - G @ W
    # dW_j = sum_b G_bj (w_j - x_b) = col_sum_j w_j - G^T @ X
    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        e = tl.load(
            E + offs_b[:, None] * D + offs_d[None, :],
            mask=mask_b[:, None] & mask_d[None, :],
            other=0.0,
        )
        c = tl.load(
            C + offs_v[:, None] * D + offs_d[None, :],
            mask=mask_v[:, None] & mask_d[None, :],
            other=0.0,
        )
        de = row_sum[:, None] * e.to(tl.float32) - tl.dot(g, c, input_precision="ieee")
        dc = col_sum[:, None] * c.to(tl.float32) - tl.dot(
            tl.trans(g), e, input_precision="ieee"
        )
        tl.atomic_add(
            DE + offs_b[:, None] * D + offs_d[None, :],
            de,
            mask=mask_b[:, None] & mask_d[None, :],
        )
        tl.atomic_add(
            DC + offs_v[:, None] * D + offs_d[None, :],
            dc,
            mask=mask_v[:, None] & mask_d[None, :],
        )


def _num_stages(e: torch.Tensor) -> int:
    return NUM_STAGES - 1 if e.dtype == torch.float32 else NUM_STAGES


def harmax_nll_forward(
    e: torch.Tensor, c: torch.Tensor, targets: torch.Tensor, n: float, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row NLL and log-sum-exp of z. e: [B, D], c: [V, D], targets: [B], all contiguous."""
    B, D = e.shape
    V = c.size(0)
    n_v_tiles = triton.cdiv(V, BLOCK_V)
    partial_max = torch.empty(n_v_tiles, B, device=e.device, dtype=torch.float32)
    partial_sum = torch.empty(n_v_tiles, B, device=e.device, dtype=torch.float32)
    target_z = torch.empty(B, device=e.device, dtype=torch.float32)

    grid = (triton.cdiv(B, BLOCK_B), n_v_tiles)
    _forward_kernel[grid](
        e, c, targets, partial_max, partial_sum, target_z, B, V, D, n, eps,
        BLOCK_B=BLOCK_B, BLOCK_V=BLOCK_V, BLOCK_D=BLOCK_D,
        num_warps=NUM_WARPS, num_stages=_num_stages(e),
    )  # fmt: skip

    m = partial_max.amax(dim=0)
    lse = m + torch.log((torch.exp(partial_max - m) * partial_sum).sum(dim=0))
    return lse - target_z, lse


def harmax_backward(
    grad_out: torch.Tensor,
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    n: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients w.r.t. e and c, accumulated in fp32 buffers and cast to the input dtypes."""
    B, D = e.shape
    V = c.size(0)
    de = torch.zeros(B, D, device=e.device, dtype=torch.float32)
    dc = torch.zeros(V, D, device=e.device, dtype=torch.float32)

    grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(V, BLOCK_V))
    _backward_kernel[grid](
        e, c, targets, lse, grad_out.float().contiguous(), de, dc, B, V, D, n, eps,
        BLOCK_B=BLOCK_B, BLOCK_V=BLOCK_V, BLOCK_D=BLOCK_D,
        num_warps=NUM_WARPS, num_stages=_num_stages(e),
    )  # fmt: skip
    return de.to(e.dtype), dc.to(c.dtype)
