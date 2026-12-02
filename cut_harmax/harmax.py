import math

import torch

IGNORE_INDEX: int = -100


def harmax_logits(
    e: torch.Tensor, c: torch.Tensor, n: float, eps: float
) -> torch.Tensor:
    """Harmonic logits z_bj = -n * log d_bj, materialised as [B, V].

    d_bj^2 = max(||x_b||^2 + ||w_j||^2 - 2 x_b.w_j, 0) + eps. softmax(z) is HarMax:
    p_bj = d_bj^-n / sum_k d_bk^-n. Reference implementation; also used on CPU.
    """
    if e.dtype in (torch.bfloat16, torch.float16):
        e, c = e.float(), c.float()
    d2 = (e * e).sum(-1, keepdim=True) + (c * c).sum(-1) - 2.0 * (e @ c.T)
    return -0.5 * n * torch.log(d2.clamp_min(0.0) + eps)


def harmax_nll_reference(
    e: torch.Tensor, c: torch.Tensor, targets: torch.Tensor, n: float, eps: float
) -> torch.Tensor:
    """Per-row -log p_y. e: [B, D], c: [V, D], targets: [B]."""
    z = harmax_logits(e, c, n, eps)
    return torch.logsumexp(z, dim=-1) - z.gather(1, targets[:, None]).squeeze(1)


def _kernel_nll(e, c, targets, n, eps):
    if e.size(0) == 0:
        return harmax_nll_reference(e, c, targets, n, eps)
    return _HarMaxNLL.apply(e, c, targets, n, eps)


class _HarMaxNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, c, targets, n, eps):
        from cut_harmax.harmax_kernels import harmax_nll_forward

        nll, lse = harmax_nll_forward(e, c, targets, n, eps)
        ctx.save_for_backward(e, c, targets, lse)
        ctx.n, ctx.eps = n, eps
        return nll

    @staticmethod
    def backward(ctx, grad_out):
        from cut_harmax.harmax_kernels import harmax_backward

        e, c, targets, lse = ctx.saved_tensors
        de, dc = harmax_backward(grad_out, e, c, targets, lse, ctx.n, ctx.eps)
        return de, dc, None, None, None


def _harmax_loss(
    nll_fn,
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
    n: float | None,
    ignore_index: int,
    reduction: str,
    shift: bool,
    eps: float,
) -> torch.Tensor:
    assert e.shape[:-1] == targets.shape, (e.shape, targets.shape)
    assert e.size(-1) == c.size(1)
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unknown reduction {reduction}")
    if n is None:
        n = math.sqrt(c.size(1))

    if shift:
        e = e[..., :-1, :]
        targets = targets[..., 1:]
    out_shape = targets.shape

    e = e.reshape(-1, e.size(-1))
    targets = targets.reshape(-1)
    valid = (targets != ignore_index).nonzero().squeeze(1)

    # Gathering the valid rows keeps ignore_index out of the kernels; autograd scatters the
    # gradient back to e.
    nll = nll_fn(e[valid].contiguous(), c.contiguous(), targets[valid].contiguous(), n, eps)

    if reduction == "sum":
        return nll.sum()
    if reduction == "mean":
        return nll.sum() / valid.numel()
    return nll.new_zeros(targets.numel()).index_put((valid,), nll).view(out_shape)


def cut_harmax_loss(
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
    n: float | None = None,
    ignore_index: int = IGNORE_INDEX,
    reduction: str = "mean",
    shift: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Harmonic loss without materialising the [tokens, vocab] distance matrix.

    loss = -log p_y with p_j = d_j^-n / sum_k d_k^-n and d_j = ||e - c_j||_2
    (Baek et al., arXiv 2502.01628). On CUDA this runs fused Triton kernels (fp32
    accumulation); elsewhere it falls back to the materialising reference.

    Args:
        e: embeddings [..., D].
        c: class prototypes [V, D], same dtype as e (fp32, bf16 or fp16).
        targets: class indices [...].
        n: harmonic exponent. Defaults to sqrt(D), the paper's recommendation for large models.
        ignore_index: targets with this value contribute nothing.
        reduction: "mean" (over non-ignored targets), "sum" or "none".
        shift: predict targets[..., 1:] from e[..., :-1, :]. With "none" the result has the
            shape of targets[..., 1:].
        eps: added to the squared distance; keeps log and 1/d^2 finite when e == c_j.
    """
    if e.dtype != c.dtype:
        raise ValueError(f"e and c must have the same dtype, got {e.dtype} and {c.dtype}")
    use_kernel = e.is_cuda and e.dtype in (torch.float32, torch.bfloat16, torch.float16)
    return _harmax_loss(
        _kernel_nll if use_kernel else harmax_nll_reference,
        e, c, targets, n, ignore_index, reduction, shift, eps,
    )  # fmt: skip


def harmax_loss_reference(
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
    n: float | None = None,
    ignore_index: int = IGNORE_INDEX,
    reduction: str = "mean",
    shift: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """cut_harmax_loss computed by plain autograd over the materialised logits."""
    return _harmax_loss(
        harmax_nll_reference, e, c, targets, n, ignore_index, reduction, shift, eps
    )
