import math

import pytest
import torch

from cut_harmax import cut_harmax_loss, harmax_loss_reference, harmax_sample

skip_no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Test requires CUDA")


def _naive_loss(e, c, targets, n, eps):
    """-log p_y straight from the definition, with explicit differences (no ||x||^2 expansion)."""
    d2 = ((e[:, None, :] - c[None, :, :]) ** 2).sum(-1) + eps
    p = d2 ** (-n / 2)
    p = p / p.sum(-1, keepdim=True)
    return -torch.log(p.gather(1, targets[:, None]).squeeze(1))


def _near_prototypes(B, V, D, dtype, device, noise=0.7, p_correct=0.7, seed=0):
    """Embeddings near a prototype; targets match that prototype with probability p_correct,
    so the softmax is peaked and both the pull and the push terms of the gradient matter."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = torch.randn(V, D, generator=g, dtype=torch.float32)
    src = torch.randint(0, V, (B,), generator=g)
    e = c[src] + noise * torch.randn(B, D, generator=g)
    rand_t = torch.randint(0, V, (B,), generator=g)
    targets = torch.where(torch.rand(B, generator=g) < p_correct, src, rand_t)
    return e.to(device, dtype), c.to(device, dtype), targets.to(device)


def _rel_err(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


# ---- definition and gradient, CPU, float64 ----


def test_reference_matches_definition():
    e, c, t = _near_prototypes(16, 50, 12, torch.float64, "cpu")
    for n in (1.0, math.sqrt(12), 12.0):
        got = harmax_loss_reference(e, c, t, n=n, reduction="none")
        torch.testing.assert_close(got, _naive_loss(e, c, t, n, 1e-6), rtol=1e-9, atol=1e-9)


def test_default_exponent_is_sqrt_d():
    e, c, t = _near_prototypes(8, 20, 16, torch.float64, "cpu")
    torch.testing.assert_close(
        harmax_loss_reference(e, c, t), harmax_loss_reference(e, c, t, n=4.0)
    )


def test_gradcheck():
    e, c, t = _near_prototypes(5, 11, 6, torch.float64, "cpu", noise=0.5)
    e.requires_grad_()
    c.requires_grad_()
    assert torch.autograd.gradcheck(
        lambda e, c: harmax_loss_reference(e, c, t, n=2.5, reduction="sum"), (e, c)
    )


def test_analytic_gradient():
    # dL/dx_b = sum_j G_bj (x_b - w_j), dL/dw_j = -sum_b G_bj (x_b - w_j),
    # G_bj = (p_bj - [j == y_b]) * (-n / d2_bj): the formula the Triton backward implements.
    n, eps = 3.0, 1e-6
    e, c, t = _near_prototypes(7, 13, 9, torch.float64, "cpu")
    e.requires_grad_()
    c.requires_grad_()
    harmax_loss_reference(e, c, t, n=n, reduction="sum", eps=eps).backward()

    diff = e.detach()[:, None, :] - c.detach()[None, :, :]
    d2 = (diff**2).sum(-1) + eps
    p = torch.softmax(-0.5 * n * torch.log(d2), -1)
    G = (p - torch.nn.functional.one_hot(t, 13)) * (-n / d2)
    torch.testing.assert_close(e.grad, (G[:, :, None] * diff).sum(1))
    torch.testing.assert_close(c.grad, -(G[:, :, None] * diff).sum(0))


# ---- behaviour ----


def test_moving_toward_target_prototype_lowers_loss():
    # Two prototypes, x on the segment between them: moving along the segment toward the target
    # shrinks d_y / d_other, moving toward the other prototype grows it.
    torch.manual_seed(0)
    c = torch.randn(2, 16, dtype=torch.float64)
    s = torch.linspace(0.05, 0.95, 10, dtype=torch.float64)[:, None]
    e = (1 - s) * c[0] + s * c[1]
    t = torch.zeros(10, dtype=torch.long)
    base = harmax_loss_reference(e, c, t, reduction="none")
    toward_target = e + 0.02 * (c[0] - e)
    toward_other = e + 0.02 * (c[1] - e)
    assert (harmax_loss_reference(toward_target, c, t, reduction="none") < base).all()
    assert (harmax_loss_reference(toward_other, c, t, reduction="none") > base).all()


def test_gradient_step_on_embedding_and_prototype_lowers_loss():
    e, c, t = _near_prototypes(32, 40, 16, torch.float64, "cpu")
    e.requires_grad_()
    c.requires_grad_()
    loss = harmax_loss_reference(e, c, t)
    loss.backward()
    with torch.no_grad():
        after = harmax_loss_reference(e - 1e-3 * e.grad, c - 1e-3 * c.grad, t)
    assert after < loss


def test_exact_match_is_finite():
    c = torch.randn(30, 8, dtype=torch.float64)
    t = torch.arange(10)
    e = c[t].clone().requires_grad_()
    c.requires_grad_()
    loss = harmax_loss_reference(e, c, t)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(e.grad).all() and torch.isfinite(c.grad).all()
    assert loss < 1e-3


@pytest.mark.parametrize("shift", [False, True])
def test_ignore_index_reductions_and_shift(shift):
    B, T, D, V = 3, 6, 8, 20
    e, c, _ = _near_prototypes(B * T, V, D, torch.float64, "cpu")
    e = e.view(B, T, D)
    t = torch.randint(0, V, (B, T))
    t[0, 2:4] = -100
    t[1, 0] = -100

    per_token = harmax_loss_reference(e, c, t, shift=shift, reduction="none")
    et, tt = (e[:, :-1], t[:, 1:]) if shift else (e, t)
    assert per_token.shape == tt.shape
    ignored = tt == -100
    assert (per_token[ignored] == 0).all()
    expected = _naive_loss(et.reshape(-1, D), c, tt.reshape(-1).clamp_min(0), math.sqrt(D), 1e-6)
    torch.testing.assert_close(per_token.flatten()[~ignored.flatten()], expected[~ignored.flatten()])

    s = harmax_loss_reference(e, c, t, shift=shift, reduction="sum")
    m = harmax_loss_reference(e, c, t, shift=shift, reduction="mean")
    torch.testing.assert_close(s, per_token.sum())
    torch.testing.assert_close(m, per_token.sum() / (~ignored).sum())


def test_cpu_entry_point_uses_reference():
    e, c, t = _near_prototypes(8, 20, 8, torch.float32, "cpu")
    torch.testing.assert_close(cut_harmax_loss(e, c, t), harmax_loss_reference(e, c, t))


def test_dtype_mismatch_rejected():
    e, c, t = _near_prototypes(4, 10, 8, torch.float32, "cpu")
    with pytest.raises(ValueError):
        cut_harmax_loss(e, c.double(), t)


def test_sample_picks_the_prototype_under_low_temperature():
    c = torch.randn(50, 16)
    t = torch.randint(0, 50, (20,))
    e = c[t] + 0.01 * torch.randn(20, 16)
    assert (harmax_sample(e, c, n=8.0, temperature=0.1) == t).all()


def test_sample_follows_harmax_distribution():
    torch.manual_seed(0)
    c = torch.randn(4, 3, dtype=torch.float64)
    e = torch.randn(1, 3, dtype=torch.float64)
    n = 2.0
    p = torch.exp(-harmax_loss_reference(e.expand(4, 3), c, torch.arange(4), n=n, reduction="none"))
    draws = harmax_sample(e.expand(20000, 3), c, n=n)
    freq = torch.bincount(draws, minlength=4).double() / 20000
    torch.testing.assert_close(freq, p, atol=0.02, rtol=0)


# ---- Triton kernels vs reference ----


def _kernel_vs_reference(B, V, D, dtype, tol_loss, tol_grad, reduction="mean", **kw):
    e, c, t = _near_prototypes(B, V, D, dtype, "cuda")
    e_k, c_k = e.clone().requires_grad_(), c.clone().requires_grad_()
    e_r, c_r = e.double().requires_grad_(), c.double().requires_grad_()

    out_k = cut_harmax_loss(e_k, c_k, t, reduction=reduction, **kw)
    out_r = harmax_loss_reference(e_r, c_r, t, reduction=reduction, **kw)
    assert out_k.dtype == torch.float32
    torch.testing.assert_close(out_k.double(), out_r, rtol=tol_loss, atol=tol_loss)

    w = torch.rand_like(out_r)
    (out_k * w.float()).sum().backward()
    (out_r * w).sum().backward()
    assert e_k.grad.dtype == dtype and c_k.grad.dtype == dtype
    assert _rel_err(e_k.grad, e_r.grad) < tol_grad
    assert _rel_err(c_k.grad, c_r.grad) < tol_grad


@skip_no_cuda
@pytest.mark.parametrize("D", [64, 100, 2048])
@pytest.mark.parametrize("V", [1000, 8192])
def test_kernel_bf16(D, V):
    # D=2048 > BLOCK_D checks the D loop; 100 and 1000 are not multiples of the block sizes.
    # Gradient tolerance is set by rounding G to bf16 in the matmuls (observed ~3e-3).
    _kernel_vs_reference(130, V, D, torch.bfloat16, tol_loss=1e-3, tol_grad=2e-2)


@skip_no_cuda
@pytest.mark.parametrize("D", [64, 2048])
def test_kernel_fp32_is_tight(D):
    _kernel_vs_reference(130, 1000, D, torch.float32, tol_loss=1e-4, tol_grad=1e-4)


@skip_no_cuda
def test_kernel_large_vocab():
    _kernel_vs_reference(64, 32771, 256, torch.bfloat16, tol_loss=1e-3, tol_grad=2e-2)


@skip_no_cuda
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("shift", [False, True])
def test_kernel_ignore_index_shift_reduction(reduction, shift):
    B, T, D, V = 3, 40, 128, 1000
    e, c, _ = _near_prototypes(B * T, V, D, torch.bfloat16, "cuda")
    e = e.view(B, T, D)
    t = torch.randint(0, V, (B, T), device="cuda")
    t[0, 2:9] = -100
    t[2, :] = -100
    t[2, 5] = 3

    e_k, c_k = e.clone().requires_grad_(), c.clone().requires_grad_()
    e_r, c_r = e.double().requires_grad_(), c.double().requires_grad_()
    out_k = cut_harmax_loss(e_k, c_k, t, reduction=reduction, shift=shift)
    out_r = harmax_loss_reference(e_r, c_r, t, reduction=reduction, shift=shift)
    assert out_k.shape == out_r.shape
    torch.testing.assert_close(out_k.double(), out_r, rtol=1e-3, atol=1e-3)

    out_k.sum().backward()
    out_r.sum().backward()
    assert _rel_err(e_k.grad, e_r.grad) < 2e-2
    assert _rel_err(c_k.grad, c_r.grad) < 2e-2


@skip_no_cuda
def test_kernel_custom_exponent_and_eps():
    _kernel_vs_reference(100, 500, 128, torch.float32, 1e-4, 1e-4, n=2.0, eps=1e-3)


@skip_no_cuda
def test_kernel_exact_match_is_finite():
    c = torch.randn(300, 128, device="cuda", dtype=torch.float32)
    t = torch.arange(100, device="cuda")
    e = c[t].clone().requires_grad_()
    c.requires_grad_()
    loss = cut_harmax_loss(e, c, t)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(e.grad).all() and torch.isfinite(c.grad).all()
    assert loss < 1e-2


@skip_no_cuda
def test_kernel_all_ignored():
    e = torch.randn(4, 16, device="cuda", requires_grad=True)
    c = torch.randn(10, 16, device="cuda", requires_grad=True)
    t = torch.full((4,), -100, device="cuda")
    assert cut_harmax_loss(e, c, t, reduction="sum") == 0
