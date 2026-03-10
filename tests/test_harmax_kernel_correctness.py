import math

import pytest
import torch

from cut_harmax import cut_harmax_loss
from cut_harmax.constants import IGNORE_INDEX

skip_no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Test requires CUDA")

EPS = 1e-9
BATCH_SIZE = 1000
VOCAB_SIZE = 1000
EMBED_DIM = 64
FD_STEP = 1e-3
E_COORDS = [(0, 0), (0, 63), (1, 5), (64, 17), (255, 31), (511, 7), (777, 42), (999, 63)]
C_COORDS = [(0, 0), (3, 11), (15, 63), (127, 8), (333, 21), (512, 55), (900, 9), (999, 63)]


def _manual_harmax_loss(
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    distances = (
        e.square().sum(dim=1, keepdim=True)
        + c.square().sum(dim=1).unsqueeze(0)
        - 2.0 * (e @ c.T)
    )
    distances = distances + EPS

    safe_targets = targets.clamp_min(0)
    target_distances = distances.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
    log_normalizer = torch.logsumexp(-torch.log(distances), dim=1)
    losses = torch.log(target_distances) - log_normalizer

    return torch.where(targets == IGNORE_INDEX, torch.zeros_like(losses), losses)


def _manual_harmax_mean_loss(
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    losses = _manual_harmax_loss(e, c, targets)
    valid_mask = targets != IGNORE_INDEX
    return losses[valid_mask].mean()


def _make_problem(with_invalids: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    torch.set_float32_matmul_precision("highest")

    e = torch.randn(BATCH_SIZE, EMBED_DIM, device="cuda", dtype=torch.float32) / math.sqrt(EMBED_DIM)
    c = torch.randn(VOCAB_SIZE, EMBED_DIM, device="cuda", dtype=torch.float32)

    # Stress the epsilon path with exact target matches and near-matches.
    c[:16] = e[:16]
    c[16:32] = e[16:32] + 1e-4

    targets = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE,), device="cuda")
    targets[:32] = torch.arange(32, device="cuda")

    if with_invalids:
        targets[::37] = IGNORE_INDEX
        targets[:8] = torch.arange(8, device="cuda")

    return e, c, targets


def _kernel_grads(
    e_fp32: torch.Tensor,
    c_fp32: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    e = e_fp32.detach().to(torch.bfloat16).requires_grad_(True)
    c = c_fp32.detach().to(torch.bfloat16).requires_grad_(True)

    loss = cut_harmax_loss(e, c, targets, reduction="mean")
    loss.backward()

    assert e.grad is not None
    assert c.grad is not None
    return e.grad.float(), c.grad.float()


def _manual_autograd_grads(
    e_fp32: torch.Tensor,
    c_fp32: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    e = e_fp32.detach().clone().requires_grad_(True)
    c = c_fp32.detach().clone().requires_grad_(True)

    loss = _manual_harmax_mean_loss(e, c, targets)
    loss.backward()

    assert e.grad is not None
    assert c.grad is not None
    return e.grad.detach(), c.grad.detach()


def _central_difference(
    e_fp32: torch.Tensor,
    c_fp32: torch.Tensor,
    targets: torch.Tensor,
    coords: list[tuple[int, int]],
    which: str,
) -> torch.Tensor:
    grads = []
    for row, col in coords:
        if which == "e":
            plus = e_fp32.clone()
            minus = e_fp32.clone()
            plus[row, col] += FD_STEP
            minus[row, col] -= FD_STEP
            loss_plus = _manual_harmax_mean_loss(plus, c_fp32, targets)
            loss_minus = _manual_harmax_mean_loss(minus, c_fp32, targets)
        else:
            plus = c_fp32.clone()
            minus = c_fp32.clone()
            plus[row, col] += FD_STEP
            minus[row, col] -= FD_STEP
            loss_plus = _manual_harmax_mean_loss(e_fp32, plus, targets)
            loss_minus = _manual_harmax_mean_loss(e_fp32, minus, targets)

        grads.append((loss_plus - loss_minus) / (2 * FD_STEP))

    return torch.stack(grads)


@skip_no_cuda
@pytest.mark.parametrize("with_invalids", [False, True])
def test_harmax_kernel_matches_manual_fp32_forward(with_invalids: bool):
    if not torch.cuda.is_bf16_supported():
        pytest.skip(reason="BF16 not available")

    e_fp32, c_fp32, targets = _make_problem(with_invalids=with_invalids)
    expected = _manual_harmax_loss(e_fp32, c_fp32, targets)

    with torch.no_grad():
        actual = cut_harmax_loss(
            e_fp32.to(torch.bfloat16),
            c_fp32.to(torch.bfloat16),
            targets,
            reduction="none",
        ).float()

    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)


@skip_no_cuda
@pytest.mark.parametrize("with_invalids", [False, True])
def test_harmax_kernel_matches_manual_fp32_backward(with_invalids: bool):
    if not torch.cuda.is_bf16_supported():
        pytest.skip(reason="BF16 not available")

    e_fp32, c_fp32, targets = _make_problem(with_invalids=with_invalids)
    expected_e_grad, expected_c_grad = _manual_autograd_grads(e_fp32, c_fp32, targets)
    actual_e_grad, actual_c_grad = _kernel_grads(e_fp32, c_fp32, targets)

    torch.testing.assert_close(actual_e_grad, expected_e_grad, rtol=1.5e-1, atol=1.0e-1)
    torch.testing.assert_close(actual_c_grad, expected_c_grad, rtol=1.5e-1, atol=1.0e-1)


@skip_no_cuda
def test_harmax_backward_numerical_gradient_check():
    if not torch.cuda.is_bf16_supported():
        pytest.skip(reason="BF16 not available")

    e_fp32, c_fp32, targets = _make_problem(with_invalids=False)
    manual_e_grad, manual_c_grad = _manual_autograd_grads(e_fp32, c_fp32, targets)
    kernel_e_grad, kernel_c_grad = _kernel_grads(e_fp32, c_fp32, targets)

    numerical_e_grad = _central_difference(e_fp32, c_fp32, targets, E_COORDS, "e")
    numerical_c_grad = _central_difference(e_fp32, c_fp32, targets, C_COORDS, "c")

    manual_e_samples = torch.stack([manual_e_grad[row, col] for row, col in E_COORDS])
    manual_c_samples = torch.stack([manual_c_grad[row, col] for row, col in C_COORDS])
    kernel_e_samples = torch.stack([kernel_e_grad[row, col] for row, col in E_COORDS])
    kernel_c_samples = torch.stack([kernel_c_grad[row, col] for row, col in C_COORDS])

    torch.testing.assert_close(manual_e_samples, numerical_e_grad, rtol=2e-2, atol=5e-3)
    torch.testing.assert_close(manual_c_samples, numerical_c_grad, rtol=2e-2, atol=5e-3)
    torch.testing.assert_close(kernel_e_samples, numerical_e_grad, rtol=1.5e-1, atol=7e-2)
    torch.testing.assert_close(kernel_c_samples, numerical_c_grad, rtol=1.5e-1, atol=7e-2)
