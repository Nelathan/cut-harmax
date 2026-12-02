import math

import torch

from cut_harmax.harmax import harmax_logits


@torch.no_grad()
def harmax_sample(
    hidden_states: torch.Tensor,
    weight_matrix: torch.Tensor,
    n: float | None = None,
    temperature: float = 1.0,
    min_p: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Sample one class per row from p_j proportional to d_j^(-n / temperature).

    Temperature acts on the harmonic exponent, so the distribution is the training HarMax
    at temperature 1. Materialises [rows, V]; intended for inference on a few rows.

    Args:
        hidden_states: [rows, D].
        weight_matrix: [V, D].
        n: harmonic exponent used in training; defaults to sqrt(D).
        temperature: divides the exponent. Lower is greedier.
        min_p: drop classes with p below min_p * max p.
        eps: as in cut_harmax_loss.

    Returns:
        Sampled class indices [rows].
    """
    if n is None:
        n = math.sqrt(weight_matrix.size(1))
    probs = torch.softmax(harmax_logits(hidden_states, weight_matrix, n / temperature, eps), -1)
    if min_p > 0.0:
        probs = probs.masked_fill(probs < min_p * probs.amax(-1, keepdim=True), 0.0)
    return torch.multinomial(probs, 1).squeeze(-1)
