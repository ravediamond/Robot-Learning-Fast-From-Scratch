import math

import torch

from e07_sampling import sample, top_k_filter, top_p_filter


def test_top_k():
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    out = top_k_filter(logits, 2)
    assert torch.isinf(out[0, [0, 3]]).all() and torch.equal(out[0, [1, 2]], logits[0, [1, 2]])


def test_top_p():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    logits = probs.log()
    kept = ~torch.isinf(top_p_filter(logits, 0.75))
    assert kept.tolist() == [[True, True, False, False]]
    kept = ~torch.isinf(top_p_filter(logits, 0.85))
    assert kept.tolist() == [[True, True, True, False]]
    kept = ~torch.isinf(top_p_filter(logits, 0.01))
    assert kept.tolist() == [[True, False, False, False]]


def test_top_p_unsorted_input():
    logits = torch.tensor([[0.15, 0.05, 0.5, 0.3]]).log()
    kept = ~torch.isinf(top_p_filter(logits, 0.75))
    assert kept.tolist() == [[False, False, True, True]]


def test_greedy_and_temperature():
    logits = torch.tensor([[0.0, 2.0, 1.0]])
    assert sample(logits, temperature=0).item() == 1
    g = torch.Generator().manual_seed(0)
    draws = torch.stack([sample(logits, temperature=0.05, generator=g) for _ in range(50)])
    assert (draws == 1).all()


def test_sampling_frequencies():
    g = torch.Generator().manual_seed(0)
    logits = torch.tensor([[math.log(0.7), math.log(0.2), math.log(0.1)]]).repeat(4000, 1)
    s = sample(logits, generator=g)
    freq = torch.bincount(s, minlength=3).float() / len(s)
    assert torch.allclose(freq, torch.tensor([0.7, 0.2, 0.1]), atol=0.03)
    s = sample(logits, top_k=1, generator=g)
    assert (s == 0).all()
