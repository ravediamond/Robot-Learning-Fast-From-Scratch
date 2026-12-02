import torch
import torch.nn.functional as F

from e05_ffn_moe import MoE, SwiGLU


def test_swiglu():
    torch.manual_seed(0)
    m = SwiGLU(8, 16)
    x = torch.randn(3, 8)
    ref = m.w2(F.silu(m.w1(x)) * m.w3(x))
    assert torch.allclose(m(x), ref)
    assert sum(p.numel() for p in m.parameters()) == 3 * 8 * 16


def test_moe_matches_dense_loop():
    torch.manual_seed(1)
    m = MoE(8, 16, n_experts=4, top_k=2)
    x = torch.randn(2, 5, 8)
    y, aux = m(x)
    flat = x.reshape(-1, 8)
    probs = m.router(flat).softmax(-1)
    ref = torch.zeros_like(flat)
    for n in range(flat.shape[0]):
        w, idx = probs[n].topk(2)
        w = w / w.sum()
        for j in range(2):
            ref[n] += w[j] * m.experts[int(idx[j])](flat[n : n + 1])[0]
    assert torch.allclose(y.reshape(-1, 8), ref, atol=1e-5)
    assert aux.ndim == 0


def test_aux_is_one_when_uniform():
    m = MoE(4, 8, n_experts=4, top_k=1)
    torch.nn.init.zeros_(m.router.weight)  # uniform probs; topk ties -> all tokens to one expert
    _, aux = m(torch.randn(1, 8, 4))
    # f is one-hot on a single expert, P uniform -> aux = 4 * (1 * 0.25) = 1
    assert torch.allclose(aux, torch.tensor(1.0))


def test_aux_large_when_collapsed():
    torch.manual_seed(2)
    m = MoE(4, 8, n_experts=4, top_k=1)
    with torch.no_grad():
        m.router.weight.zero_()
        m.router.weight[0] = 10.0
    x = torch.rand(1, 16, 4) + 0.5  # positive inputs: expert 0 wins with prob ~1
    _, aux = m(x)
    assert aux > 3.5


def test_aux_has_gradient_to_router():
    m = MoE(4, 8, 4, 2)
    _, aux = m(torch.randn(1, 6, 4))
    aux.backward()
    assert m.router.weight.grad is not None and m.router.weight.grad.abs().sum() > 0
