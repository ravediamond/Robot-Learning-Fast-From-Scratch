import torch
from torch import nn

from e25_lora import LoRALinear, apply_lora


def test_starts_equal_to_base_and_only_adapters_train():
    torch.manual_seed(0)
    base = nn.Linear(8, 4)
    lora = LoRALinear(base, r=2, alpha=4)
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), base(x))
    trainable = {n for n, p in lora.named_parameters() if p.requires_grad}
    assert trainable == {"A", "B"}
    lora(x).sum().backward()
    assert lora.B.grad.abs().sum() > 0 and base.weight.grad is None


def test_merge_equals_unmerged():
    torch.manual_seed(1)
    lora = LoRALinear(nn.Linear(6, 5), r=3, alpha=6)
    with torch.no_grad():
        lora.B.normal_()
    x = torch.randn(4, 6)
    assert torch.allclose(lora.merged()(x), lora(x), atol=1e-5)
    assert type(lora.merged()) is nn.Linear


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.ModuleDict({"q_proj": nn.Linear(4, 4), "v_proj": nn.Linear(4, 4), "o_proj": nn.Linear(4, 4)})
        self.head = nn.Linear(4, 2)


def test_apply_lora_targets_and_freezes():
    m = apply_lora(Tiny(), ["q_proj", "v_proj"], r=2)
    assert isinstance(m.attn["q_proj"], LoRALinear) and isinstance(m.attn["v_proj"], LoRALinear)
    assert isinstance(m.attn["o_proj"], nn.Linear) and isinstance(m.head, nn.Linear)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert sorted(trainable) == ["attn.q_proj.A", "attn.q_proj.B", "attn.v_proj.A", "attn.v_proj.B"]
