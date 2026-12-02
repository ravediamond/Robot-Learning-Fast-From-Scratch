"""E15: shapes and parameter counts by hand: conv layers, a small CNN, a GPT-2 block and the whole of GPT-2.

Reported: Tesla CV ("CNN weight-tensor shapes and parameter counts"); GDM ML quiz; Mistral asks transformer
internals. Budget: 20 min. Pure Python, closed forms, no instantiating modules.
"""


def conv2d_out(h: int, w: int, k: int, stride: int = 1, padding: int = 0, dilation: int = 1):
    """Output (h, w) of a square-kernel Conv2d."""
    raise NotImplementedError("TODO")


def conv2d_params(c_in: int, c_out: int, k: int, bias: bool = True, groups: int = 1) -> int:
    raise NotImplementedError("TODO")


def cnn_summary(c: int, h: int, w: int, layers):
    """layers: list of dicts, either {"conv": (c_out, k, stride, padding)} or {"flatten": True} or
    {"linear": out_features}. All with bias. Returns (total_params, output_shape tuple without batch)."""
    raise NotImplementedError("TODO")


def block_param_count(d: int) -> int:
    """GPT-2 block: ln1, ln2 (LayerNorm with bias), attention c_attn Linear(d, 3d) + c_proj Linear(d, d),
    MLP fc Linear(d, 4d) + fc_proj Linear(4d, d). All biases on."""
    raise NotImplementedError("TODO")


def gpt2_param_count(vocab: int, n_ctx: int, d: int, n_layers: int, tied: bool = True) -> int:
    """Token embedding + learned positions + blocks + final LayerNorm + lm_head (shared with the token
    embedding when tied, no bias)."""
    raise NotImplementedError("TODO")
