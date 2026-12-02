"""E15: shapes and parameter counts by hand: conv layers, a small CNN, a GPT-2 block and the whole of GPT-2.

Reported: Tesla CV ("CNN weight-tensor shapes and parameter counts"); GDM ML quiz; Mistral asks transformer
internals. Budget: 20 min. Pure Python, closed forms, no instantiating modules.
"""


def conv2d_out(h: int, w: int, k: int, stride: int = 1, padding: int = 0, dilation: int = 1):
    """Output (h, w) of a square-kernel Conv2d."""
    # >>> SOLUTION
    f = lambda n: (n + 2 * padding - dilation * (k - 1) - 1) // stride + 1
    return f(h), f(w)
    # <<< SOLUTION


def conv2d_params(c_in: int, c_out: int, k: int, bias: bool = True, groups: int = 1) -> int:
    # >>> SOLUTION
    return c_out * (c_in // groups) * k * k + (c_out if bias else 0)
    # <<< SOLUTION


def cnn_summary(c: int, h: int, w: int, layers):
    """layers: list of dicts, either {"conv": (c_out, k, stride, padding)} or {"flatten": True} or
    {"linear": out_features}. All with bias. Returns (total_params, output_shape tuple without batch)."""
    # >>> SOLUTION
    shape, total = (c, h, w), 0
    for layer in layers:
        if "conv" in layer:
            c_out, k, s, p = layer["conv"]
            total += conv2d_params(shape[0], c_out, k)
            shape = (c_out, *conv2d_out(shape[1], shape[2], k, s, p))
        elif "flatten" in layer:
            n = 1
            for d in shape:
                n *= d
            shape = (n,)
        else:
            out = layer["linear"]
            total += shape[0] * out + out
            shape = (out,)
    return total, shape
    # <<< SOLUTION


def block_param_count(d: int) -> int:
    """GPT-2 block: ln1, ln2 (LayerNorm with bias), attention c_attn Linear(d, 3d) + c_proj Linear(d, d),
    MLP fc Linear(d, 4d) + fc_proj Linear(4d, d). All biases on."""
    # >>> SOLUTION
    ln = 2 * (2 * d)
    attn = (d * 3 * d + 3 * d) + (d * d + d)
    mlp = (d * 4 * d + 4 * d) + (4 * d * d + d)
    return ln + attn + mlp  # = 12 d^2 + 13 d
    # <<< SOLUTION


def gpt2_param_count(vocab: int, n_ctx: int, d: int, n_layers: int, tied: bool = True) -> int:
    """Token embedding + learned positions + blocks + final LayerNorm + lm_head (shared with the token
    embedding when tied, no bias)."""
    # >>> SOLUTION
    total = vocab * d + n_ctx * d + n_layers * block_param_count(d) + 2 * d
    return total if tied else total + vocab * d
    # <<< SOLUTION
