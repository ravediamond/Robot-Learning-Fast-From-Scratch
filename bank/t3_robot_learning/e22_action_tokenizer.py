"""E22: action tokenizers: uniform bins (RT-2 / OpenVLA) and DCT compression (FAST-style).

Inferred (VLA architecture questions: "tokenization of actions (FAST)"). Budget: 25 min.
"""
import numpy as np
from scipy.fft import dct, idct


class UniformBinTokenizer:
    """Per-dimension bins over [low, high]: clip, then token = floor((a - low) / width), clamped to n_bins - 1.
    decode returns bin CENTERS."""

    def __init__(self, low, high, n_bins: int = 256):
        self.low, self.high, self.n_bins = np.asarray(low, float), np.asarray(high, float), n_bins

    def encode(self, a):
        # >>> SOLUTION
        width = (self.high - self.low) / self.n_bins
        a = np.clip(a, self.low, self.high)
        return np.minimum(np.floor((a - self.low) / width), self.n_bins - 1).astype(np.int64)
        # <<< SOLUTION

    def decode(self, tokens):
        # >>> SOLUTION
        width = (self.high - self.low) / self.n_bins
        return self.low + (tokens + 0.5) * width
        # <<< SOLUTION


def fast_encode(chunk, scale: float = 10.0):
    """chunk: (T, A). DCT-II (norm="ortho") along time per action dim, multiply by scale, round to ints.
    Returns int coefficients (T, A). Smooth chunks give mostly zeros in high frequencies (that is what makes
    the later BPE step compress well)."""
    # >>> SOLUTION
    return np.round(dct(chunk, type=2, norm="ortho", axis=0) * scale).astype(np.int64)
    # <<< SOLUTION


def fast_decode(coeffs, scale: float = 10.0):
    # >>> SOLUTION
    return idct(coeffs / scale, type=2, norm="ortho", axis=0)
    # <<< SOLUTION
