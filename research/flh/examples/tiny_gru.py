"""058 worked example (US6): plug an architecture into the harness without touching its core.

    from research.flh.examples import tiny_gru   # registers "TINY_GRU" with sizes s / m
    python -m research.flh cell --label ret_sign_h48 --inputs raw8 --window 64 --arch TINY_GRU --size m

Contract (specs/058-forward-label-harness/contracts/architecture.md): subclass MLXClassifierNary, implement
create_model(seq_len, num_features) -> module mapping (B, seq_len, F) float32 to (B, 3) softmax probabilities.
"""
import mlx.core as mx
import mlx.nn as nn
from Predictors.MLXClassifierNary import MLXClassifierNary
from research.flh.registry import register_arch


class _TinyGRU(nn.Module):
    def __init__(self, num_features: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(num_features, hidden)
        self.out = nn.Linear(hidden, 3)

    def __call__(self, x):
        h = self.gru(x)[:, -1, :]
        return mx.softmax(self.out(h), axis=-1)


class TinyGRUClassifier(MLXClassifierNary):
    hidden = 16

    def create_model(self, seq_len: int, num_features: int) -> nn.Module:
        return _TinyGRU(num_features, self.hidden)


register_arch("TINY_GRU", TinyGRUClassifier, sizes={"s": {"hidden": 8}, "m": {}})
