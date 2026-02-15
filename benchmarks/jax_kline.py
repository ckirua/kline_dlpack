# benchmarks/jax_kline.py — JAX-based technical indicators for benchmarking.
# Uses jax.numpy and jax.jit; data is passed in as (close, high, low) arrays.
# Optional dependency: pip install jax jaxlib

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Union
    import jax
    import jax.numpy as jnp

try:
    import jax.numpy as jnp
    from jax import jit
    HAS_JAX = True
except ImportError:
    HAS_JAX = False
    jnp = None
    jit = lambda f: f


def _sma_jax(close: "jnp.ndarray", period: int) -> "jnp.ndarray":
    cumsum = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(close)])
    return (cumsum[period:] - cumsum[:-period]) / period


def _atr_jax(high: "jnp.ndarray", low: "jnp.ndarray", close: "jnp.ndarray", period: int) -> "jnp.ndarray":
    tr0 = high - low
    tr_rest = jnp.maximum(
        high[1:] - low[1:],
        jnp.maximum(
            jnp.abs(high[1:] - close[:-1]),
            jnp.abs(low[1:] - close[:-1]),
        ),
    )
    tr = jnp.concatenate([tr0[:1], tr_rest])
    cumsum = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(tr)])
    return (cumsum[period:] - cumsum[:-period]) / period


def _ema_jax(close: "jnp.ndarray", alpha: float) -> "jnp.ndarray":
    def step(carry: "jnp.ndarray", x: "jnp.ndarray") -> tuple["jnp.ndarray", "jnp.ndarray"]:
        out = alpha * x + (1.0 - alpha) * carry
        return out, out
    init = close[0]
    rest = close[1:]
    from jax import lax
    _, result = lax.scan(step, init, rest)
    return jnp.concatenate([close[:1], result])


def _rsi_jax(close: "jnp.ndarray", period: int) -> "jnp.ndarray":
    changes = jnp.diff(close)
    gains = jnp.where(changes > 0, changes, 0.0)
    losses = jnp.where(changes < 0, -changes, 0.0)
    n = close.shape[0]
    out_len = n - period
    if out_len <= 0:
        return jnp.array([], dtype=jnp.float64)
    # Pad for cumsum so gains[i:i+period] sum = cumsum_gains[i+period] - cumsum_gains[i]
    # gains has length n-1; we need sum(gains[i:i+period]) for i in 0..n-1-period
    cumsum_g = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(gains)])
    cumsum_l = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(losses)])
    avg_gain = (cumsum_g[period:] - cumsum_g[:-period]) / period
    avg_loss = (cumsum_l[period:] - cumsum_l[:-period]) / period
    rs = jnp.where(avg_loss < 1e-10, 1e10, avg_gain / avg_loss)
    return 100.0 - 100.0 / (1.0 + rs)


if HAS_JAX:
    # Slice indices (period) must be static for JIT
    sma_jax = jit(_sma_jax, static_argnums=(1,))
    atr_jax = jit(_atr_jax, static_argnums=(3,))
    ema_jax = jit(_ema_jax, static_argnums=(1,))
    rsi_jax = jit(_rsi_jax, static_argnums=(1,))
else:
    sma_jax = _sma_jax
    atr_jax = _atr_jax
    ema_jax = _ema_jax
    rsi_jax = _rsi_jax


class JaxKlineIndicators:
    """JAX-backed indicators (close, high, low as JAX arrays). Use for benchmarking only."""

    def __init__(self, close: "jnp.ndarray", high: "jnp.ndarray", low: "jnp.ndarray") -> None:
        if not HAS_JAX:
            raise RuntimeError("JAX is not installed; pip install jax jaxlib")
        self._close = jnp.asarray(close, dtype=jnp.float64)
        self._high = jnp.asarray(high, dtype=jnp.float64)
        self._low = jnp.asarray(low, dtype=jnp.float64)
        self._n = self._close.shape[0]

    @classmethod
    def from_numpy_arrays(
        cls,
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
    ) -> "JaxKlineIndicators":
        """Build from NumPy arrays (e.g. from NumpyKlineArray or raw data)."""
        return cls(
            jnp.array(close, dtype=jnp.float64),
            jnp.array(high, dtype=jnp.float64),
            jnp.array(low, dtype=jnp.float64),
        )

    def sma(self, period: int) -> np.ndarray:
        out = sma_jax(self._close, period)
        return np.asarray(out)

    def atr(self, period: int) -> np.ndarray:
        out = atr_jax(self._high, self._low, self._close, period)
        return np.asarray(out)

    def ema(self, alpha: float) -> np.ndarray:
        out = ema_jax(self._close, alpha)
        return np.asarray(out)

    def rsi(self, period: int) -> np.ndarray:
        out = rsi_jax(self._close, period)
        return np.asarray(out)
