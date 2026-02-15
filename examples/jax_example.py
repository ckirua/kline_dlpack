#!/usr/bin/env python3
"""
JAX + pykline example: load kline data, convert to JAX, compute indicators with JIT.
Run from project root: python examples/jax_example.py
Optional: pip install jax jaxlib
"""
import numpy as np
import pykline

# Build a small KlineTensor (same as basic example)
kt = pykline.KlineTensor()
kt.append(1672531200000, 100.0, 105.0, 99.0, 102.0, 1000.0, 102000.0, 150, 600.0, 61200.0)
kt.append(1672534800000, 102.0, 108.0, 101.0, 106.0, 1200.0, 127200.0, 180, 700.0, 74200.0)
kt.append(1672538400000, 106.0, 110.0, 105.0, 108.0, 1500.0, 162000.0, 200, 900.0, 97200.0)
kt.append(1672542000000, 108.0, 112.0, 107.0, 110.0, 1800.0, 198000.0, 220, 1100.0, 121000.0)

# Get OHLC columns as NumPy, then convert to JAX
arr = kt.to_numpy()
close_np = np.asarray(arr["close"], dtype=np.float64)
high_np = np.asarray(arr["high"], dtype=np.float64)
low_np = np.asarray(arr["low"], dtype=np.float64)

try:
    import jax.numpy as jnp
    from jax import jit

    # Copy to JAX (or use jnp.from_dlpack(kt) for zero-copy when supported)
    close_jax = jnp.array(close_np)
    high_jax = jnp.array(high_np)
    low_jax = jnp.array(low_np)

    # JIT-compiled SMA and EMA (same logic as benchmarks/jax_kline.py)
    # period must be static so slice indices are known at trace time
    @jit(static_argnums=(1,))
    def sma(close, period: int):
        cumsum = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(close)])
        return (cumsum[period:] - cumsum[:-period]) / period

    @jit(static_argnums=(1,))  # alpha static for consistent tracing
    def ema(close, alpha: float):
        from jax import lax
        def step(carry, x):
            out = alpha * x + (1.0 - alpha) * carry
            return out, out
        init = close[0]
        rest = close[1:]
        _, result = lax.scan(step, init, rest)
        return jnp.concatenate([close[:1], result])

    sma_2 = sma(close_jax, 2)
    ema_01 = ema(close_jax, 0.1)

    print("JAX (from pykline data):")
    print(f"  close (JAX): {close_jax}")
    print(f"  SMA(2):     {np.asarray(sma_2)}")
    print(f"  EMA(0.1):   {np.asarray(ema_01)}")

    # Optional: zero-copy via DLPack if your JAX build supports it
    try:
        jax_from_dlpack = jnp.from_dlpack(kt)
        print(f"  DLPack → JAX shape: {jax_from_dlpack.shape} (zero-copy)")
        close_dlpack = jax_from_dlpack[:, 4]  # close is column 4 in float layout
        print(f"  close from DLPack:  {np.asarray(close_dlpack)}")
    except (TypeError, ValueError, RuntimeError) as e:
        print(f"  DLPack → JAX: not available ({e})")

except ImportError:
    print("JAX not installed. Install with: pip install jax jaxlib")
    print("NumPy close:", close_np)
