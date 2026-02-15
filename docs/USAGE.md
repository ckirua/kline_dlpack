# pykline Usage Guide

Examples and API reference for the **pykline** extension: `KlineTensor`, NumPy/DLPack interop, and technical indicators.

## Imports

```python
import pykline
import numpy as np
# Optional: PyTorch for DLPack
import torch
```

---

## Creating a KlineTensor

**Empty (default capacity 0):**

```python
kt = pykline.KlineTensor()
```

**With initial capacity:**

```python
kt = pykline.KlineTensor(5000)
```

**From NumPy structured array** (same field names as `to_numpy().dtype`):

```python
arr = np.array([(ts, o, h, l, c, vol, qvol, tc, tbvol, tbq, _) ...], dtype=kt.to_numpy().dtype)
kt = pykline.KlineTensor.from_numpy(arr)
```

**From NumPy 2D float array** (columns: timestamp, open, high, low, close, volume, quote_volume, trade_count, taker_buy_volume, taker_buy_quote):

```python
matrix = np.array([[ts, o, h, l, c, vol, qvol, tc, tbvol, tbq], ...], dtype=np.float64)
kt = pykline.KlineTensor.from_numpy(matrix)
```

**From DLPack** (e.g. a PyTorch tensor that was created from a KlineTensor; copies data):

```python
kt = pykline.KlineTensor.from_dlpack(torch_tensor.__dlpack__())
```

---

## Appending and Extending

**Append one candle** (timestamp in ms, then OHLCV + quote_volume, trade_count, taker_buy_volume, taker_buy_quote):

```python
kt.append(
    timestamp_ms,
    open, high, low, close,
    volume, quote_volume,
    trade_count,
    taker_buy_volume, taker_buy_quote
)
```

**Extend from another KlineTensor:**

```python
kt.extend(other_kt)
```

**Capacity and size:**

```python
kt.reserve(10000)   # pre-allocate
kt.resize(500)      # set logical size (must be <= capacity)
kt.clear()          # size = 0, capacity unchanged
kt.trim_to_fit()    # release excess capacity (e.g. after from_numpy); may reallocate
n = len(kt)         # or kt.size()
cap = kt.capacity()
isEmpty = kt.empty()
```

---

## Accessing Elements

**By index** (returns a `Kline` view):

```python
k = kt[0]           # or k = kt.get(0)
kt[1] = some_kline  # or kt.set(1, some_kline)
```

**Kline attributes:** `timestamp`, `open`, `high`, `low`, `close`, `volume`, `quote_volume`, `trade_count`, `taker_buy_volume`, `taker_buy_quote`.

**Kline methods:**

- `k.body()` — `|close - open|`
- `k.upper_shadow()`, `k.lower_shadow()`
- `k.is_bullish()`, `k.is_bearish()`
- `k.typical_price()` — (high + low + close) / 3

Example:

```python
k = kt[0]
print(k.open, k.high, k.low, k.close)
print(k.is_bullish(), k.body())
```

---

## Technical Indicators

Indicators use the tensor’s `close` (or OHLC where needed). **SMA**, **EMA**, **ATR**, and **RSI** return **NumPy float64 arrays**; you can pass a pre-allocated array as `out=` to avoid extra allocation (good for tight loops). Lengths: SMA/ATR `size - period + 1`; EMA `size`; RSI `size - period`.

**SMA (Simple Moving Average):**

```python
sma = kt.sma(20)           # returns numpy array (float64)
out = np.empty(n - 20 + 1, dtype=np.float64)
sma = kt.sma(20, out=out)  # writes into out, returns out (reuse buffer)
```

**EMA (Exponential Moving Average):**

```python
ema = kt.ema(0.1)           # returns numpy array (float64), length = size
out = np.empty(n, dtype=np.float64)
ema = kt.ema(0.1, out=out)  # writes into out, returns out (reuse buffer)
```

**RSI (Relative Strength Index):**

```python
rsi = kt.rsi(14)           # returns numpy array (float64), length = size - period
out = np.empty(n - 14, dtype=np.float64)
rsi = kt.rsi(14, out=out)  # writes into out, returns out (reuse buffer)
```

**ATR (Average True Range):**

```python
atr = kt.atr(14)           # returns numpy array (float64)
out = np.empty(n - 14 + 1, dtype=np.float64)
atr = kt.atr(14, out=out)  # writes into out, returns out (reuse buffer)
```

**Bollinger Bands** (returns upper, middle, lower):

```python
upper, middle, lower = kt.bollinger_bands(20, 2.0)
```

---

## NumPy Interop

**Export to NumPy** (zero-copy buffer when possible):

```python
arr = kt.to_numpy()   # shape (size,), structured dtype with all Kline fields
```

**Import from NumPy:** use `KlineTensor.from_numpy(...)` as above (1D structured or 2D float).

**Buffer protocol:** `KlineTensor` supports the buffer protocol, so it can be used where a buffer of `Kline` bytes is expected (e.g. `memoryview(kt)`).

---

## DLPack / PyTorch

**KlineTensor → PyTorch** (zero-copy via DLPack; PyTorch takes ownership of the capsule’s memory):

```python
t = torch.from_dlpack(kt)   # uses kt.__dlpack__()
# After this, do not rely on kt’s internal buffer for the same data; it was released to PyTorch.
```

**PyTorch tensor → KlineTensor** (copy):

```python
kt = pykline.KlineTensor.from_dlpack(t.__dlpack__())
```

See [OPTIMIZATIONS.md](OPTIMIZATIONS.md) for DLPack ownership and double-free handling.

---

## Low-Level TA (raw arrays)

For raw `double` arrays (e.g. close prices), you can call the C++ helpers directly:

```python
sma = pykline.calculate_sma(close_ptr, n, period)       # returns list of float
ema = pykline.calculate_ema(close_ptr, n, alpha)
macd_line, signal_line, hist = pykline.calculate_macd(close_ptr, n, 12, 26, 9)
```

These are mainly for advanced use (e.g. with your own contiguous buffers).

---

## Constants

```python
pykline.KLINE_SIZE   # bytes per Kline (e.g. 80)
pykline.__version__  # e.g. "1.0.0"
```

---

## Running the Example and Benchmark

**Minimal example** (run from project root):

```bash
python examples/example.py
```

**JAX example** (optional; `pip install jax jaxlib`):

```bash
python examples/jax_example.py
```

**Benchmark** (append, SMA, ATR, NumPy vs Pybind11; run from project root):

```bash
python benchmarks/benchmark.py
```

**Optimizations benchmark** (from_numpy, extend, Bollinger; run from project root):

```bash
python benchmarks/benchmark_optimizations.py
```

Results are written to `benchmark_results.csv` and `kline_benchmark.png` in the current directory; see `benchmarks/benchmark.py` for the exact metrics and sizes.
