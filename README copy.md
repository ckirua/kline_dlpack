# kline_dlpack

High-performance kline/candlestick data structure with **DLPack** support for zero-copy exchange with NumPy and PyTorch.

## Features

- **Packed 80-byte `Kline` struct** — cache-friendly, one struct per candlestick
- **C++ core** via pybind11 — fast append, indicators (SMA, EMA, RSI, ATR, Bollinger, MACD)
- **SIMD (AVX2)** — SMA on contiguous data for large series
- **DLPack** — zero-copy `KlineTensor` ↔ PyTorch tensors
- **NumPy interop** — `to_numpy()` / `from_numpy()` structured arrays, buffer protocol

## Requirements

- Python 3.7+
- C++17 compiler with AVX2 (e.g. `g++` with `-march=native`)
- pybind11, numpy; optional: PyTorch (for DLPack), JAX (for `examples/jax_example.py` and benchmarks)

## Build & Install

```bash
# With project venv (recommended)
source /opt/mercat/.venvs/venv3.14/bin/activate
pip install pybind11
pip install -e .

# Or one-liner
./install.sh
```

Editable install: `pip install -e .`  
Wheel install: `pip install .`

## Quick Start

```python
import pykline

kt = pykline.KlineTensor()
kt.append(timestamp_ms, open, high, low, close, volume, quote_volume, trade_count, taker_buy_vol, taker_buy_quote)

sma = kt.sma(20)
atr = kt.atr(14)
```

See [docs/USAGE.md](docs/USAGE.md) for full examples (NumPy, DLPack, indicators) and [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) for how the C++ optimizations work.

## Project Layout

| Path | Description |
|------|-------------|
| `include/` | C++ headers: `buffer.hpp`, `tensor.hpp`, `kline.hpp`, `indicators.hpp`, `dlpack/dlpack.h` |
| `src/` | C++ sources: `kline.cpp`, `indicators.cpp`, `bindings.cpp` (pybind11) |
| `setup.py` / `pyproject.toml` | Build config |
| `examples/` | `example.py` — basic usage; `jax_example.py` — JAX + pykline (optional) |
| `benchmarks/` | `benchmark.py`, `benchmark_optimizations.py`, `python_kline.py`, `jax_kline.py` — compare Python / NumPy / Pybind11 / JAX |
| `tests/` | pytest tests (NumPy interop, indicators, `out=`) |

## Docs

- **[docs/USAGE.md](docs/USAGE.md)** — How to use: API, NumPy, DLPack, indicators, benchmarking
- **[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)** — How it’s done: SIMD SMA, packed buffer, ATR running window, DLPack

## License

MIT
