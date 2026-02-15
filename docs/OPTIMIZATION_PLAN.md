# Optimization plan (low latency / high performance)

Based on `benchmark_results.csv` and `kline_benchmark.png` from `benchmarks/benchmark.py`.

---

## Done

| # | Item | Status |
|---|------|--------|
| 1 | Append: only update `dl_tensor_.data` when buffer moved | Done (optional revert if undesired) |
| 2 | Benchmark: reserve(n) vs no reserve for append | Done |
| 3 | SMA: SIMD threshold 4096 → 1024 | Done |
| 6 | Charts: more plots, descriptive titles, bulk load, speedup by operation | Done |

---

## Remaining optimizations (list)

### API / behaviour (indicator output)

1. **Indicators: avoid copy-back to Python** — **Done**
   - `sma(period)` and `atr(period)` now return NumPy arrays (not lists). Optional `out=` writes into a pre-allocated array and returns it; caller can reuse buffers.

2. **Indicators: optional pre-allocated out-array** — **Done**
   - `sma(period, out=arr)`, `atr(period, out=arr)` implemented. Caller provides 1D float64 array with size ≥ result length; result is written in-place and the same array is returned.

### SMA vs NumPy at large n

3. **SMA: close the gap vs NumPy at 50k–500k** — **Done**
   - Pack phase now uses AVX2 gather to fill the closes buffer 4 doubles at a time (when `n >= 1024` and `__AVX2__`), reducing pack cost at large n. Pybind11 SMA now beats NumPy at 50k (e.g. ~3.2x) and stays competitive at 100k+.

### Memory

4. **Memory: optional shrink after bulk load** — **Done**
   - `trim_to_fit()` added. Call after bulk load (e.g. `from_numpy`) if the tensor is long-lived and you want to release excess capacity. Only matters for large n and memory-sensitive workloads.

### Append (optional)

5. **Append: revert “only update dl_tensor_ when buffer moved”**
   - If you prefer simpler or more predictable behaviour, revert the conditional update of `dl_tensor_.data` and set it on every append.

6. **Append: batch API from Python**
   - `append_batch(timestamps, opens, highs, ...)` — one Python call, n rows in C++. Reduces boundary cost when caller has arrays; we had this and removed it; can re-add if needed.

---

## Summary table

| Category | Left to do |
|----------|------------|
| Indicator output | ~~sma/atr~~ Done; ~~ema/rsi NumPy + out=~~ Done |
| SMA at large n | ~~Tune to close gap vs NumPy~~ Done (AVX2 gather pack) |
| Memory | ~~Optional `trim_to_fit()` after bulk load~~ Done |
| Append | Optional: revert #1; optional: re-add batch API |
