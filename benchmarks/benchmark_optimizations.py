#!/usr/bin/env python3
"""
Benchmark script for optimized buffer and feature paths.
Run: python benchmark_optimizations.py

Each section explains what is measured, how to read the numbers, and what to look for.
"""
import sys
import os
import time
import numpy as np

try:
    import pykline
except ImportError:
    # Project root = parent of benchmarks/
    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _build = os.path.join(_proj_root, "build", "lib.linux-x86_64-cpython-314")
    if os.path.isdir(_build):
        sys.path.insert(0, _build)
    import pykline  # noqa: F811

KLINE_BYTES = 80  # sizeof(Kline)


def generate_test_data(n: int) -> tuple:
    """Random kline-like arrays (timestamps, opens, ..., taker_buy_quote)."""
    ts = np.arange(1609459200000, 1609459200000 + n * 60000, 60000, dtype=np.uint64)
    opens = np.random.uniform(100, 200, n).astype(np.float64)
    highs = opens + np.random.uniform(0, 10, n)
    lows = opens - np.random.uniform(0, 8, n)
    closes = np.random.uniform(lows, highs)
    vols = np.random.uniform(1000, 10000, n)
    qvols = vols * closes
    tc = np.random.randint(100, 1000, n, dtype=np.uint32)
    tbv = vols * np.random.uniform(0.4, 0.6, n)
    tbq = tbv * closes
    return (ts, opens, highs, lows, closes, vols, qvols, tc, tbv, tbq)


def get_kline_dtype():
    kt = pykline.KlineTensor(1)
    kt.append(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)
    return kt.to_numpy().dtype


def make_structured_array(n: int):
    data = generate_test_data(n)
    dtype = get_kline_dtype()
    arr = np.empty(n, dtype=dtype)
    arr["timestamp"] = data[0]
    arr["open"] = data[1]
    arr["high"] = data[2]
    arr["low"] = data[3]
    arr["close"] = data[4]
    arr["volume"] = data[5]
    arr["quote_volume"] = data[6]
    arr["trade_count"] = data[7]
    arr["taker_buy_volume"] = data[8]
    arr["taker_buy_quote"] = data[9]
    arr["_reserved"] = 0
    return arr, data


def _fmt_throughput(n: int, t_s: float, unit: str = "klines") -> str:
    if t_s <= 0:
        return "—"
    per_s = n / t_s
    if per_s >= 1e6:
        return f"{per_s/1e6:.1f}M {unit}/s"
    if per_s >= 1e3:
        return f"{per_s/1e3:.1f}k {unit}/s"
    return f"{per_s:.0f} {unit}/s"


def benchmark_from_numpy(sizes: list[int], rounds: int = 5) -> list[dict]:
    print("\n" + "=" * 70)
    print("1. FROM_NUMPY — Bulk copy vs append-loop")
    print("=" * 70)
    print("""
  What this measures:
    • Optimized path: KlineTensor.from_numpy(ndarray) does one reserve(n), resize(n),
      then a single memcpy (or one copy per row if layout differs). No Python loop.
    • Baseline (append-loop): Simulates the old behaviour: create empty tensor and
      call append() from Python for each of the n rows. Many Python→C++ calls and
      possible reallocs.

  How to read:
    • Time (s)     = average time per run in seconds.
    • Throughput   = how many klines per second we can ingest.
    • Speedup      = baseline time ÷ optimized time; higher = bulk copy wins more.

  What to look for:
    • Speedup > 10x means bulk copy is clearly better for that size.
    • Throughput (from_numpy) in millions of klines/s for large n = good cache use.
""")
    results = []
    print("  " + "-" * 66)
    print(f"  {'n (klines)':>12}  {'from_numpy':>14}  {'append-loop':>14}  {'Speedup':>8}  Throughput (optimized)")
    print(f"  {'':12}  {'time (s)':>14}  {'time (s)':>14}  {'(x)':>8}")
    print("  " + "-" * 66)
    for n in sizes:
        arr, data = make_structured_array(n)
        _ = pykline.KlineTensor.from_numpy(arr)
        t_bulk = time.perf_counter()
        for _ in range(rounds):
            kt = pykline.KlineTensor.from_numpy(arr)
        t_bulk = (time.perf_counter() - t_bulk) / rounds
        t_append = time.perf_counter()
        for _ in range(rounds):
            kt = pykline.KlineTensor(n)
            for i in range(n):
                kt.append(
                    int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                    float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i]),
                )
        t_append = (time.perf_counter() - t_append) / rounds
        speedup = t_append / t_bulk if t_bulk > 0 else 0
        throughput = _fmt_throughput(n, t_bulk)
        results.append({"n": n, "from_numpy_s": t_bulk, "append_loop_s": t_append, "speedup": speedup})
        print(f"  {n:>12,}  {t_bulk:>14.6f}  {t_append:>14.6f}  {speedup:>8.1f}  {throughput}")
    print("  " + "-" * 66)
    avg_speedup = sum(r["speedup"] for r in results) / len(results)
    print(f"\n  → Average speedup of bulk from_numpy over append-loop: {avg_speedup:.1f}x")
    print("  → Takeaway: Prefer KlineTensor.from_numpy(array) over building and appending in a loop.")
    return results


def benchmark_extend(sizes: list[int], rounds: int = 5) -> list[dict]:
    print("\n" + "=" * 70)
    print("2. EXTEND — Single alloc (reserve before extend)")
    print("=" * 70)
    print("""
  What this measures:
    • extend(other) copies all klines from another KlineTensor into this one.
    • Optimized implementation: we reserve(size() + other.size()) before insert,
      so the vector grows at most once instead of possibly reallocating multiple times.

  How to read:
    • Time (s)     = average time to extend by n klines (after reserve(n)).
    • Throughput   = klines per second copied.

  What to look for:
    • Time should scale roughly linearly with n; throughput stays in a similar range.
""")
    results = []
    print("  " + "-" * 50)
    print(f"  {'Extend by n':>14}  {'Time (s)':>12}  Throughput")
    print("  " + "-" * 50)
    for n in sizes:
        _, data = make_structured_array(n)
        other = pykline.KlineTensor(n)
        for i in range(n):
            other.append(
                int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i]),
            )
        base = pykline.KlineTensor(0)
        base.reserve(n)
        base.extend(other)
        base.clear()
        base.reserve(n)
        t0 = time.perf_counter()
        for _ in range(rounds):
            base.clear()
            base.reserve(n)
            base.extend(other)
        t_extend = (time.perf_counter() - t0) / rounds
        throughput = _fmt_throughput(n, t_extend)
        results.append({"n": n, "extend_s": t_extend})
        print(f"  {n:>14,}  {t_extend:>12.6f}  {throughput}")
    print("  " + "-" * 50)
    print("\n  → Takeaway: extend() is fast when the destination has enough capacity (reserve first).")
    return results


def benchmark_bollinger(sizes_periods: list[tuple[int, int]], rounds: int = 3) -> list[dict]:
    print("\n" + "=" * 70)
    print("3. BOLLINGER BANDS — O(n) running window")
    print("=" * 70)
    print("""
  What this measures:
    • bollinger_bands(period, std_dev) returns lower, middle, upper band for each window.
    • Optimized implementation: O(n) sliding window. We keep running sum and sum of squares;
      when the window slides we subtract the value that leaves and add the new one, then
      compute mean and standard deviation. No inner loop over period for each output.

  How to read:
    • n       = number of klines in the tensor.
    • period  = window size (e.g. 20 = typical Bollinger period).
    • Time (s)= average time for one bollinger_bands() call.
    • Outputs = (n - period + 1) bands; time per 1k outputs helps compare across sizes.

  What to look for:
    • Time should scale roughly linearly with n, not with (n * period). Large period
      should not make the run much slower than a small period for the same n.
""")
    results = []
    print("  " + "-" * 64)
    print(f"  {'n':>10}  {'period':>8}  {'Time (s)':>12}  {'Outputs':>10}  {'per 1k outputs (ms)':>18}")
    print("  " + "-" * 64)
    for n, period in sizes_periods:
        _, data = make_structured_array(n)
        kt = pykline.KlineTensor(n)
        for i in range(n):
            kt.append(
                int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i]),
            )
        _ = kt.bollinger_bands(period, 2.0)
        t0 = time.perf_counter()
        for _ in range(rounds):
            _ = kt.bollinger_bands(period, 2.0)
        t_bb = (time.perf_counter() - t0) / rounds
        out_len = n - period + 1
        ms_per_1k = (t_bb * 1000) / (out_len / 1000) if out_len >= 1000 else 0
        results.append({"n": n, "period": period, "bollinger_s": t_bb, "outputs": out_len})
        print(f"  {n:>10,}  {period:>8}  {t_bb:>12.6f}  {out_len:>10,}  {ms_per_1k:>18.3f}")
    print("  " + "-" * 64)
    print("\n  → Takeaway: Bollinger is O(n); doubling period barely increases time for the same n.")
    return results


def main() -> None:
    print("=" * 70)
    print("  OPTIMIZATIONS BENCHMARK — Buffer & feature paths")
    print("=" * 70)
    print("\nThis script times the optimized C++ paths and explains how to read the results.")
    r_from = benchmark_from_numpy([1_000, 10_000, 50_000, 100_000, 500_000], rounds=5)
    r_extend = benchmark_extend([10_000, 50_000, 100_000], rounds=5)
    r_bb = benchmark_bollinger(
        [(10_000, 20), (50_000, 20), (100_000, 20), (100_000, 50)],
        rounds=3,
    )
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print("""
  • from_numpy:   Use KlineTensor.from_numpy(ndarray) when you have a structured
    array (or 2D float array); it is many times faster than appending row by row.

  • extend:       Call reserve(size + other.size()) before extend(other) to avoid
    repeated reallocations; then extend is a fast bulk copy.

  • bollinger_bands: Implemented with an O(n) running window (sum + sum_sq);
    runtime grows with n, not with n×period.

  Results above are machine-dependent; re-run to check consistency.
""")
    print("=" * 70)


if __name__ == "__main__":
    main()
