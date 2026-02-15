# benchmarks/benchmark.py — Compare Python / NumPy / Pybind11
import numpy as np
import time
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import gc
import psutil

# Ensure benchmarks dir is on path so python_kline is found when run as script
_bench_dir = os.path.dirname(os.path.abspath(__file__))
if _bench_dir not in sys.path:
    sys.path.insert(0, _bench_dir)

# Output directory for benchmark results and plots
_output_dir = os.path.join(_bench_dir, "../output")
os.makedirs(_output_dir, exist_ok=True)

# Import our implementations
try:
    from python_kline import PythonKlineArray, NumpyKlineArray
except ImportError:
    print("Warning: Could not import Python implementations")

try:
    from jax_kline import JaxKlineIndicators, HAS_JAX
except ImportError:
    HAS_JAX = False
    JaxKlineIndicators = None

try:
    import pykline
    HAS_PYKLINE = True
except ImportError:
    print("Warning: pykline not installed, building from source...")
    HAS_PYKLINE = False

def _speedup_line(baseline_name: str, speedup: float) -> str:
    """Format speedup so <1 is clearly 'slower', not misleading 'speedup'."""
    if speedup >= 1:
        return f"   Speedup vs {baseline_name}: {speedup:.1f}x"
    return f"   vs {baseline_name}: {speedup:.1f}x (Pybind11 slower)"


def _structured_array_from_data(data: Tuple, n: int):
    """Build numpy structured array (pykline dtype) from (timestamps, opens, ...)."""
    kt = pykline.KlineTensor(1)
    kt.append(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)
    dtype = kt.to_numpy().dtype
    arr = np.empty(n, dtype=dtype)
    arr["timestamp"] = data[0]
    arr["open"], arr["high"], arr["low"], arr["close"] = data[1], data[2], data[3], data[4]
    arr["volume"], arr["quote_volume"] = data[5], data[6]
    arr["trade_count"] = data[7]
    arr["taker_buy_volume"], arr["taker_buy_quote"] = data[8], data[9]
    arr["_reserved"] = 0
    return arr


class Benchmark:
    def __init__(self, num_klines: List[int] = None):
        if num_klines is None:
            self.num_klines = [100, 1000, 10000, 50000, 100000, 500000]
        else:
            self.num_klines = num_klines
        
        self.results = []
    
    def generate_test_data(self, n: int) -> Tuple[np.ndarray, ...]:
        """Generate random kline data for testing"""
        timestamps = np.arange(1609459200000, 1609459200000 + n * 60000, 60000, dtype=np.uint64)
        opens = np.random.uniform(100, 200, n).astype(np.float64)
        highs = opens + np.random.uniform(0, 10, n)
        lows = opens - np.random.uniform(0, 8, n)
        closes = np.random.uniform(lows, highs)
        volumes = np.random.uniform(1000, 10000, n)
        quote_volumes = volumes * closes
        trade_counts = np.random.randint(100, 1000, n, dtype=np.uint32)
        taker_buy_volumes = volumes * np.random.uniform(0.4, 0.6, n)
        taker_buy_quotes = taker_buy_volumes * closes
        
        return (timestamps, opens, highs, lows, closes, volumes, 
                quote_volumes, trade_counts, taker_buy_volumes, taker_buy_quotes)
    
    def get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    
    def benchmark_append(self, n: int) -> Dict[str, float]:
        """Benchmark append operations"""
        print(f"\n{'='*60}")
        print(f"Benchmarking APPEND operations for {n:,} klines")
        print('='*60)
        print(
            "  Note: Append = n Python calls. Each Pybind11 append crosses Python→C++ (10 arg conversions); "
            "Python stays in-process. So append-from-Python can be slower. For bulk load use from_numpy()."
        )
        data = self.generate_test_data(n)
        results = {}
        
        # Python implementation
        print("\n1. Python implementation...")
        gc.collect()
        start_mem = self.get_memory_usage()
        start_time = time.perf_counter()
        
        python_arr = PythonKlineArray(n)
        for i in range(n):
            python_arr.append(
                data[0][i], data[1][i], data[2][i], data[3][i], data[4][i],
                data[5][i], data[6][i], data[7][i], data[8][i], data[9][i]
            )
        
        python_time = time.perf_counter() - start_time
        python_mem = self.get_memory_usage() - start_mem
        results['python_append'] = python_time
        results['python_mem'] = python_mem
        print(f"   Time: {python_time:.4f}s | Memory: +{python_mem:.2f}MB")
        
        # NumPy implementation
        print("\n2. NumPy implementation...")
        gc.collect()
        start_mem = self.get_memory_usage()
        start_time = time.perf_counter()
        
        numpy_arr = NumpyKlineArray(n)
        for i in range(n):
            numpy_arr.append(
                timestamp=data[0][i],
                open=data[1][i],
                high=data[2][i],
                low=data[3][i],
                close=data[4][i],
                volume=data[5][i],
                quote_volume=data[6][i],
                trade_count=data[7][i],
                taker_buy_volume=data[8][i],
                taker_buy_quote=data[9][i]
            )
        
        numpy_time = time.perf_counter() - start_time
        numpy_mem = self.get_memory_usage() - start_mem
        results['numpy_append'] = numpy_time
        results['numpy_mem'] = numpy_mem
        print(f"   Time: {numpy_time:.4f}s | Memory: +{numpy_mem:.2f}MB")
        
        # Pybind11 implementation (if available)
        if HAS_PYKLINE:
            # 3a. Pybind11 with reserve(n) — fair 1v1, no realloc during append loop
            print("\n3. Pybind11 (with reserve)...")
            gc.collect()
            start_mem = self.get_memory_usage()
            start_time = time.perf_counter()
            
            pybind_arr = pykline.KlineTensor(0)
            pybind_arr.reserve(n)
            for i in range(n):
                pybind_arr.append(
                    int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                    float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i])
                )
            
            pybind_time = time.perf_counter() - start_time
            pybind_mem = self.get_memory_usage() - start_mem
            results['pybind_append'] = pybind_time
            results['pybind_mem'] = pybind_mem
            print(f"   Time: {pybind_time:.4f}s | Memory: +{pybind_mem:.2f}MB")
            print("   Note: Pybind11 memory = process delta (capacity for reserved buffer). Python/NumPy may differ by allocation pattern.")
            
            # 3b. Pybind11 without reserve — default capacity 0, reallocs as it grows
            print("\n4. Pybind11 (no reserve)...")
            gc.collect()
            start_time = time.perf_counter()
            pybind_no_reserve = pykline.KlineTensor()  # default capacity 0
            for i in range(n):
                pybind_no_reserve.append(
                    int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                    float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i])
                )
            pybind_no_reserve_time = time.perf_counter() - start_time
            results['pybind_append_no_reserve'] = pybind_no_reserve_time
            print(f"   Time: {pybind_no_reserve_time:.4f}s")
            if pybind_time > 0:
                ratio = pybind_no_reserve_time / pybind_time
                note = "no_reserve slower" if ratio > 1 else "no_reserve faster"
                print(f"   reserve vs no_reserve: {ratio:.2f}x ({note})")
            
            # Calculate speedup (vs Python, using reserve run)
            speedup_vs_python = python_time / pybind_time if pybind_time > 0 else 0
            speedup_vs_numpy = numpy_time / pybind_time if pybind_time > 0 else 0
            print(f"\n{_speedup_line('Python', speedup_vs_python)} (with reserve)")
            print(_speedup_line("NumPy", speedup_vs_numpy))

            # 5. Pybind11 bulk load (from_numpy) — one boundary crossing, bulk copy in C++
            print("\n5. Pybind11 bulk load (from_numpy)...")
            gc.collect()
            arr = _structured_array_from_data(data, n)
            start_time = time.perf_counter()
            _ = pykline.KlineTensor.from_numpy(arr)
            pybind_bulk_time = time.perf_counter() - start_time
            results["pybind_bulk_from_numpy"] = pybind_bulk_time
            print(f"   Time: {pybind_bulk_time:.4f}s")
            if python_time > 0 and pybind_bulk_time > 0:
                bulk_vs_python = python_time / pybind_bulk_time
                print(f"   vs Python append: {bulk_vs_python:.1f}x faster — use from_numpy() for bulk load.")
        
        return results
    
    def benchmark_indicators(self, n: int) -> Dict[str, float]:
        """Benchmark technical indicator calculations"""
        print(f"\n{'='*60}")
        print(f"Benchmarking INDICATORS for {n:,} klines")
        print('='*60)
        
        # Create test data
        data = self.generate_test_data(n)
        
        # Create populated arrays
        python_arr = PythonKlineArray(n)
        numpy_arr = NumpyKlineArray(n)
        
        for i in range(n):
            python_arr.append(
                data[0][i], data[1][i], data[2][i], data[3][i], data[4][i],
                data[5][i], data[6][i], data[7][i], data[8][i], data[9][i]
            )
            
            numpy_arr.append(
                timestamp=data[0][i],
                open=data[1][i],
                high=data[2][i],
                low=data[3][i],
                close=data[4][i],
                volume=data[5][i],
                quote_volume=data[6][i],
                trade_count=data[7][i],
                taker_buy_volume=data[8][i],
                taker_buy_quote=data[9][i]
            )
        
        # JAX indicators (optional): build once, warmup, then time
        jax_indicators = None
        if HAS_JAX and JaxKlineIndicators is not None:
            close_np = numpy_arr._data["close"][:n]
            high_np = numpy_arr._data["high"][:n]
            low_np = numpy_arr._data["low"][:n]
            jax_indicators = JaxKlineIndicators.from_numpy_arrays(close_np, high_np, low_np)
            # Warmup (JIT compile)
            _ = jax_indicators.sma(20)
            _ = jax_indicators.atr(14)
            _ = jax_indicators.ema(2.0 / 21.0)
            _ = jax_indicators.rsi(14)
        
        results = {}
        
        # Benchmark SMA
        print("\n1. Simple Moving Average (SMA-20):")
        
        # Python
        start = time.perf_counter()
        python_sma = python_arr.sma(20)
        python_time = time.perf_counter() - start
        results['python_sma'] = python_time
        print(f"   Python: {python_time:.6f}s")
        
        # NumPy
        start = time.perf_counter()
        numpy_sma = numpy_arr.sma(20)
        numpy_time = time.perf_counter() - start
        results['numpy_sma'] = numpy_time
        print(f"   NumPy: {numpy_time:.6f}s")
        
        # Pybind11
        if HAS_PYKLINE:
            pybind_arr = pykline.KlineTensor(n)
            for i in range(n):
                pybind_arr.append(
                    int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                    float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i])
                )
            
            start = time.perf_counter()
            pybind_sma = pybind_arr.sma(20)
            pybind_time = time.perf_counter() - start
            results['pybind_sma'] = pybind_time
            print(f"   Pybind11: {pybind_time:.6f}s")
            
            speedup_vs_python = python_time / pybind_time if pybind_time > 0 else 0
            speedup_vs_numpy = numpy_time / pybind_time if pybind_time > 0 else 0
            print(f"\n{_speedup_line('Python', speedup_vs_python)}")
            print(_speedup_line("NumPy", speedup_vs_numpy))
            
            # Verify results match
            if len(python_sma) > 0 and len(pybind_sma) > 0:
                max_diff = np.max(np.abs(python_sma - np.array(pybind_sma)))
                print(f"   Max difference vs Python: {max_diff:.6e}")
        
        # JAX SMA
        if jax_indicators is not None:
            start = time.perf_counter()
            jax_sma = jax_indicators.sma(20)
            jax_time = time.perf_counter() - start
            results["jax_sma"] = jax_time
            print(f"   JAX: {jax_time:.6f}s")
        
        # Benchmark ATR
        print("\n2. Average True Range (ATR-14):")
        
        # Python
        start = time.perf_counter()
        python_atr = python_arr.atr(14)
        python_time = time.perf_counter() - start
        results['python_atr'] = python_time
        print(f"   Python: {python_time:.6f}s")
        
        # NumPy
        start = time.perf_counter()
        numpy_atr = numpy_arr.atr(14)
        numpy_time = time.perf_counter() - start
        results['numpy_atr'] = numpy_time
        print(f"   NumPy: {numpy_time:.6f}s")
        
        # Pybind11
        if HAS_PYKLINE:
            start = time.perf_counter()
            pybind_atr = pybind_arr.atr(14)
            pybind_time = time.perf_counter() - start
            results['pybind_atr'] = pybind_time
            print(f"   Pybind11: {pybind_time:.6f}s")
            
            speedup_vs_python = python_time / pybind_time if pybind_time > 0 else 0
            speedup_vs_numpy = numpy_time / pybind_time if pybind_time > 0 else 0
            print(f"\n{_speedup_line('Python', speedup_vs_python)}")
            print(_speedup_line("NumPy", speedup_vs_numpy))
        
        # JAX ATR
        if jax_indicators is not None:
            start = time.perf_counter()
            jax_atr = jax_indicators.atr(14)
            jax_time = time.perf_counter() - start
            results["jax_atr"] = jax_time
            print(f"   JAX: {jax_time:.6f}s")
        
        # Benchmark EMA (alpha = 2/(20+1) for ~20-period)
        print("\n3. Exponential Moving Average (EMA, alpha=2/21):")
        alpha_ema = 2.0 / 21.0
        start = time.perf_counter()
        python_ema = python_arr.ema(alpha_ema)
        python_time = time.perf_counter() - start
        results['python_ema'] = python_time
        print(f"   Python: {python_time:.6f}s")
        start = time.perf_counter()
        numpy_ema = numpy_arr.ema(alpha_ema)
        numpy_time = time.perf_counter() - start
        results['numpy_ema'] = numpy_time
        print(f"   NumPy: {numpy_time:.6f}s")
        if HAS_PYKLINE:
            start = time.perf_counter()
            pybind_ema = pybind_arr.ema(alpha_ema)
            pybind_time = time.perf_counter() - start
            results['pybind_ema'] = pybind_time
            print(f"   Pybind11: {pybind_time:.6f}s")
            speedup_vs_python = python_time / pybind_time if pybind_time > 0 else 0
            speedup_vs_numpy = numpy_time / pybind_time if pybind_time > 0 else 0
            print(f"\n{_speedup_line('Python', speedup_vs_python)}")
            print(_speedup_line("NumPy", speedup_vs_numpy))
        
        # JAX EMA
        if jax_indicators is not None:
            start = time.perf_counter()
            jax_ema = jax_indicators.ema(2.0 / 21.0)
            jax_time = time.perf_counter() - start
            results["jax_ema"] = jax_time
            print(f"   JAX: {jax_time:.6f}s")
        
        # Benchmark RSI(14)
        print("\n4. Relative Strength Index (RSI-14):")
        start = time.perf_counter()
        python_rsi = python_arr.rsi(14)
        python_time = time.perf_counter() - start
        results['python_rsi'] = python_time
        print(f"   Python: {python_time:.6f}s")
        start = time.perf_counter()
        numpy_rsi = numpy_arr.rsi(14)
        numpy_time = time.perf_counter() - start
        results['numpy_rsi'] = numpy_time
        print(f"   NumPy: {numpy_time:.6f}s")
        if HAS_PYKLINE:
            start = time.perf_counter()
            pybind_rsi = pybind_arr.rsi(14)
            pybind_time = time.perf_counter() - start
            results['pybind_rsi'] = pybind_time
            print(f"   Pybind11: {pybind_time:.6f}s")
            speedup_vs_python = python_time / pybind_time if pybind_time > 0 else 0
            speedup_vs_numpy = numpy_time / pybind_time if pybind_time > 0 else 0
            print(f"\n{_speedup_line('Python', speedup_vs_python)}")
            print(_speedup_line("NumPy", speedup_vs_numpy))
        
        # JAX RSI
        if jax_indicators is not None:
            start = time.perf_counter()
            jax_rsi = jax_indicators.rsi(14)
            jax_time = time.perf_counter() - start
            results["jax_rsi"] = jax_time
            print(f"   JAX: {jax_time:.6f}s")
        
        return results
    
    def benchmark_dlpack(self, n: int = 10000) -> Dict[str, float]:
        """Benchmark DLPack conversions"""
        if not HAS_PYKLINE:
            return {}
        
        print(f"\n{'='*60}")
        print(f"Benchmarking DLPACK conversions")
        print('='*60)
        
        data = self.generate_test_data(n)
        
        # Create Pybind11 array
        pybind_arr = pykline.KlineTensor(n)
        for i in range(n):
            pybind_arr.append(
                int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i])
            )
        
        results = {}
        
        # Benchmark to_numpy (zero-copy)
        print("\n1. Convert to NumPy:")
        start = time.perf_counter()
        numpy_array = pybind_arr.to_numpy()
        pybind_to_numpy_time = time.perf_counter() - start
        results['pybind_to_numpy'] = pybind_to_numpy_time
        print(f"   Pybind11 → NumPy: {pybind_to_numpy_time:.6f}s")
        
        # Benchmark from_numpy
        print("\n2. Convert from NumPy:")
        start = time.perf_counter()
        pybind_from_numpy = pykline.KlineTensor.from_numpy(numpy_array)
        numpy_to_pybind_time = time.perf_counter() - start
        results['numpy_to_pybind'] = numpy_to_pybind_time
        print(f"   NumPy → Pybind11: {numpy_to_pybind_time:.6f}s")
        
        # Benchmark DLPack export/import
        try:
            import torch
            print("\n3. DLPack conversions (PyTorch):")
            
            # Export to PyTorch
            start = time.perf_counter()
            dlpack_capsule = pybind_arr.__dlpack__()
            torch_tensor = torch.from_dlpack(dlpack_capsule)
            export_time = time.perf_counter() - start
            results['dlpack_export'] = export_time
            print(f"   Export to PyTorch: {export_time:.6f}s")
            
            # Import from PyTorch (we copy data; producer keeps ownership)
            start = time.perf_counter()
            new_capsule = torch_tensor.__dlpack__()
            imported = pykline.KlineTensor.from_dlpack(new_capsule)
            import_time = time.perf_counter() - start
            results['dlpack_import'] = import_time
            print(f"   Import from PyTorch: {import_time:.6f}s")
            print(f"\n   PyTorch tensor shape: {torch_tensor.shape}")
            print(f"   PyTorch tensor dtype: {torch_tensor.dtype}")
            
        except ImportError:
            print("   PyTorch not available for DLPack benchmark")
        
        return results
    
    def benchmark_random_access(self, n: int = 100000) -> Dict[str, float]:
        """Benchmark random access operations"""
        print(f"\n{'='*60}")
        print(f"Benchmarking RANDOM ACCESS for {n:,} klines")
        print('='*60)
        
        data = self.generate_test_data(n)
        
        # Python array
        python_arr = PythonKlineArray(n)
        for i in range(n):
            python_arr.append(
                data[0][i], data[1][i], data[2][i], data[3][i], data[4][i],
                data[5][i], data[6][i], data[7][i], data[8][i], data[9][i]
            )
        
        # Pybind11 array
        if HAS_PYKLINE:
            pybind_arr = pykline.KlineTensor(n)
            for i in range(n):
                pybind_arr.append(
                    int(data[0][i]), float(data[1][i]), float(data[2][i]), float(data[3][i]), float(data[4][i]),
                    float(data[5][i]), float(data[6][i]), int(data[7][i]), float(data[8][i]), float(data[9][i])
                )
        
        results = {}
        
        # Test 1: Sequential access
        print("\n1. Sequential access (reading all klines):")
        
        # Python
        start = time.perf_counter()
        for i in range(n):
            kline = python_arr.get(i)
            _ = kline.body  # Access property
        python_seq_time = time.perf_counter() - start
        results['python_seq'] = python_seq_time
        print(f"   Python: {python_seq_time:.4f}s")
        
        # Pybind11
        if HAS_PYKLINE:
            start = time.perf_counter()
            for i in range(n):
                kline = pybind_arr.get(i)
                _ = kline.body()  # Call method
            pybind_seq_time = time.perf_counter() - start
            results['pybind_seq'] = pybind_seq_time
            print(f"   Pybind11: {pybind_seq_time:.4f}s")
            
            speedup = python_seq_time / pybind_seq_time if pybind_seq_time > 0 else 0
            print(f"   Speedup: {speedup:.1f}x")
        
        # Test 2: Random access
        print("\n2. Random access (10% of klines):")
        indices = np.random.choice(n, size=n//10, replace=False)
        
        # Python
        start = time.perf_counter()
        for idx in indices:
            kline = python_arr.get(idx)
            _ = kline.is_bullish
        python_rand_time = time.perf_counter() - start
        results['python_rand'] = python_rand_time
        print(f"   Python: {python_rand_time:.4f}s")
        
        # Pybind11
        if HAS_PYKLINE:
            start = time.perf_counter()
            for idx in indices:
                kline = pybind_arr.get(idx)
                _ = kline.is_bullish()
            pybind_rand_time = time.perf_counter() - start
            results['pybind_rand'] = pybind_rand_time
            print(f"   Pybind11: {pybind_rand_time:.4f}s")
            
            speedup = python_rand_time / pybind_rand_time if pybind_rand_time > 0 else 0
            print(f"   Speedup: {speedup:.1f}x")
        
        return results
    
    def run_all(self):
        """Run all benchmarks"""
        print("🚀 KLINE DATA STRUCTURE BENCHMARK 🚀")
        print("Comparing implementations:")
        print("1. Pure Python (baseline)")
        print("2. NumPy optimized")
        print("3. Pybind11 C++ (with DLPack)")
        if HAS_JAX:
            print("4. JAX (jitted indicators)")
        print("\n" + "="*60)
        
        all_results = []
        
        for n in self.num_klines:
            print(f"\n{'#'*60}")
            print(f"TESTING WITH {n:,} KLINES")
            print(f"{'#'*60}")
            
            # Run benchmarks
            append_results = self.benchmark_append(n)
            indicator_results = self.benchmark_indicators(n)
            
            # Store results
            result = {
                'n_klines': n,
                **append_results,
                **indicator_results
            }
            all_results.append(result)
        
        # Run special benchmarks
        print(f"\n{'#'*60}")
        print(f"SPECIALIZED BENCHMARKS")
        print(f"{'#'*60}")
        
        dlpack_results = self.benchmark_dlpack(10000)
        access_results = self.benchmark_random_access(100000)
        
        # Create summary DataFrame
        df = pd.DataFrame(all_results)
        
        # Descriptive summary statistics
        print(f"\n{'='*60}")
        print("SUMMARY STATISTICS")
        print('='*60)
        
        if HAS_PYKLINE:
            for col in ['append', 'sma', 'atr', 'ema', 'rsi']:
                python_col = f'python_{col}'
                pybind_col = f'pybind_{col}'
                if python_col in df.columns and pybind_col in df.columns:
                    avg = (df[python_col] / df[pybind_col]).mean()
                    print(f"  {col.upper():6} — Pybind11 vs Python (avg): {avg:.1f}x")
            if 'pybind_bulk_from_numpy' in df.columns and 'python_append' in df.columns:
                bulk_speedup = (df['python_append'] / df['pybind_bulk_from_numpy']).mean()
                print(f"  BULK   — from_numpy vs Python append (avg): {bulk_speedup:.1f}x (use from_numpy for bulk load)")
        
        print(f"\n  What each metric means:")
        print(f"  • Append: time for n single-row appends from Python (each Pybind11 append crosses Python↔C++).")
        print(f"  • SMA/ATR/EMA/RSI: time to compute indicator after tensor is built.")
        print(f"  • Bulk (from_numpy): one Python→C++ call + memcpy; recommended for loading many rows.")
        print(f"  • Speedup > 1 = Pybind11 faster; < 1 = Python faster.")
        
        # Plot results (more charts, descriptive)
        self.plot_results(df)
        
        return df
    
    def plot_results(self, df: pd.DataFrame):
        """Plot benchmark results: 4x2 grid with Append, SMA, ATR, EMA, RSI, Memory, Bulk, Speedup."""
        fig, axes = plt.subplots(4, 2, figsize=(14, 18))
        n_vals = df['n_klines'].values
        x_idx = np.arange(len(n_vals))
        x_labels = [f'{n:,}' for n in n_vals]
        
        # --- Row 0: Append, SMA ---
        ax = axes[0, 0]
        if 'python_append' in df.columns:
            ax.plot(n_vals, df['python_append'], 'o-', label='Python', linewidth=2)
            ax.plot(n_vals, df['numpy_append'], 's-', label='NumPy', linewidth=2)
        if 'pybind_append' in df.columns:
            ax.plot(n_vals, df['pybind_append'], '^-', label='Pybind11 (reserve)', linewidth=2)
        if 'pybind_append_no_reserve' in df.columns:
            ax.plot(n_vals, df['pybind_append_no_reserve'], 'v--', label='Pybind11 (no reserve)', linewidth=1.5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Number of klines (n)')
        ax.set_ylabel('Time (s)')
        ax.set_title('Append: time for n single-row appends from Python')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[0, 1]
        if 'python_sma' in df.columns:
            ax.plot(n_vals, df['python_sma'], 'o-', label='Python', linewidth=2)
            ax.plot(n_vals, df['numpy_sma'], 's-', label='NumPy', linewidth=2)
        if 'pybind_sma' in df.columns:
            ax.plot(n_vals, df['pybind_sma'], '^-', label='Pybind11', linewidth=2)
        if 'jax_sma' in df.columns:
            ax.plot(n_vals, df['jax_sma'], 'd-', label='JAX', linewidth=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Number of klines (n)')
        ax.set_ylabel('Time (s)')
        ax.set_title('SMA(20): Simple Moving Average')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # --- Row 1: ATR, EMA ---
        ax = axes[1, 0]
        if 'python_atr' in df.columns:
            ax.plot(n_vals, df['python_atr'], 'o-', label='Python', linewidth=2)
            ax.plot(n_vals, df['numpy_atr'], 's-', label='NumPy', linewidth=2)
        if 'pybind_atr' in df.columns:
            ax.plot(n_vals, df['pybind_atr'], '^-', label='Pybind11', linewidth=2)
        if 'jax_atr' in df.columns:
            ax.plot(n_vals, df['jax_atr'], 'd-', label='JAX', linewidth=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Number of klines (n)')
        ax.set_ylabel('Time (s)')
        ax.set_title('ATR(14): Average True Range')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[1, 1]
        if 'python_ema' in df.columns:
            ax.plot(n_vals, df['python_ema'], 'o-', label='Python', linewidth=2)
            ax.plot(n_vals, df['numpy_ema'], 's-', label='NumPy', linewidth=2)
        if 'pybind_ema' in df.columns:
            ax.plot(n_vals, df['pybind_ema'], '^-', label='Pybind11', linewidth=2)
        if 'jax_ema' in df.columns:
            ax.plot(n_vals, df['jax_ema'], 'd-', label='JAX', linewidth=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Number of klines (n)')
        ax.set_ylabel('Time (s)')
        ax.set_title('EMA(alpha=2/21): Exponential Moving Average')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # --- Row 2: RSI, Memory ---
        ax = axes[2, 0]
        if 'python_rsi' in df.columns:
            ax.plot(n_vals, df['python_rsi'], 'o-', label='Python', linewidth=2)
            ax.plot(n_vals, df['numpy_rsi'], 's-', label='NumPy', linewidth=2)
        if 'pybind_rsi' in df.columns:
            ax.plot(n_vals, df['pybind_rsi'], '^-', label='Pybind11', linewidth=2)
        if 'jax_rsi' in df.columns:
            ax.plot(n_vals, df['jax_rsi'], 'd-', label='JAX', linewidth=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Number of klines (n)')
        ax.set_ylabel('Time (s)')
        ax.set_title('RSI(14): Relative Strength Index')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[2, 1]
        if 'python_mem' in df.columns:
            w = 0.25
            ax.bar(x_idx - w, df['python_mem'], width=w, label='Python')
            ax.bar(x_idx, df['numpy_mem'], width=w, label='NumPy')
            if 'pybind_mem' in df.columns:
                ax.bar(x_idx + w, df['pybind_mem'], width=w, label='Pybind11')
            ax.set_xticks(x_idx)
            ax.set_xticklabels(x_labels)
            ax.set_xlabel('Number of klines (n)')
            ax.set_ylabel('Memory (MB)')
            ax.set_title('Peak memory delta during append run\n(Pybind11: capacity; Python/NumPy: allocation pattern may differ)')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
        
        # --- Row 3: Bulk load, Speedups ---
        ax = axes[3, 0]
        if 'python_append' in df.columns and 'pybind_bulk_from_numpy' in df.columns:
            ax.plot(n_vals, df['python_append'], 'o-', label='Python (n appends)', linewidth=2)
            ax.plot(n_vals, df['pybind_bulk_from_numpy'], '^-', label='Pybind11 (from_numpy)', linewidth=2)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Number of klines (n)')
            ax.set_ylabel('Time (s)')
            ax.set_title('Bulk load: build tensor with n rows')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'Bulk load data not available', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Bulk load')
        
        ax = axes[3, 1]
        if HAS_PYKLINE and 'python_append' in df.columns:
            w = 0.12
            append_speedup = (df['python_append'] / df['pybind_append']).values if 'pybind_append' in df.columns else np.zeros(len(x_idx))
            sma_speedup = (df['python_sma'] / df['pybind_sma']).values if 'pybind_sma' in df.columns else np.zeros(len(x_idx))
            atr_speedup = (df['python_atr'] / df['pybind_atr']).values if 'pybind_atr' in df.columns else np.zeros(len(x_idx))
            ema_speedup = (df['python_ema'] / df['pybind_ema']).values if 'pybind_ema' in df.columns else np.zeros(len(x_idx))
            rsi_speedup = (df['python_rsi'] / df['pybind_rsi']).values if 'pybind_rsi' in df.columns else np.zeros(len(x_idx))
            ax.bar(x_idx - 2 * w, append_speedup, width=w, label='Append')
            ax.bar(x_idx - w, sma_speedup, width=w, label='SMA')
            ax.bar(x_idx, atr_speedup, width=w, label='ATR')
            ax.bar(x_idx + w, ema_speedup, width=w, label='EMA')
            ax.bar(x_idx + 2 * w, rsi_speedup, width=w, label='RSI')
            all_speeds = [append_speedup, sma_speedup, atr_speedup, ema_speedup, rsi_speedup]
            if 'jax_sma' in df.columns:
                jax_sma_s = (df['python_sma'] / df['jax_sma']).values
                jax_atr_s = (df['python_atr'] / df['jax_atr']).values
                jax_ema_s = (df['python_ema'] / df['jax_ema']).values
                jax_rsi_s = (df['python_rsi'] / df['jax_rsi']).values
                ax.bar(x_idx + 3 * w, jax_sma_s, width=w, label='JAX SMA')
                ax.bar(x_idx + 4 * w, jax_atr_s, width=w, label='JAX ATR')
                ax.bar(x_idx + 5 * w, jax_ema_s, width=w, label='JAX EMA')
                ax.bar(x_idx + 6 * w, jax_rsi_s, width=w, label='JAX RSI')
                all_speeds.extend([jax_sma_s, jax_atr_s, jax_ema_s, jax_rsi_s])
            ax.set_xticks(x_idx)
            ax.set_xticklabels(x_labels)
            ax.set_xlabel('Number of klines (n)')
            ax.set_ylabel('Speedup (×)')
            ax.set_title('Pybind11 & JAX speedup vs Python by operation')
            ax.axhline(y=1, color='red', linestyle='--', alpha=0.6)
            ax.legend(loc='upper right', fontsize=7)
            ax.grid(True, alpha=0.3, axis='y')
            y_max = max((s.max() for s in all_speeds if len(s)), default=1)
            for i in range(len(x_idx)):
                for val, off in [(append_speedup[i], -2*w), (sma_speedup[i], -w), (atr_speedup[i], 0), (ema_speedup[i], w), (rsi_speedup[i], 2*w)]:
                    if val > 0:
                        ax.text(i + off, val + y_max * 0.02, f'{val:.0f}', ha='center', fontsize=5)
            if 'jax_sma' in df.columns:
                for i in range(len(x_idx)):
                    for val, off in [(jax_sma_s[i], 3*w), (jax_atr_s[i], 4*w), (jax_ema_s[i], 5*w), (jax_rsi_s[i], 6*w)]:
                        if val > 0:
                            ax.text(i + off, val + y_max * 0.02, f'{val:.0f}', ha='center', fontsize=5)
        else:
            ax.text(0.5, 0.5, 'Speedup data not available', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Speedup vs Python')
        
        suptitle = 'Kline benchmark: Python vs NumPy vs Pybind11 (C++ with DLPack)'
        if HAS_JAX and 'jax_sma' in df.columns:
            suptitle += ' vs JAX'
        plt.suptitle(suptitle, fontsize=12, y=1.01)
        plt.tight_layout()
        # Save to output folder instead of top level
        output_png = os.path.join(_output_dir, 'kline_benchmark.png')
        plt.savefig(output_png, dpi=150, bbox_inches='tight')
        plt.close()

def main() -> None:
    benchmark = Benchmark()
    results_df = benchmark.run_all()
    output_csv = os.path.join(_output_dir, 'benchmark_results.csv')
    results_df.to_csv(output_csv, index=False)
    print(f"\nResults saved to '{output_csv}'")
    print(f"Plot saved to '{os.path.join(_output_dir, 'kline_benchmark.png')}'")


if __name__ == "__main__":
    main()