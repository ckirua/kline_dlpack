# How the optimizations work

This document explains the C++ optimizations used in kline_dlpack: SIMD SMA, packed close buffer, ATR running window, and DLPack ownership.

---

## 1. SMA: SIMD (AVX2)

### What it does

Simple Moving Average is computed as a **sliding window sum**: for each index `i`, sum the last `period` values and divide by `period`. The implementation uses:

- **AVX2** to sum the first window 4 doubles at a time (`_mm256_add_pd`).
- **4× loop unroll** in the sliding loop to reduce branch and loop overhead.

### Where it lives

- **`kline.cpp`**: `sma_simd_avx2(data, n, period)` when `__AVX2__` is defined.
- **`ta::calculate_sma(const double* data, n, period)`** calls it when `n >= 256`; otherwise uses scalar code.

### How it works

1. **Initial sum (first window)**  
   Sum `data[0] .. data[period-1]` using `_mm256_loadu_pd` and `_mm256_add_pd` in steps of 4. Any remainder (e.g. `period % 4`) is summed in a small scalar loop. The 4-lane vector sum is reduced to a scalar with a horizontal add, then added to the remainder.  
   `result[0] = sum / period`.

2. **Sliding loop**  
   For `i = 1 .. out_len-1`:  
   `sum = sum - data[i-1] + data[i+period-1]`,  
   `result[i] = sum / period`.  
   The loop is **unrolled 4×**: one iteration updates `sum` four times and writes four `result` elements. This improves instruction-level parallelism and reduces loop overhead.

3. **Fallback**  
   When `__AVX2__` is not defined (e.g. no `-march=native`), or when `n < 256`, the same recurrence is used in plain scalar form.

### Why it helps

- Initial window: 4× fewer add operations and better use of the SIMD unit.
- Sliding: same recurrence, but 4× unroll cuts loop overhead and can help the compiler schedule instructions.

---

## 2. SMA: Packed close buffer (cache-friendly)

### What it does

`KlineTensor` stores an array of **80-byte `Kline` structs**. Reading only `.close` means **strided access** (every 80 bytes), which is cache-unfriendly. For **large** series we copy all `close` values into a **contiguous** `double` buffer, then run SMA (including the SIMD path) on that buffer.

### Where it lives

- **`KlineTensor::sma(period)`** in `kline.cpp`:
  - If `n >= 4096`: allocate `closes[0..n-1]`, fill from `data_[i].close`, call `ta::calculate_sma(closes.data(), n, period)` (which may use SIMD).
  - If `n < 4096`: call `ta::calculate_sma(data_.data(), n, period)` directly on `Kline*` (no extra buffer).

### How it works

1. **Large path (`n >= 4096`)**  
   - One pass: `closes[i] = data_[i].close` (strided reads, contiguous writes).  
   - Then: `calculate_sma(closes.data(), n, period)` on contiguous `double*`, so the sliding loop has **sequential, cache-friendly** access. When AVX2 is available and `n >= 256`, the SIMD SMA above is used.

2. **Small path (`n < 4096`)**  
   - No extra allocation.  
   - `calculate_sma(klines, n, period)` uses `klines[i].close` in a single pass with a running sum (scalar or SIMD is not used on `Kline*` here; the double* SIMD path is only for the packed buffer).

### Why it helps

- Contiguous `close` gives better cache line use and prefetch.
- The SIMD path is only applied to contiguous `double*`; the packed buffer is what allows that on large `KlineTensor` data.

---

## 3. ATR: Running window (O(n) instead of O(n×period))

### What it does

Average True Range (ATR) is the average of **True Range** over the last `period` bars. True Range for bar `i` is:

`max(high - low, |high - prev_close|, |low - prev_close|)`.

A naive implementation recomputes the sum for each output (O(n×period)). Here we use a **running window**: one new TR and one old TR per step, so work is O(n).

### Where it lives

- **`kline.cpp`**: `tr_one(k, prev)` and `ta::calculate_atr(klines, n, period)`.

### How it works

1. **`tr_one(k, prev)`**  
   Computes True Range for one bar: `high - low` and, if `prev` is not null, `|high - prev->close|` and `|low - prev->close|`; returns the maximum of the three.

2. **First window**  
   Fill `tr_buf[0..period-1]` with TR for the first `period` bars.  
   `sum = sum(tr_buf)`,  
   `result[0] = sum / period`.

3. **Sliding**  
   For `i = period .. n-1`:  
   - Compute new TR for bar `i`.  
   - Index of the value that “drops out” is `(i - period) % period` in a circular buffer.  
   - `sum = sum - tr_buf[out_idx] + new_tr`,  
   - `tr_buf[out_idx] = new_tr`,  
   - `result[i - period + 1] = sum / period`.

So we keep a circular buffer of the last `period` TR values and update the sum in O(1) per bar.

### Why it helps

- Before: O(n×period) (nested loops over period for each bar).
- After: O(n) with one TR and one add/sub per bar, and a small buffer of size `period`.

---

## 4. DLPack: Ownership and no double-free

### What it does

When we export a `KlineTensor` to DLPack (e.g. for PyTorch), we create a **capsule** that points to a `DLManagedTensor`. Only **one** owner should call the deleter; we avoid double-free and use-after-free by:

- Giving the capsule **no** destructor; the **consumer** (e.g. PyTorch) is responsible for calling the deleter when it is done.
- **Releasing** our internal pointer when we create the capsule so our destructor does not delete the same memory.

### Where it lives

- **`bindings.cpp`**: `__dlpack__` creates the capsule (no third-argument destructor), then calls `self.release_dlpack()`.
- **`kline.cpp`**: `ToDLPack()` builds a `DLManagedTensorHolder` (wrapper with idempotent deleter), `release_dlpack()` sets `dl_managed_ = nullptr`, `cleanup_dlpack()` only deletes if we still own a holder.

### How it works

1. **`ToDLPack()`**  
   Allocates a `DLManagedTensorHolder` (holds `DLManagedTensor` + `deleted` flag). Sets `dl_managed_` to the inner `DLManagedTensor`. The deleter, when called, checks `!holder->deleted`, sets `deleted = true`, and `delete holder`. So the deleter is **idempotent** if something calls it twice.

2. **`__dlpack__`**  
   Calls `ToDLPack()`, then `release_dlpack()` so we no longer hold `dl_managed_`. Returns a capsule with **no** destructor. PyTorch (or another consumer) will call the deleter when the tensor is destroyed.

3. **`~KlineTensor()`**  
   Calls `cleanup_dlpack()`. If we still own a holder (e.g. we never exported), we delete it. If we already released (e.g. after `__dlpack__`), we do nothing.

4. **`FromDLPack`**  
   We **copy** data from the incoming DLPack tensor and **do not** call the producer’s deleter, so the producer (e.g. PyTorch) keeps ownership and frees when its tensor is destroyed. That avoids use-after-free on the producer’s tensor.

### Why it helps

- Single owner of the exported DLPack buffer: consumer calls deleter once.
- No double-free, no use-after-free when mixing our code with PyTorch’s lifecycle.

---

## 5. Build flags

- **`setup.py`** (Linux): `-O3 -march=native -ffast-math`.  
  `-march=native` enables AVX2 on supported CPUs and defines `__AVX2__`, so the SIMD SMA path is compiled and used when `n >= 256` on contiguous `double*` data.
- **Packed path** threshold is **4096** klines in `KlineTensor::sma`; the SIMD threshold in `ta::calculate_sma(double*, ...)` is **256** elements.

These values can be tuned (e.g. lower packed threshold for more cache-friendly SMA at smaller sizes, or change SIMD threshold) in `kline.cpp`.
