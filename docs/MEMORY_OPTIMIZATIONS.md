# Memory optimizations – todo and plan

Use this file to track progress when working on memory improvements. Check off items as you complete them.

**Context:** KlineTensor can show higher process RSS than Python/NumPy in benchmarks because (1) RSS reflects `std::vector` *capacity* not logical size, (2) indicator calls allocate temporary buffers, (3) C++ allocator/fragmentation. Below is the plan and where to implement each improvement.

---

## Plan overview

| # | Priority | Item | Status |
|---|----------|------|--------|
| 1 | High | trim_to_fit after bulk load + docs | [ ] |
| 2 | High | Indicators: write into user buffer (no temp vector) | [ ] |
| 3 | Medium | SMA large-n: avoid full `closes(n)` temporary | [ ] |
| 4 | Medium | Smaller vector growth or smarter reserve | [ ] |
| 5 | Medium | Benchmark: report capacity vs size | [ ] |
| 6 | Low | Reduce per-tensor overhead | [ ] |
| 7 | Low | Optional: jemalloc/mimalloc | [ ] |
| 8 | Low | Bollinger (and others) out= with direct write | [ ] |

---

## Todo list (with locations)

### 1. trim_to_fit after bulk load + document

- [ ] **Code:** Call `trim_to_fit()` at the end of `from_numpy` in bindings (after bulk copy). Optional: add a `trim_after_load=True` parameter if you want it opt-in.
- [ ] **Docs:** In README or USAGE, document that after bulk load (`from_numpy`, large `extend`) users can call `trim_to_fit()` to release excess capacity and match RSS to logical size.
- **Files:** `bindings.cpp` (from_numpy), `docs/USAGE.md` or `README.md`
- **Note:** We already have `trim_to_fit()` on KlineTensor; this is about calling it automatically after bulk load and documenting it.

---

### 2. Indicators: write into user buffer (no temp vector)

- [ ] **C++ API:** Add overloads or optional params so TA functions can write into a `double* out` (and length) instead of returning `std::vector<double>`. E.g. `calculate_sma(data, n, period, out, out_len)` or in-place variant.
- [ ] **KlineTensor:** Add methods or extend existing ones to support writing directly into a provided buffer (e.g. for Python `out=` pass the NumPy buffer pointer and size, and have C++ write there only).
- [ ] **Bindings:** For `sma`, `ema`, `rsi`, `atr`: when `out` is provided, call the “write-into-buffer” path and avoid allocating `std::vector<double> result`; write directly into the NumPy array’s buffer.
- **Files:** `indicators.hpp` / `indicators.cpp` (new signatures or impl), `kline.hpp` / `kline.cpp` (if tensor-level API), `bindings.cpp` (use buffer path when `out` is not None)
- **Note:** Removes the temporary vector in the hot path when user passes `out=`.

---

### 3. SMA large-n: avoid full `closes(n)` temporary

- [ ] **Option A:** Implement SMA that works directly on packed `Kline*` (sliding window over `.close` without packing into a contiguous `double` array). May need a dedicated SIMD or scalar path for Kline layout.
- [ ] **Option B:** Process in chunks: e.g. pack and compute SMA in chunks of 4096 so scratch is O(chunk_size) not O(n).
- **Files:** `kline.cpp` (KlineTensor::sma), possibly `indicators.cpp` (new helper or signature)
- **Note:** Saves ~8n bytes during SMA for n ≥ 1024 (e.g. 100k → ~800 KB).

---

### 4. Smaller vector growth or smarter reserve

- [ ] **Research:** Confirm current growth factor (e.g. 2x in libstdc++). Decide target (e.g. 1.5x) or “reserve only up to size + small margin” after growth.
- [ ] **Code:** Use a custom allocator or a wrapper that reallocates with a smaller growth factor; or after each growth, optionally shrink to “size + margin” if that’s acceptable for your workload.
- **Files:** `kline.cpp` / `kline.hpp` (if we change how we use `std::vector`, e.g. custom allocator or wrapper)
- **Note:** Non-trivial; may require custom allocator or replacing `std::vector` usage. Lower priority unless append-without-reserve is common.

---

### 5. Benchmark: report capacity vs size

- [ ] **Code:** In benchmark memory reporting, also print `size()` and `capacity()` (and e.g. `capacity * sizeof(Kline) / 1024 / 1024` MB) for KlineTensor.
- [ ] **Docs:** One-line note in benchmark output or in OPTIMIZATIONS.md: “Memory = process RSS; Pybind11 uses capacity, so call trim_to_fit() after load for minimal footprint.”
- **Files:** `benchmarks/benchmark.py` (where pybind memory is printed), optionally `docs/OPTIMIZATIONS.md`

---

### 6. Reduce per-tensor overhead

- [ ] **Design:** Store `shape_` and `strides_` inside the same allocation as the DLTensor descriptor, or use one struct for “descriptor + shape + strides” to reduce number of small allocations and cache footprint.
- [ ] **Code:** Refactor KlineTensor’s layout (descriptor, shape, strides) accordingly.
- **Files:** `kline.hpp`, `kline.cpp`
- **Note:** Small gain per tensor; most useful when many KlineTensor instances exist.

---

### 7. Optional: jemalloc / mimalloc

- [ ] **Build:** Link extension or runner against jemalloc or mimalloc (e.g. `LD_PRELOAD` or link the extension with the allocator).
- [ ] **Docs:** Add a short note in README or install: “For lower RSS you can use jemalloc/mimalloc.”
- **Files:** `install.sh` or build docs, README
- **Note:** No API change; reduces fragmentation.

---

### 8. Bollinger (and others) out= with direct write

- [ ] **C++:** Add “write into buffer” variant for Bollinger (and any other indicator that currently only returns `std::vector<double>`).
- [ ] **Bindings:** Add `out=` for `bollinger_bands` (e.g. single array shape `(out_len, 3)` or three arrays) and wire to the direct-write C++ path so no temporary vector is allocated.
- **Files:** `indicators.hpp` / `indicators.cpp`, `bindings.cpp`
- **Note:** Same idea as item 2; can be done when doing the general “write into user buffer” work.

---

## Where we are (quick reference)

- **Not started:** All items above are unchecked.
- **Before starting:** Read this file and the list; pick one item (e.g. 1 or 2), check it off step by step, then move to the next.
- **After each change:** Run tests (`pytest tests/`) and benchmarks to confirm no regression and that memory improves as expected.

---

## Order suggestion

1. Do **#1** (trim_to_fit + docs) and **#5** (benchmark capacity/size) first—quick and sets a baseline.
2. Then **#2** (indicators write into buffer) and **#8** (Bollinger out=)—biggest win for indicator memory.
3. Then **#3** (SMA scratch buffer).
4. Leave **#4**, **#6**, **#7** for later or as needed.
