# Library optimizations – buffer extraction and generic data struct

Use this file to plan and track work for making the library more general: **extract the buffer outside of Kline** so storage is reusable, and **allow the data struct to be a separate class** that you build a tensor/view on top of.

**Context:** Today `KlineTensor` owns a `std::vector<Kline>` and mixes (1) raw storage (capacity, resize, append bytes), (2) DLPack descriptor, and (3) Kline-specific API (append 10 args, indicators, get/set Kline). The goal is to separate: **buffer** (generic row storage) → **typed view/tensor** (row type + DLPack + accessors) → **domain class** (e.g. `KlineTensor` = view over `Kline` with kline-specific methods).

---

## Target architecture (sketch)

```
┌─────────────────────────────────────────────────────────────────┐
│  RowStruct (user-defined)                                        │
│  e.g. Kline, Tick, Bar, etc. — just a struct with fixed layout  │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│  Buffer (generic)                                                │
│  - row_stride (bytes per row)                                    │
│  - raw storage: reserve, resize, size, capacity, data(),         │
│    append_raw(bytes), extend(Buffer), clear, trim_to_fit         │
│  - no knowledge of Kline or any row type                         │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│  TypedTensor<Row> or TensorView<Row> (generic over row type)     │
│  - holds or references Buffer + row type                         │
│  - get/set Row, operator[], size, capacity, data()               │
│  - DLPack: shape/strides derived from Row (e.g. shape[1]=fields) │
│  - optional: append(Row), extend(TypedTensor<Row>)             │
└─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│  KlineTensor (domain-specific)                                   │
│  - implemented as TypedTensor<Kline> + Kline-specific API        │
│  - append(ts, o, h, l, c, ...) — 10-arg convenience             │
│  - sma, ema, rsi, atr, bollinger_bands (use .close etc.)         │
│  - Python bindings: same surface as today                       │
└─────────────────────────────────────────────────────────────────┘
```

**Benefits:** (1) Reuse the same buffer/tensor code for other row types (Tick, Bar, custom). (2) Test and optimize buffer and DLPack once. (3) Clear separation: buffer = storage, view = typed access + export, domain = kline-specific logic.

---

## Plan overview

| # | Phase | Item | Status |
|---|--------|------|--------|
| 1 | A | Introduce `Buffer` class (row-stride, raw storage) | [x] |
| 2 | A | Implement Buffer: reserve, resize, append_raw, extend, clear, trim_to_fit, data(), size, capacity | [x] |
| 3 | B | Introduce `TypedTensor<Row>` (or name of choice) using Buffer | [x] |
| 4 | B | TypedTensor: get/set Row, operator[], DLPack (ToDLPack, FromDLPack), shape/strides from Row | [x] |
| 5 | C | Refactor KlineTensor to use TypedTensor<Kline> (or Buffer + Kline accessors) | [x] |
| 6 | C | Keep Kline-specific API on KlineTensor (append 10-arg, indicators); delegate storage to Buffer/TypedTensor | [x] |
| 7 | D | Bindings: keep KlineTensor as main Python class; optionally expose Buffer or TypedTensor for advanced use | [x] |
| 8 | D | Docs and example: how to add a new row type (e.g. Tick) and build a tensor from it | [x] |

---

## Todo list (with locations)

### Phase A: Buffer (generic row storage)

#### 1. Introduce `Buffer` class

- [ ] **New type:** A class (e.g. `Buffer` or `RowBuffer`) that owns a contiguous block of memory with a fixed **row stride** (bytes per row). No template on row type—just `row_stride_` and `std::vector<uint8_t>` (or `std::unique_ptr<uint8_t[]>` + size/capacity) so any struct layout can sit on top.
- [ ] **Header:** Declare in `buffer.hpp` (or `include/row_buffer.hpp`). Include from `kline.hpp` or from the new tensor header.
- **Files:** New `buffer.hpp`, optionally `buffer.cpp` if you prefer non-inline impl.
- **Note:** Alternative: keep using `std::vector<T>` internally but wrap it in a type-erased interface (e.g. `Buffer` that holds `void*` + row_stride + size/capacity). The minimal extraction is: one class that owns `vector<uint8_t>` and exposes `row_stride`, `size()`, `capacity()`, `data()`, `reserve(n_rows)`, `resize(n_rows)`, `append_raw(const void* row)`, `extend(const Buffer&)`, `clear()`, `trim_to_fit()`.

#### 2. Implement Buffer operations

- [ ] **Methods:**  
  - `reserve(size_t num_rows)`, `resize(size_t num_rows)`, `size()`, `capacity()` (in rows).  
  - `data()` → `void*` / `const void*` (raw pointer to first byte).  
  - `append_raw(const void* row)` — append one row (row_stride bytes).  
  - `extend(const Buffer& other)` — append all rows of `other` (same row_stride).  
  - `clear()`, `trim_to_fit()`.  
- [ ] **Invariants:** After every mutation, size/capacity are in rows; storage size = capacity * row_stride.
- **Files:** `buffer.cpp` and/or inline in `buffer.hpp`.
- **Note:** Copy/move constructor and assignment for Buffer so KlineTensor (or TypedTensor) can hold it by value.

---

### Phase B: Typed view / tensor over Buffer

#### 3. Introduce TypedTensor<Row> (or TensorView<Row>)

- [ ] **Template:** `template<typename Row>` class that either (a) owns a `Buffer` with `row_stride = sizeof(Row)`, or (b) holds a reference/pointer to a `Buffer` + row stride (if you want non-owning views later). Start with owning: `Buffer buffer_` inside `TypedTensor<Kline>`.
- [ ] **Accessors:** `get(size_t i) const`, `set(size_t i, const Row&)`, `operator[](size_t i)`, `data()` → `Row*`, `size()`, `capacity()`, `empty()` — all delegate to `buffer_` with cast to `Row*`.
- **Files:** New `tensor.hpp` (or `typed_tensor.hpp`), optionally `tensor.cpp` for non-template parts.
- **Note:** Keep DLPack and writable flag in TypedTensor (or in a mixin) so that one implementation serves Kline and future row types.

#### 4. TypedTensor: DLPack and shape/strides

- [ ] **DLPack:** Move `dl_tensor_`, `shape_`, `strides_`, `dl_managed_`, `setup_dltensor()`, `cleanup_dlpack()`, `ToDLPack()`, `release_dlpack()`, `FromDLPack()` into TypedTensor (or a base). Shape: `shape_[0] = size()`, `shape_[1] = number of fields` (for Kline you can use a constant or a trait). Strides: `strides_[0] = sizeof(Row)`, `strides_[1] = sizeof(double)` (or derive from Row layout if you want to be generic).
- [ ] **FromDLPack:** Decode external DLPack tensor (same layout as today: 2D float64, row stride ≥ sizeof(Row)), allocate Buffer, copy bytes, return TypedTensor<Row> (or KlineTensor wrapping it).
- **Files:** `tensor.hpp` / `tensor.cpp`, `kline.cpp` (later: delegate to TypedTensor<Kline>).
- **Note:** Kline has 10 “logical” fields; shape_[1]=10 and strides_[1]=8 is already in use. TypedTensor can take shape[1] and stride[1] as parameters or from a trait (e.g. `KlineTraits::dlpack_cols()`).

---

### Phase C: KlineTensor on top of Buffer + typed view

#### 5. Refactor KlineTensor to use TypedTensor<Kline>

- [ ] **Storage:** KlineTensor no longer owns `std::vector<Kline>`. It owns (or aliases) `TypedTensor<Kline>` which owns `Buffer` with `row_stride = sizeof(Kline)`. All `size()`, `capacity()`, `data()`, `reserve()`, `resize()`, `clear()`, `trim_to_fit()` delegate to the TypedTensor/Buffer.
- [ ] **Append:** `append(const Kline&)`, `append_raw(const void*)` → buffer append one row. `append(ts, o, h, l, c, ...)` → construct Kline, then append(Kline).
- [ ] **Extend:** `extend(const KlineTensor& other)` → buffer.extend(other.buffer()) (or TypedTensor::extend).
- [ ] **Accessors:** get/set/operator[] delegate to TypedTensor<Kline>.
- **Files:** `kline.hpp`, `kline.cpp` — reduce to Kline-specific API and delegation to TypedTensor/Buffer.
- **Note:** Indicators (sma, ema, rsi, atr, bollinger_bands) still take `data_.data()` as `Kline*`; that becomes `typed_tensor_.data()` or `buffer_.data()` cast to `Kline*`.

#### 6. Keep Kline-specific API on KlineTensor

- [ ] **Convenience:** `append(uint64_t ts, double o, double h, ...)` remains on KlineTensor; it builds a `Kline` and calls `append(Kline)` (or buffer.append_raw(&k)).
- [ ] **Indicators:** sma, ema, rsi, atr, bollinger_bands stay on KlineTensor; they call `ta::calculate_*` with `data()` (Kline*). No change to ta API; only the source of `data()` changes (from vector to Buffer/TypedTensor).
- **Files:** `kline.hpp`, `kline.cpp`, `indicators.hpp` (unchanged; still take `Kline*`).
- **Note:** DLPack export/import stays on TypedTensor or KlineTensor; Python bindings continue to expose KlineTensor as today.

---

### Phase D: Bindings, docs, and extensibility

#### 7. Bindings and optional exposure of Buffer / TypedTensor

- [x] **Primary:** Keep exposing `KlineTensor` in Python as the main type (same methods: append, extend, sma, to_numpy, from_numpy, __dlpack__, etc.). Implementation in C++ is refactored; Python API unchanged.
- [ ] **Optional:** Expose `Buffer` or `TypedTensor` for advanced users (e.g. custom row types from Python via buffer protocol or a generic “tensor from buffer”). Can be a follow-up.
- **Files:** `bindings.cpp` — update only if constructor or internal type changes; ideally no Python API change.
- **Note:** If KlineTensor is a thin wrapper over TypedTensor<Kline>, bindings might hold a `KlineTensor` that contains a `TypedTensor<Kline>`; no need to expose TypedTensor in Python unless you want genericity there.

#### 8. Docs and example for new row types

- [ ] **Doc:** Add a short section in README or USAGE (or new doc) explaining: (1) Buffer = generic row storage, (2) TypedTensor<Row> = typed view + DLPack, (3) KlineTensor = TypedTensor<Kline> + kline API. How to add a new row type: define a struct (e.g. `Tick`), instantiate `TypedTensor<Tick>`, implement append/extend/indicators as needed.
- [ ] **Example (optional):** A minimal C++ example or snippet that defines a small row struct and builds a TypedTensor over it (no Python).
- **Files:** `docs/USAGE.md` or `docs/LIBRARY_OPTIMIZATIONS.md` (this file), optionally `example.cpp` or a “Adding a new row type” section in README.

---

## Where we are (quick reference)

- **Phases A–C and binding (7) done:** Buffer (`buffer.hpp`), TypedTensor<Row> (`tensor.hpp`), KlineTensor refactored to use TypedTensor<Kline>; Python bindings unchanged; all 17 tests pass.
- **Remaining:** Item 8 — add a short doc/example for adding a new row type (e.g. Tick) and building a TypedTensor from it.
- **Files added:** `buffer.hpp`, `tensor.hpp`. Kline lives in `kline.hpp` with `RowTraits<Kline>`; `KlineTensor` holds `TypedTensor<Kline>` and delegates.

---

## Naming and file layout (current)

| Concept | Name | File(s) |
|--------|------|--------|
| Generic row storage | `Buffer` | `buffer.hpp` |
| Typed view over buffer | `TypedTensor<Row>` | `tensor.hpp` |
| Row traits (DLPack cols/stride) | `RowTraits<Row>` | `tensor.hpp` (default), `kline.hpp` (specialization for Kline) |
| Kline row struct | `Kline` | `kline.hpp` |
| Kline-domain tensor | `KlineTensor` | `kline.hpp`, `kline.cpp` (delegates to TypedTensor<Kline>) |

---

## Dependencies

- **LIBRARY_OPTIMIZATIONS** (this plan) does not block **MEMORY_OPTIMIZATIONS**; you can do trim_to_fit, indicator buffers, etc. on the current design first, then refactor to Buffer/TypedTensor and re-apply if needed.
- After this refactor, memory optimizations (e.g. trim_to_fit, write-into-user-buffer) can be implemented on `Buffer` and/or `TypedTensor` so they benefit all row types.

---

## Adding a new row type (C++)

To add a new row type (e.g. `Tick`, `Bar`) and build a tensor from it:

1. **Define the struct** (e.g. in `tick.hpp`) with fixed layout; use `#pragma pack(push, 1)` if you want no padding.
2. **Specialize `RowTraits<YourRow>`** (in the same header or in `tensor.hpp`): set `dlpack_cols` and `dlpack_stride_col` to match how DLPack will view the row (number of “columns” and stride per column in bytes).
3. **Use `TypedTensor<YourRow>`** directly: `TypedTensor<Tick> tt(0); tt.append(tick); tt.reserve(1000);` etc. You get `data()`, `size()`, `reserve()`, `append()`, `ToDLPack()`, `FromDLPack()` for free.
4. **Optional:** Wrap in a domain class (e.g. `TickTensor`) that holds `TypedTensor<Tick>` and adds domain-specific methods (e.g. indicators, convenience `append(...)` with many args), same pattern as `KlineTensor`.
