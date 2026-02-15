// bindings.cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/complex.h>
#include <pybind11/chrono.h>
#include <cstring>
#include "kline.hpp"
#include "indicators.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

// Reusable dtype for to_numpy (avoid building lists every call)
static py::dtype kline_dtype() {
    py::list names, formats, offsets;
    names.append("timestamp"); formats.append("u8"); offsets.append(0);
    names.append("open");      formats.append("f8"); offsets.append(8);
    names.append("high");      formats.append("f8"); offsets.append(16);
    names.append("low");       formats.append("f8"); offsets.append(24);
    names.append("close");     formats.append("f8"); offsets.append(32);
    names.append("volume");    formats.append("f8"); offsets.append(40);
    names.append("quote_volume"); formats.append("f8"); offsets.append(48);
    names.append("trade_count");   formats.append("u4"); offsets.append(56);
    names.append("taker_buy_volume"); formats.append("f8"); offsets.append(60);
    names.append("taker_buy_quote");  formats.append("f8"); offsets.append(68);
    names.append("_reserved"); formats.append("u4"); offsets.append(76);
    return py::dtype(std::move(names), std::move(formats), std::move(offsets), sizeof(Kline));
}

// DLPack capsule utilities
void capsule_deleter(PyObject* obj) {
    if (PyCapsule_IsValid(obj, "dltensor")) {
        DLManagedTensor* dlmt = static_cast<DLManagedTensor*>(
            PyCapsule_GetPointer(obj, "dltensor"));
        if (dlmt && dlmt->deleter) {
            dlmt->deleter(dlmt);
        }
    }
}

PYBIND11_MODULE(pykline, m) {
    m.doc() = "High-performance kline/candlestick data structure with DLPack support";
    
    // Expose Kline struct
    py::class_<Kline>(m, "Kline")
        .def(py::init<>())
        .def(py::init<uint64_t, double, double, double, double,
                      double, double, uint32_t, double, double>(),
             "timestamp"_a, "open"_a, "high"_a, "low"_a, "close"_a,
             "volume"_a, "quote_volume"_a, "trade_count"_a,
             "taker_buy_volume"_a, "taker_buy_quote"_a)
        .def_readwrite("timestamp", &Kline::timestamp)
        .def_readwrite("open", &Kline::open)
        .def_readwrite("high", &Kline::high)
        .def_readwrite("low", &Kline::low)
        .def_readwrite("close", &Kline::close)
        .def_readwrite("volume", &Kline::volume)
        .def_readwrite("quote_volume", &Kline::quote_volume)
        .def_readwrite("trade_count", &Kline::trade_count)
        .def_readwrite("taker_buy_volume", &Kline::taker_buy_volume)
        .def_readwrite("taker_buy_quote", &Kline::taker_buy_quote)
        .def("body", &Kline::body)
        .def("upper_shadow", &Kline::upper_shadow)
        .def("lower_shadow", &Kline::lower_shadow)
        .def("is_bullish", &Kline::is_bullish)
        .def("is_bearish", &Kline::is_bearish)
        .def("typical_price", &Kline::typical_price)
        .def("__repr__", [](const Kline& k) {
            return py::str("Kline(timestamp={}, O={:.6f}, H={:.6f}, L={:.6f}, C={:.6f}, V={:.6f})")
                .format(k.timestamp, k.open, k.high, k.low, k.close, k.volume);
        });
    
    // Main KlineTensor class
    py::class_<KlineTensor>(m, "KlineTensor", py::buffer_protocol())
        .def(py::init<size_t>(), "initial_capacity"_a = 0)
        
        // Core operations — append(kline), append(ts,o,h,l,c,...), append(buf) for 1 conversion per row at scale
        .def("append", py::overload_cast<const Kline&>(&KlineTensor::append),
             "kline"_a, "Append a Kline (one conversion, fast for single rows)")
        .def("append", py::overload_cast<uint64_t, double, double, double, double,
                                      double, double, uint32_t, double, double>(&KlineTensor::append),
             "timestamp"_a.noconvert(), "open"_a.noconvert(), "high"_a.noconvert(), "low"_a.noconvert(), "close"_a.noconvert(),
             "volume"_a.noconvert(), "quote_volume"_a.noconvert(), "trade_count"_a.noconvert(),
             "taker_buy_volume"_a.noconvert(), "taker_buy_quote"_a.noconvert(),
             py::call_guard<py::gil_scoped_release>(),
             "Append a new kline by fields")
        .def("append", [](KlineTensor& self, py::buffer buf) {
            py::buffer_info info = buf.request();
            if (info.ndim != 1)
                throw py::value_error("append(buf): buf must be 1D");
            size_t nbytes = static_cast<size_t>(info.size) * static_cast<size_t>(info.itemsize);
            if (nbytes < sizeof(Kline))
                throw py::value_error("append(buf): buf must be at least 80 bytes (one Kline)");
            self.append_raw(info.ptr);
        }, "buf"_a,
           "Append one kline from an 80-byte buffer (same layout as Kline). One conversion per row; use row.tobytes() or bytes.")
        
        .def("extend", &KlineTensor::extend,
             "other"_a, "Extend with another KlineTensor")
        
        .def("clear", &KlineTensor::clear,
             "Clear all data")
        
        .def("reserve", &KlineTensor::reserve,
             "capacity"_a, "Pre-allocate memory")
        
        .def("trim_to_fit", &KlineTensor::trim_to_fit,
             "Release excess capacity (e.g. after bulk load); may reallocate.")
        
        .def("resize", &KlineTensor::resize,
             "size"_a, "Resize the tensor")
        
        // Accessors
        .def("__len__", &KlineTensor::size)
        .def("size", &KlineTensor::size)
        .def("capacity", &KlineTensor::capacity)
        .def("empty", &KlineTensor::empty)
        
        .def("get", &KlineTensor::get,
             "index"_a, "Get kline at index")
        
        .def("set", &KlineTensor::set,
             "index"_a, "kline"_a, "Set kline at index")
        
        .def("__getitem__", [](const KlineTensor& self, size_t index) {
            if (index >= self.size()) {
                throw py::index_error();
            }
            return self[index];  // return by ref, no copy
        })
        
        .def("__setitem__", [](KlineTensor& self, size_t index, const Kline& kline) {
            self.set(index, kline);
        })
        
        // Technical indicators — return NumPy arrays; optional out= for pre-allocated buffer (no Python-side alloc)
        .def("sma", [](const KlineTensor& self, size_t period, py::object out) -> py::object {
            std::vector<double> result = self.sma(period);
            size_t len = result.size();
            if (out.is_none()) {
                py::array_t<double> arr(static_cast<py::ssize_t>(len));
                std::memcpy(arr.mutable_data(), result.data(), len * sizeof(double));
                return std::move(arr);
            }
            py::array_t<double> out_arr = py::cast<py::array_t<double>>(out);
            if (out_arr.ndim() != 1 || static_cast<size_t>(out_arr.size()) < len) {
                throw py::value_error("sma(period, out=): out must be 1D float64 with size >= n - period + 1");
            }
            std::memcpy(out_arr.mutable_data(), result.data(), len * sizeof(double));
            return out;
        }, "period"_a, "out"_a = py::none(),
           "Simple Moving Average. Returns numpy array; if out is given, writes into it and returns out.")
        
        .def("ema", [](const KlineTensor& self, double alpha, py::object out) -> py::object {
            std::vector<double> result = self.ema(alpha);
            size_t len = result.size();
            if (out.is_none()) {
                py::array_t<double> arr(static_cast<py::ssize_t>(len));
                std::memcpy(arr.mutable_data(), result.data(), len * sizeof(double));
                return std::move(arr);
            }
            py::array_t<double> out_arr = py::cast<py::array_t<double>>(out);
            if (out_arr.ndim() != 1 || static_cast<size_t>(out_arr.size()) < len) {
                throw py::value_error("ema(alpha, out=): out must be 1D float64 with size >= n");
            }
            std::memcpy(out_arr.mutable_data(), result.data(), len * sizeof(double));
            return out;
        }, "alpha"_a, "out"_a = py::none(),
           "Exponential Moving Average. Returns numpy array; if out is given, writes into it and returns out.")
        
        .def("rsi", [](const KlineTensor& self, size_t period, py::object out) -> py::object {
            std::vector<double> result = self.rsi(period);
            size_t len = result.size();
            if (out.is_none()) {
                py::array_t<double> arr(static_cast<py::ssize_t>(len));
                std::memcpy(arr.mutable_data(), result.data(), len * sizeof(double));
                return std::move(arr);
            }
            py::array_t<double> out_arr = py::cast<py::array_t<double>>(out);
            if (out_arr.ndim() != 1 || static_cast<size_t>(out_arr.size()) < len) {
                throw py::value_error("rsi(period, out=): out must be 1D float64 with size >= n - period");
            }
            std::memcpy(out_arr.mutable_data(), result.data(), len * sizeof(double));
            return out;
        }, "period"_a, "out"_a = py::none(),
           "Relative Strength Index. Returns numpy array; if out is given, writes into it and returns out.")
        
        .def("atr", [](const KlineTensor& self, size_t period, py::object out) -> py::object {
            std::vector<double> result = self.atr(period);
            size_t len = result.size();
            if (out.is_none()) {
                py::array_t<double> arr(static_cast<py::ssize_t>(len));
                std::memcpy(arr.mutable_data(), result.data(), len * sizeof(double));
                return std::move(arr);
            }
            py::array_t<double> out_arr = py::cast<py::array_t<double>>(out);
            if (out_arr.ndim() != 1 || static_cast<size_t>(out_arr.size()) < len) {
                throw py::value_error("atr(period, out=): out must be 1D float64 with size >= n - period + 1");
            }
            std::memcpy(out_arr.mutable_data(), result.data(), len * sizeof(double));
            return out;
        }, "period"_a, "out"_a = py::none(),
           "Average True Range. Returns numpy array; if out is given, writes into it and returns out.")
        
        .def("bollinger_bands", &KlineTensor::bollinger_bands,
             "period"_a, "std_dev"_a = 2.0,
             "Bollinger Bands (returns [lower, middle, upper])")
        
        // DLPack protocol: capsule destructor frees holder when capsule is GC'd if not consumed
        .def("__dlpack__", [](KlineTensor& self, py::object stream) {
            DLManagedTensor* dlmt = self.ToDLPack();
            self.release_dlpack();  // Ownership transferred to capsule (or consumer)
            return py::capsule(dlmt, "dltensor", capsule_deleter);
        }, "stream"_a = py::none(), "Export as DLPack tensor")
        
        .def("__dlpack_device__", [](KlineTensor& self) {
            return py::make_tuple(1, 0);  // (CPU, device_id)
        })
        
        // From DLPack (class method)
        .def_static("from_dlpack", [](py::capsule capsule) {
            if (!PyCapsule_IsValid(capsule.ptr(), "dltensor")) {
                throw py::value_error("Invalid DLPack capsule");
            }
            DLManagedTensor* dlmt = static_cast<DLManagedTensor*>(
                PyCapsule_GetPointer(capsule.ptr(), "dltensor"));
            return KlineTensor::FromDLPack(dlmt);
        }, "capsule"_a, "Create from DLPack capsule")
        
        // NumPy interoperability (dtype matches packed Kline layout, 80 bytes)
        .def("to_numpy", [](const KlineTensor& self) {
            return py::array(kline_dtype(), {static_cast<py::ssize_t>(self.size())}, {sizeof(Kline)}, self.data(), py::cast(self));
        }, "Convert to numpy structured array (zero-copy)")
        
        .def_static("from_numpy", [](py::array arr) {
            py::buffer_info buf = arr.request();
            KlineTensor kt;
            if (arr.ndim() == 1) {
                size_t n = static_cast<size_t>(buf.shape[0]);
                size_t itemsize = static_cast<size_t>(buf.itemsize);
                py::ssize_t stride = buf.strides[0];
                if (stride < 0) stride = -stride;
                if (n * itemsize % sizeof(Kline) != 0 || itemsize < sizeof(Kline)) {
                    throw py::value_error("Array size/layout is not compatible with Kline");
                }
                kt.reserve(n);
                kt.resize(n);
                Kline* dst = kt.mutable_data();
                if (dst == nullptr) throw py::value_error("KlineTensor is read-only");
                const char* src = static_cast<const char*>(buf.ptr);
                if (itemsize == sizeof(Kline) && static_cast<size_t>(stride) == sizeof(Kline)) {
                    std::memcpy(dst, src, n * sizeof(Kline));
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        std::memcpy(dst + i, src + static_cast<size_t>(stride) * i, sizeof(Kline));
                    }
                }
            } else if (arr.ndim() == 2) {
                py::ssize_t n = buf.shape[0], cols = buf.shape[1];
                if (cols != 10) {
                    throw py::value_error("2D array must have 10 columns (timestamp, open, high, low, close, volume, quote_volume, trade_count, taker_buy_volume, taker_buy_quote)");
                }
                kt.reserve(static_cast<size_t>(n));
                kt.resize(static_cast<size_t>(n));
                Kline* dst = kt.mutable_data();
                if (dst == nullptr) throw py::value_error("KlineTensor is read-only");
                const double* ptr = reinterpret_cast<const double*>(buf.ptr);
                py::ssize_t stride0 = buf.strides[0] / static_cast<py::ssize_t>(sizeof(double));
                if (stride0 < 0) stride0 = -stride0;
                py::ssize_t stride1 = buf.strides[1] / static_cast<py::ssize_t>(sizeof(double));
                if (stride1 < 0) stride1 = -stride1;
                for (py::ssize_t i = 0; i < n; ++i) {
                    const double* row = ptr + i * stride0;
                    Kline& k = dst[i];
                    k.timestamp = static_cast<uint64_t>(row[0]);
                    k.open = row[1]; k.high = row[2]; k.low = row[3]; k.close = row[4];
                    k.volume = row[5]; k.quote_volume = row[6];
                    k.trade_count = static_cast<uint32_t>(row[7]);
                    k.taker_buy_volume = row[8]; k.taker_buy_quote = row[9];
                }
            } else {
                throw py::value_error("Expected 1D (structured) or 2D (n, 10) array");
            }
            return kt;
        }, "arr"_a, "Create from numpy array")
        
        // Buffer protocol for zero-copy with other Python libraries
        .def_buffer([](KlineTensor& self) -> py::buffer_info {
            return py::buffer_info(
                reinterpret_cast<uint8_t*>(self.mutable_data()),
                std::vector<py::ssize_t>{static_cast<py::ssize_t>(self.size()), static_cast<py::ssize_t>(sizeof(Kline))},
                std::vector<py::ssize_t>{static_cast<py::ssize_t>(sizeof(Kline)), 1},
                false
            );
        })
        
        .def("__repr__", [](const KlineTensor& self) {
            return py::str("<KlineTensor size={}, capacity={}>")
                .format(self.size(), self.capacity());
        });
    
    // Technical analysis functions (double* overload for raw arrays)
    m.def("calculate_sma",
          static_cast<std::vector<double>(*)(const double*, size_t, size_t)>(&ta::calculate_sma),
          "data"_a, "n"_a, "period"_a,
          "Calculate SMA from raw array");
    
    m.def("calculate_ema",
          static_cast<std::vector<double>(*)(const double*, size_t, double)>(&ta::calculate_ema),
          "data"_a, "n"_a, "alpha"_a,
          "Calculate EMA from raw array");
    
    m.def("calculate_macd", &ta::calculate_macd,
          "data"_a, "n"_a, "fast_period"_a = 12, "slow_period"_a = 26, "signal_period"_a = 9,
          "Calculate MACD");
    
    // Constants
    m.attr("__version__") = "1.0.0";
    m.attr("KLINE_SIZE") = py::int_(sizeof(Kline));
}