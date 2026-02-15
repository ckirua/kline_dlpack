// kline.hpp — Kline row struct + KlineTensor (domain API over TypedTensor<Kline>)
#pragma once
#include "tensor.hpp"
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>

// Packed kline structure (80 bytes, cache line friendly)
#pragma pack(push, 1)
struct Kline {
    uint64_t timestamp;        // 8 bytes
    double open;               // 8
    double high;               // 8
    double low;                // 8
    double close;              // 8
    double volume;             // 8
    double quote_volume;       // 8
    uint32_t trade_count;      // 4
    double taker_buy_volume;   // 8
    double taker_buy_quote;    // 8
    uint32_t _reserved;        // 4 (padding to 80 bytes)

    Kline() = default;

    Kline(uint64_t ts, double o, double h, double l, double c,
          double v, double qv, uint32_t tc, double tbv, double tbq)
        : timestamp(ts), open(o), high(h), low(l), close(c),
          volume(v), quote_volume(qv), trade_count(tc),
          taker_buy_volume(tbv), taker_buy_quote(tbq), _reserved(0) {}

    double body() const { return std::abs(close - open); }
    double upper_shadow() const { return high - std::max(open, close); }
    double lower_shadow() const { return std::min(open, close) - low; }
    bool is_bullish() const { return close > open; }
    bool is_bearish() const { return close < open; }
    double typical_price() const { return (high + low + close) / 3.0; }
};
#pragma pack(pop)

static_assert(sizeof(Kline) == 80, "Kline must be 80 bytes for alignment");

template<>
struct RowTraits<Kline> {
    static constexpr int dlpack_cols = 10;
    static constexpr int dlpack_stride_col = static_cast<int>(sizeof(double));
};

// Domain tensor: TypedTensor<Kline> + kline-specific API (append 10-arg, indicators)
class KlineTensor {
public:
    explicit KlineTensor(size_t initial_capacity = 0) : tensor_(initial_capacity) {}

    KlineTensor(const KlineTensor& other) : tensor_(other.tensor_) {}
    KlineTensor(KlineTensor&& other) noexcept : tensor_(std::move(other.tensor_)) {}

    void append(uint64_t timestamp, double open, double high, double low, double close,
                double volume, double quote_volume, uint32_t trade_count,
                double taker_buy_volume, double taker_buy_quote) {
        Kline k(timestamp, open, high, low, close, volume, quote_volume,
                trade_count, taker_buy_volume, taker_buy_quote);
        tensor_.append(k);
    }

    void append(const Kline& k) { tensor_.append(k); }
    void append_raw(const void* buf) { tensor_.append_raw(buf); }

    void extend(const KlineTensor& other) { tensor_.extend(other.tensor_); }
    void clear() { tensor_.clear(); }
    void reserve(size_t capacity) { tensor_.reserve(capacity); }
    void trim_to_fit() { tensor_.trim_to_fit(); }
    void resize(size_t size) { tensor_.resize(size); }

    size_t size() const { return tensor_.size(); }
    size_t capacity() const { return tensor_.capacity(); }
    bool empty() const { return tensor_.empty(); }

    Kline get(size_t index) const { return tensor_.get(index); }
    void set(size_t index, const Kline& kline) { tensor_.set(index, kline); }
    Kline& operator[](size_t index) { return tensor_[index]; }
    const Kline& operator[](size_t index) const { return tensor_[index]; }

    std::vector<double> sma(size_t period) const;
    std::vector<double> ema(double alpha) const;
    std::vector<double> rsi(size_t period) const;
    std::vector<double> atr(size_t period) const;
    std::vector<double> bollinger_bands(size_t period, double std_dev) const;

    DLManagedTensor* ToDLPack() { return tensor_.ToDLPack(); }
    void release_dlpack() { tensor_.release_dlpack(); }
    static KlineTensor FromDLPack(DLManagedTensor* tensor) {
        KlineTensor kt;
        kt.tensor_ = TypedTensor<Kline>::FromDLPack(tensor);
        return kt;
    }

    const Kline* data() const { return tensor_.data(); }
    Kline* mutable_data() { return tensor_.mutable_data(); }

private:
    TypedTensor<Kline> tensor_;
};
