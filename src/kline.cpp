// kline.cpp — KlineTensor indicator implementations (delegate storage to TypedTensor<Kline>)
#include "kline.hpp"
#include "indicators.hpp"
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

std::vector<double> KlineTensor::sma(size_t period) const {
    if (period == 0 || period > tensor_.size()) {
        throw std::invalid_argument("Invalid period for SMA");
    }
    const size_t n = tensor_.size();
    const Kline* kdata = tensor_.data();
    if (n >= 1024) {
        std::vector<double> closes(n);
#if defined(__AVX2__)
        const double* base = reinterpret_cast<const double*>(static_cast<const void*>(kdata));
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const int64_t i0 = static_cast<int64_t>(1 + 10 * i);
            __m256i vidx = _mm256_set_epi64x(i0 + 30, i0 + 20, i0 + 10, i0);
            __m256d c = _mm256_i64gather_pd(base, vidx, 1);
            _mm256_storeu_pd(closes.data() + i, c);
        }
        for (; i < n; ++i) closes[i] = kdata[i].close;
#else
        for (size_t i = 0; i < n; ++i) closes[i] = kdata[i].close;
#endif
        return ta::calculate_sma(closes.data(), n, period);
    }
    return ta::calculate_sma(kdata, n, period);
}

std::vector<double> KlineTensor::ema(double alpha) const {
    return ta::calculate_ema(tensor_.data(), tensor_.size(), alpha);
}

std::vector<double> KlineTensor::rsi(size_t period) const {
    return ta::calculate_rsi(tensor_.data(), tensor_.size(), period);
}

std::vector<double> KlineTensor::atr(size_t period) const {
    return ta::calculate_atr(tensor_.data(), tensor_.size(), period);
}

std::vector<double> KlineTensor::bollinger_bands(size_t period, double std_dev) const {
    if (period == 0 || period > tensor_.size()) {
        throw std::invalid_argument("Invalid period for Bollinger Bands");
    }
    return ta::calculate_bollinger_bands(tensor_.data(), tensor_.size(), period, std_dev);
}
