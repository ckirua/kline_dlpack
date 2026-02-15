// indicators.cpp — technical analysis implementations
#include "indicators.hpp"
#include <cmath>
#include <type_traits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX2__)
// SIMD sliding-window SMA: 4x unroll + AVX for initial sum
static std::vector<double> sma_simd_avx2(const double* data, size_t n, size_t period) {
    const size_t out_len = n - period + 1;
    std::vector<double> result(out_len);
    const double inv_period = 1.0 / period;

    __m256d sum_vec = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= period; i += 4) {
        sum_vec = _mm256_add_pd(sum_vec, _mm256_loadu_pd(data + i));
    }
    double sum = 0.0;
    for (size_t j = i; j < period; ++j) sum += data[j];
    alignas(32) double sum_arr[4];
    _mm256_store_pd(sum_arr, sum_vec);
    sum += sum_arr[0] + sum_arr[1] + sum_arr[2] + sum_arr[3];
    result[0] = sum * inv_period;

    const size_t main_end = (out_len - 1) & ~size_t(3);
    size_t idx = 1;
    for (; idx + 3 <= main_end; idx += 4) {
        sum = sum - data[idx - 1] + data[idx + period - 1];
        result[idx] = sum * inv_period;
        sum = sum - data[idx] + data[idx + period];
        result[idx + 1] = sum * inv_period;
        sum = sum - data[idx + 1] + data[idx + period + 1];
        result[idx + 2] = sum * inv_period;
        sum = sum - data[idx + 2] + data[idx + period + 2];
        result[idx + 3] = sum * inv_period;
    }
    for (; idx < out_len; ++idx) {
        sum = sum - data[idx - 1] + data[idx + period - 1];
        result[idx] = sum * inv_period;
    }
    return result;
}
#endif

template<typename T>
static std::vector<double> sma_impl(const T* data, size_t n, size_t period) {
    if (period == 0 || period > n) return {};
    const size_t out_len = n - period + 1;
    std::vector<double> result(out_len);
    double sum = 0.0;
    for (size_t i = 0; i < period; ++i) {
        if constexpr (std::is_same_v<T, double>) sum += data[i];
        else sum += data[i].close;
    }
    result[0] = sum / period;
    for (size_t i = 1; i < out_len; ++i) {
        if constexpr (std::is_same_v<T, double>) {
            sum = sum - data[i - 1] + data[i + period - 1];
        } else {
            sum = sum - data[i - 1].close + data[i + period - 1].close;
        }
        result[i] = sum / period;
    }
    return result;
}

std::vector<double> ta::calculate_sma(const double* data, size_t n, size_t period) {
    if (period == 0 || period > n) return {};
#if defined(__AVX2__)
    if (n >= 256) return sma_simd_avx2(data, n, period);
#endif
    return sma_impl<double>(data, n, period);
}

std::vector<double> ta::calculate_sma(const Kline* klines, size_t n, size_t period) {
    return sma_impl<Kline>(klines, n, period);
}

std::vector<double> ta::calculate_ema(const double* data, size_t n, double alpha) {
    if (n == 0) return {};
    std::vector<double> result(n);
    result[0] = data[0];
    for (size_t i = 1; i < n; ++i) {
        result[i] = alpha * data[i] + (1.0 - alpha) * result[i - 1];
    }
    return result;
}

std::vector<double> ta::calculate_ema(const Kline* klines, size_t n, double alpha) {
    if (n == 0) return {};
    std::vector<double> result(n);
    result[0] = klines[0].close;
    for (size_t i = 1; i < n; ++i) {
        result[i] = alpha * klines[i].close + (1.0 - alpha) * result[i - 1];
    }
    return result;
}

std::vector<double> ta::calculate_rsi(const double* data, size_t n, size_t period) {
    if (period == 0 || n <= period) return {};
    std::vector<double> result(n - period);
    for (size_t i = period; i < n; ++i) {
        double gain = 0.0, loss = 0.0;
        for (size_t j = 1; j <= period; ++j) {
            double change = data[i - j + 1] - data[i - j];
            if (change > 0) gain += change;
            else loss -= change;
        }
        double avg_gain = gain / period;
        double avg_loss = loss / period;
        if (avg_loss < 1e-10) {
            result[i - period] = 100.0;
        } else {
            double rs = avg_gain / avg_loss;
            result[i - period] = 100.0 - (100.0 / (1.0 + rs));
        }
    }
    return result;
}

std::vector<double> ta::calculate_rsi(const Kline* klines, size_t n, size_t period) {
    if (period == 0 || n <= period) return {};
    std::vector<double> result(n - period);
    for (size_t i = period; i < n; ++i) {
        double gain = 0.0, loss = 0.0;
        for (size_t j = 1; j <= period; ++j) {
            double change = klines[i - j + 1].close - klines[i - j].close;
            if (change > 0) gain += change;
            else loss -= change;
        }
        double avg_gain = gain / period;
        double avg_loss = loss / period;
        if (avg_loss < 1e-10) {
            result[i - period] = 100.0;
        } else {
            double rs = avg_gain / avg_loss;
            result[i - period] = 100.0 - (100.0 / (1.0 + rs));
        }
    }
    return result;
}

static inline double tr_one(const Kline* k, const Kline* prev) {
    double hl = k->high - k->low;
    if (prev == nullptr) return hl;
    double hc = std::abs(k->high - prev->close);
    double lc = std::abs(k->low - prev->close);
    return (hc > hl) ? (hc > lc ? hc : lc) : (lc > hl ? lc : hl);
}

std::vector<double> ta::calculate_atr(const Kline* klines, size_t n, size_t period) {
    if (period == 0 || n == 0) return {};
    size_t out_len = n - period + 1;
    std::vector<double> result(out_len);
    std::vector<double> tr_buf(period);
    double sum = 0.0;
    for (size_t j = 0; j < period; ++j) {
        double tr = tr_one(&klines[j], j > 0 ? &klines[j - 1] : nullptr);
        tr_buf[j] = tr;
        sum += tr;
    }
    result[0] = sum / period;
    for (size_t i = period; i < n; ++i) {
        double tr = tr_one(&klines[i], &klines[i - 1]);
        size_t idx = (i - period) % period;
        sum = sum - tr_buf[idx] + tr;
        tr_buf[idx] = tr;
        result[i - period + 1] = sum / period;
    }
    return result;
}

std::vector<double> ta::calculate_bollinger_bands(const Kline* klines, size_t n, size_t period, double std_dev) {
    if (period == 0 || period > n) return {};
    const size_t out_len = n - period + 1;
    std::vector<double> result(out_len * 3);
    double sum = 0.0, sum_sq = 0.0;
    for (size_t j = 0; j < period; ++j) {
        double c = klines[j].close;
        sum += c;
        sum_sq += c * c;
    }
    double mean = sum / period;
    double variance = (period > 1) ? (sum_sq / period - mean * mean) : 0.0;
    if (variance < 0.0) variance = 0.0;
    double std = std::sqrt(variance);
    result[0] = mean - std_dev * std;
    result[1] = mean;
    result[2] = mean + std_dev * std;
    for (size_t i = 1; i < out_len; ++i) {
        double out_val = klines[i - 1].close;
        double in_val = klines[i + period - 1].close;
        sum = sum - out_val + in_val;
        sum_sq = sum_sq - out_val * out_val + in_val * in_val;
        mean = sum / period;
        variance = (period > 1) ? (sum_sq / period - mean * mean) : 0.0;
        if (variance < 0.0) variance = 0.0;
        std = std::sqrt(variance);
        result[i * 3 + 0] = mean - std_dev * std;
        result[i * 3 + 1] = mean;
        result[i * 3 + 2] = mean + std_dev * std;
    }
    return result;
}

std::vector<double> ta::calculate_macd(const double* data, size_t n,
                                      size_t fast_period, size_t slow_period, size_t signal_period) {
    if (n == 0 || fast_period == 0 || slow_period == 0 || fast_period >= slow_period) return {};
    double fast_alpha = 2.0 / (fast_period + 1);
    double slow_alpha = 2.0 / (slow_period + 1);
    std::vector<double> ema_fast = ta::calculate_ema(data, n, fast_alpha);
    std::vector<double> ema_slow = ta::calculate_ema(data, n, slow_alpha);
    size_t len = n;
    std::vector<double> macd_line(len);
    for (size_t i = 0; i < len; ++i) {
        macd_line[i] = ema_fast[i] - ema_slow[i];
    }
    std::vector<double> signal_line = ta::calculate_ema(macd_line.data(), len, 2.0 / (signal_period + 1));
    std::vector<double> result(len * 3);
    for (size_t i = 0; i < len; ++i) {
        result[i * 3 + 0] = macd_line[i];
        result[i * 3 + 1] = signal_line[i];
        result[i * 3 + 2] = macd_line[i] - signal_line[i];
    }
    return result;
}
