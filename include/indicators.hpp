// indicators.hpp — technical analysis (ta) declarations
#pragma once
#include <cstddef>
#include <vector>
#include "kline.hpp"

namespace ta {
    std::vector<double> calculate_sma(const double* data, size_t n, size_t period);
    std::vector<double> calculate_sma(const Kline* klines, size_t n, size_t period);
    std::vector<double> calculate_ema(const double* data, size_t n, double alpha);
    std::vector<double> calculate_ema(const Kline* klines, size_t n, double alpha);
    std::vector<double> calculate_rsi(const double* data, size_t n, size_t period);
    std::vector<double> calculate_rsi(const Kline* klines, size_t n, size_t period);
    std::vector<double> calculate_atr(const Kline* klines, size_t n, size_t period);
    std::vector<double> calculate_bollinger_bands(const Kline* klines, size_t n, size_t period, double std_dev);
    std::vector<double> calculate_macd(const double* data, size_t n,
                                       size_t fast_period, size_t slow_period, size_t signal_period);
}
