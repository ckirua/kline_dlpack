# python_kline.py
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
import time
from functools import lru_cache

@dataclass
class PythonKline:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    trade_count: int
    taker_buy_volume: float
    taker_buy_quote: float
    
    @property
    def body(self) -> float:
        return abs(self.close - self.open)
    
    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

class PythonKlineArray:
    def __init__(self, capacity: int = 1000):
        self._timestamps = np.zeros(capacity, dtype=np.uint64)
        self._opens = np.zeros(capacity, dtype=np.float64)
        self._highs = np.zeros(capacity, dtype=np.float64)
        self._lows = np.zeros(capacity, dtype=np.float64)
        self._closes = np.zeros(capacity, dtype=np.float64)
        self._volumes = np.zeros(capacity, dtype=np.float64)
        self._quote_volumes = np.zeros(capacity, dtype=np.float64)
        self._trade_counts = np.zeros(capacity, dtype=np.uint32)
        self._taker_buy_volumes = np.zeros(capacity, dtype=np.float64)
        self._taker_buy_quotes = np.zeros(capacity, dtype=np.float64)
        self._size = 0
        self._capacity = capacity
    
    def append(self, timestamp: int, open: float, high: float, low: float, close: float,
               volume: float, quote_volume: float, trade_count: int,
               taker_buy_volume: float, taker_buy_quote: float):
        if self._size >= self._capacity:
            self._resize(self._capacity * 2)
        
        idx = self._size
        self._timestamps[idx] = timestamp
        self._opens[idx] = open
        self._highs[idx] = high
        self._lows[idx] = low
        self._closes[idx] = close
        self._volumes[idx] = volume
        self._quote_volumes[idx] = quote_volume
        self._trade_counts[idx] = trade_count
        self._taker_buy_volumes[idx] = taker_buy_volume
        self._taker_buy_quotes[idx] = taker_buy_quote
        
        self._size += 1
    
    def _resize(self, new_capacity: int):
        self._timestamps = np.resize(self._timestamps, new_capacity)
        self._opens = np.resize(self._opens, new_capacity)
        self._highs = np.resize(self._highs, new_capacity)
        self._lows = np.resize(self._lows, new_capacity)
        self._closes = np.resize(self._closes, new_capacity)
        self._volumes = np.resize(self._volumes, new_capacity)
        self._quote_volumes = np.resize(self._quote_volumes, new_capacity)
        self._trade_counts = np.resize(self._trade_counts, new_capacity)
        self._taker_buy_volumes = np.resize(self._taker_buy_volumes, new_capacity)
        self._taker_buy_quotes = np.resize(self._taker_buy_quotes, new_capacity)
        self._capacity = new_capacity
    
    def sma(self, period: int) -> np.ndarray:
        if period <= 0 or period > self._size:
            raise ValueError("Invalid period")
        
        result = np.zeros(self._size - period + 1, dtype=np.float64)
        
        for i in range(self._size - period + 1):
            window_sum = np.sum(self._closes[i:i+period])
            result[i] = window_sum / period
        
        return result
    
    def atr(self, period: int) -> np.ndarray:
        if period <= 0 or period > self._size:
            raise ValueError("Invalid period")
        
        tr = np.zeros(self._size, dtype=np.float64)
        
        for i in range(self._size):
            if i == 0:
                tr[i] = self._highs[i] - self._lows[i]
            else:
                val1 = self._highs[i] - self._lows[i]
                val2 = abs(self._highs[i] - self._closes[i-1])
                val3 = abs(self._lows[i] - self._closes[i-1])
                tr[i] = max(val1, val2, val3)
        
        atr = np.zeros(self._size - period + 1, dtype=np.float64)
        
        # Initial window
        window_sum = np.sum(tr[:period])
        atr[0] = window_sum / period
        
        # Sliding window
        for i in range(1, self._size - period + 1):
            window_sum = window_sum - tr[i-1] + tr[i+period-1]
            atr[i] = window_sum / period
        
        return atr
    
    def ema(self, alpha: float) -> np.ndarray:
        if self._size == 0:
            return np.array([], dtype=np.float64)
        result = np.zeros(self._size, dtype=np.float64)
        result[0] = self._closes[0]
        for i in range(1, self._size):
            result[i] = alpha * self._closes[i] + (1.0 - alpha) * result[i - 1]
        return result
    
    def rsi(self, period: int) -> np.ndarray:
        if period <= 0 or self._size <= period:
            return np.array([], dtype=np.float64)
        result = np.zeros(self._size - period, dtype=np.float64)
        for i in range(period, self._size):
            gain = 0.0
            loss = 0.0
            for j in range(1, period + 1):
                change = self._closes[i - j + 1] - self._closes[i - j]
                if change > 0:
                    gain += change
                else:
                    loss -= change
            avg_gain = gain / period
            avg_loss = loss / period
            if avg_loss < 1e-10:
                result[i - period] = 100.0
            else:
                rs = avg_gain / avg_loss
                result[i - period] = 100.0 - (100.0 / (1.0 + rs))
        return result
    
    def get(self, index: int) -> PythonKline:
        return PythonKline(
            timestamp=int(self._timestamps[index]),
            open=float(self._opens[index]),
            high=float(self._highs[index]),
            low=float(self._lows[index]),
            close=float(self._closes[index]),
            volume=float(self._volumes[index]),
            quote_volume=float(self._quote_volumes[index]),
            trade_count=int(self._trade_counts[index]),
            taker_buy_volume=float(self._taker_buy_volumes[index]),
            taker_buy_quote=float(self._taker_buy_quotes[index])
        )
    
    @property
    def size(self) -> int:
        return self._size

# Optimized NumPy version for comparison
class NumpyKlineArray:
    def __init__(self, capacity: int = 1000):
        self.dtype = np.dtype([
            ('timestamp', 'uint64'),
            ('open', 'float64'),
            ('high', 'float64'),
            ('low', 'float64'),
            ('close', 'float64'),
            ('volume', 'float64'),
            ('quote_volume', 'float64'),
            ('trade_count', 'uint32'),
            ('taker_buy_volume', 'float64'),
            ('taker_buy_quote', 'float64')
        ])
        self._data = np.zeros(capacity, dtype=self.dtype)
        self._size = 0
    
    def append(self, **kwargs):
        if self._size >= len(self._data):
            self._data = np.resize(self._data, len(self._data) * 2)
        
        for key, value in kwargs.items():
            self._data[key][self._size] = value
        
        self._size += 1
    
    def sma(self, period: int) -> np.ndarray:
        closes = self._data['close'][:self._size]
        cumsum = np.cumsum(np.insert(closes, 0, 0))
        return (cumsum[period:] - cumsum[:-period]) / period
    
    def atr(self, period: int) -> np.ndarray:
        highs = self._data['high'][:self._size]
        lows = self._data['low'][:self._size]
        closes = self._data['close'][:self._size]
        
        tr = np.zeros(self._size)
        tr[0] = highs[0] - lows[0]
        
        prev_closes = closes[:-1]
        tr[1:] = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(
                np.abs(highs[1:] - prev_closes),
                np.abs(lows[1:] - prev_closes)
            )
        )
        
        cumsum = np.cumsum(np.insert(tr, 0, 0))
        return (cumsum[period:] - cumsum[:-period]) / period
    
    def ema(self, alpha: float) -> np.ndarray:
        closes = self._data['close'][:self._size]
        if len(closes) == 0:
            return np.array([], dtype=np.float64)
        result = np.empty_like(closes)
        result[0] = closes[0]
        for i in range(1, len(closes)):
            result[i] = alpha * closes[i] + (1.0 - alpha) * result[i - 1]
        return result
    
    def rsi(self, period: int) -> np.ndarray:
        closes = self._data['close'][:self._size]
        if period <= 0 or len(closes) <= period:
            return np.array([], dtype=np.float64)
        changes = np.diff(closes)
        gains = np.where(changes > 0, changes, 0.0)
        losses = np.where(changes < 0, -changes, 0.0)
        out_len = len(closes) - period
        result = np.zeros(out_len, dtype=np.float64)
        for i in range(out_len):
            avg_gain = np.mean(gains[i : i + period])
            avg_loss = np.mean(losses[i : i + period])
            if avg_loss < 1e-10:
                result[i] = 100.0
            else:
                rs = avg_gain / avg_loss
                result[i] = 100.0 - (100.0 / (1.0 + rs))
        return result