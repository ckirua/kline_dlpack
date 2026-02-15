"""Tests for pykline: from_numpy/to_numpy, indicators (SMA, ATR, EMA, RSI), and out=."""
import pytest
import numpy as np

pytest.importorskip("pykline")
import pykline  # noqa: E402


def _make_kt(n: int = 20):
    """Build a KlineTensor with n rows of deterministic data."""
    kt = pykline.KlineTensor(n)
    np.random.seed(42)
    for i in range(n):
        o = 100.0 + i * 0.5
        h = o + np.random.uniform(0, 2)
        l_ = o - np.random.uniform(0, 2)
        c = o + np.random.uniform(-1, 1)
        kt.append(
            int(1000 + i * 60_000),
            o, h, l_, c,
            1000.0 + i * 10, 100000.0 + i * 100,
            ival(100 + i),
            500.0 + i * 5, 50000.0 + i * 50,
        )
    return kt


def ival(x):
    return int(x)  # for trade_count (uint32)


# --- from_numpy / to_numpy ---


def test_to_numpy_empty():
    kt = pykline.KlineTensor()
    arr = kt.to_numpy()
    assert arr.shape == (0,)
    assert arr.dtype.names is not None


def test_to_numpy_from_numpy_roundtrip():
    kt = _make_kt(10)
    arr = kt.to_numpy()
    assert arr.shape == (10,)
    assert arr.dtype.names is not None
    kt2 = pykline.KlineTensor.from_numpy(arr)
    assert kt2.size() == kt.size()
    for i in range(kt.size()):
        a, b = kt.get(i), kt2.get(i)
        assert a.timestamp == b.timestamp
        assert a.open == b.open and a.high == b.high and a.low == b.low and a.close == b.close


def test_from_numpy_structured():
    dtype = np.dtype([
        ("timestamp", "u8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
        ("volume", "f8"), ("quote_volume", "f8"), ("trade_count", "u4"),
        ("taker_buy_volume", "f8"), ("taker_buy_quote", "f8"), ("_reserved", "u4"),
    ])
    data = np.array(
        [(1000, 1.0, 2.0, 0.5, 1.5, 10.0, 100.0, 5, 4.0, 40.0, 0)],
        dtype=dtype,
    )
    kt = pykline.KlineTensor.from_numpy(data)
    assert kt.size() == 1
    k = kt.get(0)
    assert k.timestamp == 1000 and k.open == 1.0 and k.close == 1.5


def test_from_numpy_2d():
    # 2D float array: rows = klines, cols = ts, o, h, l, c, vol, qvol, tc, tbvol, tbq
    matrix = np.array([[1000.0, 1.0, 2.0, 0.5, 1.5, 10.0, 100.0, 5.0, 4.0, 40.0]], dtype=np.float64)
    kt = pykline.KlineTensor.from_numpy(matrix)
    assert kt.size() == 1
    k = kt.get(0)
    assert k.timestamp == 1000 and k.open == 1.0 and k.close == 1.5


# --- SMA ---


def test_sma_shape_and_first_value():
    kt = _make_kt(20)
    period = 5
    sma = kt.sma(period)
    assert isinstance(sma, np.ndarray)
    assert sma.dtype == np.float64
    expected_len = 20 - period + 1
    assert len(sma) == expected_len
    # First SMA = mean of first 5 closes
    closes = np.array([kt.get(i).close for i in range(period)])
    assert np.isclose(sma[0], np.mean(closes))


def test_sma_out():
    kt = _make_kt(30)
    period = 7
    out = np.empty(30 - period + 1, dtype=np.float64)
    result = kt.sma(period, out=out)
    assert result is out
    expected = kt.sma(period)
    np.testing.assert_allclose(result, expected)


def test_sma_out_too_small_raises():
    kt = _make_kt(20)
    period = 5
    out = np.empty(10, dtype=np.float64)  # too small
    with pytest.raises(ValueError, match="out must be"):
        kt.sma(period, out=out)


# --- ATR ---


def test_atr_shape():
    kt = _make_kt(20)
    period = 7
    atr = kt.atr(period)
    assert isinstance(atr, np.ndarray)
    assert atr.dtype == np.float64
    assert len(atr) == 20 - period + 1


def test_atr_out():
    kt = _make_kt(25)
    period = 10
    out = np.empty(25 - period + 1, dtype=np.float64)
    result = kt.atr(period, out=out)
    assert result is out
    np.testing.assert_allclose(result, kt.atr(period))


# --- EMA ---


def test_ema_shape_and_first_value():
    kt = _make_kt(15)
    alpha = 0.2
    ema = kt.ema(alpha)
    assert isinstance(ema, np.ndarray)
    assert ema.dtype == np.float64
    assert len(ema) == 15
    assert np.isclose(ema[0], kt.get(0).close)


def test_ema_out():
    kt = _make_kt(20)
    out = np.empty(20, dtype=np.float64)
    result = kt.ema(0.1, out=out)
    assert result is out
    np.testing.assert_allclose(result, kt.ema(0.1))


# --- RSI ---


def test_rsi_shape():
    kt = _make_kt(30)
    period = 14
    rsi = kt.rsi(period)
    assert isinstance(rsi, np.ndarray)
    assert rsi.dtype == np.float64
    assert len(rsi) == 30 - period


def test_rsi_values_in_range():
    kt = _make_kt(50)
    rsi = kt.rsi(14)
    assert np.all((rsi >= 0) & (rsi <= 100))


def test_rsi_out():
    kt = _make_kt(25)
    period = 10
    out = np.empty(25 - period, dtype=np.float64)
    result = kt.rsi(period, out=out)
    assert result is out
    np.testing.assert_allclose(result, kt.rsi(period))


# --- Append / size ---


def test_append_and_size():
    kt = pykline.KlineTensor()
    assert kt.size() == 0
    kt.append(1000, 1.0, 2.0, 0.5, 1.5, 10.0, 100.0, 5, 4.0, 40.0)
    assert kt.size() == 1
    assert kt.get(0).close == 1.5


def test_reserve_and_capacity():
    kt = pykline.KlineTensor(0)
    kt.reserve(1000)
    assert kt.capacity() >= 1000
    kt.append(1000, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0.0, 0.0)
    assert kt.size() == 1


def test_trim_to_fit():
    kt = _make_kt(10)
    kt.reserve(1000)
    assert kt.capacity() >= 1000
    kt.trim_to_fit()
    assert kt.capacity() == 10
    assert kt.size() == 10
