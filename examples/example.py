# example.py
import numpy as np
import pykline
import torch

# Create kline tensor
kt = pykline.KlineTensor()

# Append data (fast, in C++)
kt.append(1672531200000, 100.0, 105.0, 99.0, 102.0, 1000.0, 102000.0, 150, 600.0, 61200.0)
kt.append(1672534800000, 102.0, 108.0, 101.0, 106.0, 1200.0, 127200.0, 180, 700.0, 74200.0)
kt.append(1672538400000, 107.5, 113.0, 106.0, 111.0, 1700.0, 187000.0, 210, 950.0, 102100.0)
kt.append(1672542000000, 111.0, 115.0, 110.0, 114.0, 2000.0, 223000.0, 250, 1300.0, 142200.0)
kt.append(1672545600000, 114.0, 118.0, 113.0, 117.0, 2500.0, 285000.0, 300, 1600.0, 187100.0)

# Technical indicators
sma = kt.sma(2)  # Fast C++ implementation
print(f"SMA(2): {sma}")

# Convert to PyTorch via DLPack (zero-copy!)
torch_tensor = torch.from_dlpack(kt)
print(f"PyTorch tensor shape: {torch_tensor.shape}")
print(f"PyTorch dtype: {torch_tensor.dtype}")

# Convert to NumPy (zero-copy)
np_array = kt.to_numpy()
print(f"NumPy array shape: {np_array.shape}")
print(f"NumPy dtype: {np_array.dtype}")

# From NumPy back to KlineTensor
kt2 = pykline.KlineTensor.from_numpy(np_array)

# Access individual klines
kline = kt[0]
print(f"First kline: O={kline.open}, H={kline.high}, L={kline.low}, C={kline.close}")
print(f"Is bullish: {kline.is_bullish()}")
print(f"Body size: {kline.body()}")

# Bulk operations: use same dtype as to_numpy() for structured array
kline_dtype = kt.to_numpy().dtype
klines_data = np.array([
    (1672538400000, 106.0, 110.0, 105.0, 108.0, 1500.0, 162000.0, 200, 900.0, 97200.0, 0),
    (1672542000000, 108.0, 112.0, 107.0, 110.0, 1800.0, 198000.0, 220, 1100.0, 121000.0, 0)
], dtype=kline_dtype)

# Create from numpy structured array
kt3 = pykline.KlineTensor.from_numpy(klines_data)

# Memory efficient - no copies
print(f"Memory size: {kt3.size() * pykline.KLINE_SIZE} bytes")