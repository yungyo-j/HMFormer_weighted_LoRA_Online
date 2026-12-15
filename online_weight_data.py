"""Strict, chronological online dataset for channel-independent HMformer.

The original uploaded data_loader.py always used static offline splits. This module
is additive: offline pretraining data_loader.py/data_factory.py are not overwritten.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


class TargetData:
    def __init__(self, filename, target='OT', scaler_end=None, data_kind='custom'):
        path = Path(filename).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Target CSV not found: {path}')
        df = pd.read_csv(path)
        if 'date' not in df.columns:
            raise ValueError(f"Missing date column in {path}")
        if data_kind in ('ett_h', 'ett_m'):
            columns = [c for c in df.columns if c != 'date']
        elif data_kind == 'custom':
            if target == '__last__':
                candidates = [c for c in df.columns if c != 'date']
                if not candidates:
                    raise ValueError(f'No feature columns in {path}')
                target = candidates[-1]
            if target not in df.columns:
                raise ValueError(f"Target column {target!r} missing in {path}; use '__last__' for ECL/Traffic")
            columns = [c for c in df.columns if c not in ('date', target)] + [target]
        else:
            raise ValueError(f'Unsupported data_kind: {data_kind}')
        if not columns:
            raise ValueError('No numeric data columns in target CSV')
        date = pd.to_datetime(df['date'], errors='raise')
        if date.isna().any() or not date.is_monotonic_increasing or date.duplicated().any():
            raise ValueError('Target timestamps must be unique and chronological')
        raw = df[columns].to_numpy(dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError('Target data has NaN / Inf; handle these before online evaluation')
        if scaler_end is None:
            scaler_end = (12 * 30 * 24 if data_kind == 'ett_h' else
                          12 * 30 * 24 * 4 if data_kind == 'ett_m' else int(len(df) * 0.7))
        if not (1 <= scaler_end <= len(df)):
            raise ValueError(f'Invalid scaler_end={scaler_end}, n={len(df)}')
        self.scaler_end = scaler_end
        self.scaler = StandardScaler().fit(raw[:scaler_end])
        self.data = np.ascontiguousarray(self.scaler.transform(raw), dtype=np.float32)
        self.date = date
        self.columns = columns
        self.path = path

    @property
    def n_rows(self):
        return len(self.data)

    @property
    def n_channels(self):
        return self.data.shape[1]


class ChannelWindowDataset(Dataset):
    """Each item is one variable and one window, identical to the existing loader.

    `left:right` includes all input and prediction values; all targets must be
    within the given interval. For evaluation use [test_start-seq_len:test_end).
    """
    def __init__(self, target, left, right, seq_len, pred_len):
        self.array = target.data
        self.left = int(left)
        self.right = int(right)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.n_channels = target.n_channels
        self.origins = self.right - self.left - self.seq_len - self.pred_len + 1
        if self.left < 0 or self.right > target.n_rows or self.origins <= 0:
            raise ValueError(f'Invalid window [{left}:{right}] for n={target.n_rows}; '
                             f'requires seq_len={seq_len} + pred_len={pred_len} observations')

    def __len__(self):
        return self.origins * self.n_channels

    def __getitem__(self, ix):
        channel = ix // self.origins
        start = self.left + (ix % self.origins)
        end = start + self.seq_len
        # HMformer_v3_weight.forward uses input only; label is actual future.
        x = self.array[start:end, channel:channel+1]
        y = self.array[end:end+self.pred_len, channel:channel+1]
        return x, y


def default_first_test_start(kind, n_rows):
    if kind == 'ett_h':
        return (12 + 4) * 30 * 24
    if kind == 'ett_m':
        return (12 + 4) * 30 * 24 * 4
    if kind == 'custom':
        return n_rows - int(n_rows * 0.2)
    raise ValueError(kind)
