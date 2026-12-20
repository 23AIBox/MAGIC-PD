from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


def _to_numpy(data) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def ss_cwt_transform(
    data,
    fs: int = 100,
    freqs: Optional[Sequence[float]] = None,
    wavelet: str = "morlet",
) -> torch.Tensor:

    from ssqueezepy import ssq_cwt

    if freqs is None:
        freqs = np.linspace(1, 30, 256)

    data_np = _to_numpy(data)
    freqs = np.logspace(np.log10(np.min(freqs)), np.log10(np.max(freqs)), num=len(freqs))

    transformed_list = []
    for ch in range(data_np.shape[0]):
        signal = data_np[ch, :]
        Tx, _, _, _ = ssq_cwt(signal, wavelet, fs=fs, scales="log-piecewise", ssq_freqs=freqs)
        transformed_list.append(np.abs(_to_numpy(Tx)))

    transformed_data = np.stack(transformed_list, axis=0)
    return torch.from_numpy(transformed_data).float()


class SSCWT:

    def __init__(self, fs: int = 100, freqs: Optional[Sequence[float]] = None, wavelet: str = "morlet"):
        self.fs = fs
        self.freqs = freqs if freqs is not None else np.linspace(1, 30, 256)
        self.wavelet = wavelet

    def __call__(self, data, normalize: bool = True) -> torch.Tensor:
        cwt = ss_cwt_transform(data, fs=self.fs, freqs=self.freqs, wavelet=self.wavelet)
        if normalize:
            cwt = normalize_2d(cwt)
        return cwt


def normalize_2d(data: torch.Tensor) -> torch.Tensor:
    data = torch.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
    mean = data.mean(dim=(1, 2), keepdim=True)
    std = data.std(dim=(1, 2), keepdim=True)
    return (data - mean) / (std + 1e-8)


class GaitRepresentation:

    def __init__(
        self,
        fs: int = 40,
        win_length: int = 224,
        overlap: float = 0.75,
        freqs: Optional[Sequence[float]] = None,
    ):
        self.fs = fs
        self.win_length = win_length
        self.overlap = overlap
        self.transform = SSCWT(fs=fs, freqs=freqs)

    @property
    def stride(self) -> int:
        return int(self.win_length * (1 - self.overlap))

    def split_windows(self, data: torch.Tensor) -> torch.Tensor:
        stride = max(1, self.stride)
        if data.shape[1] < self.win_length:
            pad = self.win_length - data.shape[1]
            data = torch.nn.functional.pad(data, (0, pad))
        windows = data.unfold(dimension=1, size=self.win_length, step=stride)
        last_start = (windows.shape[1] - 1) * stride
        if data.shape[1] > last_start + self.win_length:
            tail = data[:, -self.win_length:].unsqueeze(1)
            windows = torch.cat((windows, tail), dim=1)
        return windows.permute(1, 0, 2)

    def __call__(self, data: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        windows = self.split_windows(data)
        maps = [self.transform(w, normalize=normalize) for w in windows]
        return torch.stack(maps, dim=0)
