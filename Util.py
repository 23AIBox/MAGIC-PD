import pandas as pd
import numpy as np
import random
import torch
from torch.utils.data import Dataset, Sampler
from torchaudio import transforms
from scipy.signal import spectrogram
import h5py
import librosa
from torch.utils.data import Sampler
import os
import torchaudio
import torchaudio.transforms as T
from collections import defaultdict
import torchaudio.transforms as aT
import os
import scipy
import ssqueezepy
from ssqueezepy import ssq_cwt
import torchaudio
from scipy.stats import truncnorm
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import pandas as pd
import math, random
import torch
from torch.utils.data import DataLoader, Dataset
from torchaudio import transforms
import torch.nn.functional as F
from torch.nn import init
from torch import nn
from torchvision import models
import numpy as np
import h5py
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import pywt
from datetime import datetime
import sys


class EnhancedAdaptiveSTFT_Torch:
    def __init__(self, sr, base_win=512, dynamic_range=3584,
                 alpha=0.5, beta=0.3, gamma=0.2,
                 feature_hop_ratio=0.25, target_duration=10.0, target_time_frames=1024, n_mels=256, fmin=0, fmax=None,
                 device='cuda'):
        self.sr = sr 
        self.base_win = base_win
        self.dynamic_range = dynamic_range 

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.feature_hop = int(base_win * feature_hop_ratio)
        self.feature_frame_len = (base_win + dynamic_range)

        self.target_duration = target_duration 
        self.target_samples = int(sr * target_duration) 

        self.target_time_frames = target_time_frames

        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax if fmax else float(sr) // 2
        
        self.mel_filter_cache = {} 
        
        self.max_fft_size = (base_win + dynamic_range)
        
        self.device = device
        mel_basis_np = librosa.filters.mel(
            sr=self.sr,
            n_fft=self.max_fft_size,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax
        )
        self.mel_basis = torch.from_numpy(mel_basis_np).float().to(self.device)
        
    def _compute_features(self, y):
        cent = librosa.feature.spectral_centroid(
            y=y, sr=self.sr,
            n_fft=self.feature_frame_len,
            hop_length=self.feature_hop
        )

        bw = librosa.feature.spectral_bandwidth(
            y=y, sr=self.sr,
            n_fft=self.feature_frame_len,
            hop_length=self.feature_hop
        )

        zcr = librosa.feature.zero_crossing_rate(
            y,
            frame_length=self.feature_frame_len,
            hop_length=self.feature_hop
        )

        return (
            librosa.util.normalize(cent.flatten()),
            librosa.util.normalize(bw.flatten()),
            librosa.util.normalize(zcr.flatten())
        )

    def _window_scheduler(self, cent, bw, zcr):
        feature_mix = self.alpha * cent + self.beta * bw + self.gamma * zcr
        win_sizes = self.base_win + self.dynamic_range * (1 - feature_mix)
        return np.clip(win_sizes.astype(int), self.base_win, self.base_win + self.dynamic_range)

    def _pad_or_truncate_audio(self, y):
        current_samples = len(y)
        if current_samples < self.target_samples:
            padding = self.target_samples - current_samples
            y = np.pad(y, (0, padding), mode='constant', constant_values=0)
        elif current_samples > self.target_samples:
            y = y[:self.target_samples]

        return y

    def _get_mel_filter(self, n_fft):
        if n_fft not in self.mel_filter_cache:
            mel_basis = librosa.filters.mel(
                sr=self.sr,
                n_fft=n_fft,
                n_mels=self.n_mels,
                fmin=self.fmin,
                fmax=self.fmax
            )
            self.mel_filter_cache[n_fft] = mel_basis
            
        return self.mel_filter_cache[n_fft]


    def process(self, y, overlap_ratio=0.75):
        y = self._pad_or_truncate_audio(y)
        cent, bw, zcr = self._compute_features(y)
        win_sizes = self._window_scheduler(cent, bw, zcr)
        
        pos = 0
        timestamps = []
        batch_segments = []

        while pos + self.base_win <= len(y):
            idx = min(int(pos * len(win_sizes) / len(y)), len(win_sizes) - 1)
            current_win = min(win_sizes[idx], len(y) - pos)
            if current_win % 2 != 0: current_win -= 1
            hop = int(current_win * (1 - overlap_ratio))
            center_time = (pos + current_win / 2) / self.sr
            timestamps.append(center_time)
            segment = y[pos:pos + current_win]
            window = np.hanning(len(segment))
            segment = segment * window
            pad_width = self.max_fft_size - len(segment)
            if pad_width > 0:
                segment = np.pad(segment, (0, pad_width), mode='constant')
            batch_segments.append(segment)    
            pos += hop

        batch_tensor = torch.tensor(np.array(batch_segments), dtype=torch.float32).to(self.device)
        fft_res = torch.fft.rfft(batch_tensor, dim=-1)
        power_spec = torch.abs(fft_res) ** 2
        mel_spec = torch.matmul(self.mel_basis, power_spec.T)
        spec = mel_spec.cpu().numpy()
        raw_times = np.array(timestamps)
        raw_spec = spec
        target_times = np.linspace(0, len(y)/self.sr, self.target_time_frames)
        final_spec = np.zeros((self.n_mels, self.target_time_frames))
        for i in range(self.n_mels):
            final_spec[i, :] = np.interp(target_times, raw_times, raw_spec[i, :])
        return librosa.power_to_db(final_spec, ref=np.max, top_db=80.0), win_sizes[:self.target_time_frames]



class AudioUtil():
    @staticmethod
    def adaptive_spectro_gram_torch(aud, sr=44100, base_win=512, dynamic_range=3584, target_duration=10.0, feature_hop_ratio=0.25, target_time_frames=896):
        if isinstance(aud, torch.Tensor):
            if aud.is_cuda:
                aud_np = aud.cpu().numpy()
            else:
                aud_np = aud.detach().numpy()
        else:
            aud_np = aud

        if aud_np.ndim == 2:
            aud_np = aud_np[0]
            
        processor = EnhancedAdaptiveSTFT_Torch(
            sr=sr,
            base_win=base_win,
            dynamic_range=dynamic_range,
            alpha=0.4,
            beta=0.3,
            gamma=0.3,
            feature_hop_ratio=feature_hop_ratio,
            target_duration=target_duration,
            target_time_frames=target_time_frames,
        )

        spec_db, win_sizes = processor.process(aud_np, overlap_ratio=0.75)
        spec_tensor = torch.from_numpy(spec_db).float()
        if spec_tensor.ndim == 2:
            spec_tensor = spec_tensor.unsqueeze(0)

        return spec_tensor



class SensorUtil():
    @staticmethod
    def multi_SSQ_CWT(data, fs=100, freqs=np.linspace(1, 30, 256), wavelet='morlet'):
        if isinstance(data, torch.Tensor):
            data_np = data.cpu().numpy()
        else:
            data_np = data
        transformed_list = []
        freqs = np.logspace(np.log10(np.min(freqs)), np.log10(np.max(freqs)), num=len(freqs))
        for ch in range(3):
            signal = data_np[ch, :]
            Tx, Wx, ssq_freqs, scales = ssq_cwt(signal, wavelet, fs=fs, scales='log-piecewise', ssq_freqs=freqs)
            if isinstance(Tx, torch.Tensor):
                Tx = Tx.abs().cpu().numpy()
            else:
                Tx = np.abs(Tx)
            transformed_list.append(Tx)
        transformed_data = np.stack(transformed_list, axis=0)
        return torch.from_numpy(transformed_data).float()

