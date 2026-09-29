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



class SensorUtil():
    @staticmethod
    def SS_CWT(data, fs=100, freqs=np.linspace(1, 30, 256), wavelet='morlet'):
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

