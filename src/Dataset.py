import math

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
from torch_audiomentations import ApplyImpulseResponse
from collections import defaultdict
import torchaudio.transforms as aT


class AudioDS(Dataset):
    def __init__(self, preprocessed_h5_path, df, datasetpart, is_val, dataset='mPower'):
        self.h5_path = preprocessed_h5_path
        self.df = df
        self.shift_pct = 0.4
        self.is_val = is_val
        self.datasetpart = datasetpart
        self.h5_file = None
        self.dataset = dataset
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r')

        if self.dataset == 'mPower':
            healthCode = str(self.df.iloc[idx]['healthCode'])
            x = random.randint(0, 5) if not self.is_val else 0
            name = str(self.df.iloc[idx]['filename'])
            sgram = torch.from_numpy(self.h5_file[name][f'{x}'][:])
        else:
            healthCode = str(self.df.iloc[idx]['name'])
            name = str(self.df.iloc[idx]['Voice1'])
            sgram = torch.from_numpy(self.h5_file[name]['0'][:])

        if sgram.ndim == 2:
            sgram = sgram.unsqueeze(0)
        label = self.df.iloc[idx]['label']
        label = torch.tensor(label, dtype=torch.long)
        return sgram, label, healthCode

    def __del__(self):
        if self.h5_file is not None:
            try:
                self.h5_file.close()
            except:
                pass






class GaitDS(Dataset):
    def __init__(self, h5_path, df, dataset, datasetpart, is_val=False, win_length=150, overlap=0.75):
        self.h5_path = h5_path
        self.df = df
        self.is_val = is_val
        self.dataset = dataset
        self.datasetpart = datasetpart
        self.win_length = win_length
        self.overlap = overlap

        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r') 
        
        if self.dataset == 'mPower':
            healthCode = str(self.df.iloc[idx]['healthCode'])
            data_f = str(self.df.iloc[idx]["accel_all"])
            x = random.randint(0, 5) if not self.is_val else 0
            data = torch.tensor(self.h5_file[data_f][f'{x}'][:])  # [K, 3, F, T]

        else:
            healthCode = str(self.df.iloc[idx]['name'])
            data_f = str(self.df.iloc[idx]['acc_all'])
            data = torch.tensor(self.h5_file[data_f]['0'][:])
  
        label = self.df.iloc[idx]['label']
        return data, torch.tensor(label, dtype=torch.long), healthCode

    def random_crop(self, data: torch.Tensor, len_data: int, crop_len: int):
        max_start = max(0, len_data - crop_len)
        if max_start == 0:
            start = 0
        else:
            start = random.randint(0, max_start)
        end = start + crop_len
        cropped = data[start:end]
        
        return cropped
        
    def cal_win_counts(self, len_data, real_counts = None):
        stride = int(self.win_length * (1 - self.overlap)) 
        expected_counts = math.ceil((len_data - self.win_length) / stride) + 1
        if real_counts:
            win_counts = min(expected_counts, real_counts)
        else:
            win_counts = expected_counts
        return win_counts
    

    @staticmethod 
    def collate_fn(batch):
        inputs = [item[0] for item in batch]
        targets = torch.tensor([item[1] for item in batch])
        healthCodes = [item[2] for item in batch]
        lengths = torch.tensor([x.shape[0] for x in inputs])
        max_len = lengths.max()
        mask = torch.arange(max_len)[None, :] >= lengths[:, None]
        
        batch_size = len(inputs)
        C, H, W = inputs[0].shape[1:]
        padded_x = torch.zeros(batch_size, max_len, C, H, W)
        for i, x in enumerate(inputs):
            l = x.shape[0]
            padded_x[i, :l] = x
            
        return padded_x, targets, healthCodes, mask


    def __del__(self):
        if self.h5_file is not None:
            try:
                self.h5_file.close()
            except:
                pass



class MultimodalDS(Dataset):
    def __init__(self, df, audio_ds, gait_ds, dataset="mPower"):
        self.df = df
        self.audio_ds = audio_ds
        self.gait_ds = gait_ds
        self.dataset = dataset
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if self.dataset == "mPower":
            row = self.df.iloc[idx]
            healthCode = str(row['healthCode'])
            label = row['label']
            rid_audio = row['recordId_audio']
            rid_gait = row['recordId_gait']
            idx_audio = self.audio_ds.df.index.get_loc(
                self.audio_ds.df[self.audio_ds.df['recordId'] == rid_audio].index[0]
            )
            idx_gait = self.gait_ds.df.index.get_loc(
                self.gait_ds.df[self.gait_ds.df['recordId'] == rid_gait].index[0]
            )
            audio_data, label, healthCode = self.audio_ds[idx_audio]
            gait_data, _, _ = self.gait_ds[idx_gait]
        elif self.dataset == "znDataset":
            row = self.df.iloc[idx]
            rid = row["_id"]
            idx_audio = self.audio_ds.df.index.get_loc(
                self.audio_ds.df[self.audio_ds.df['_id'] == rid].index[0]
            )
            idx_gait = self.gait_ds.df.index.get_loc(
                self.gait_ds.df[self.gait_ds.df['_id'] == rid].index[0]
            )
            audio_data, label, healthCode = self.audio_ds[idx_audio]
            gait_data, _, _ = self.gait_ds[idx_gait]
        return {"audio": audio_data, "gait": gait_data}, label, healthCode
    
    @staticmethod
    def collate_fn(batch):      
        audio_datas = [item[0]["audio"] for item in batch]
        gait_datas = [item[0]["gait"] for item in batch]
        labels = [item[1] for item in batch]
        healthCodes = [item[2] for item in batch]
        lengths = torch.tensor([x.shape[0] for x in gait_datas])
        max_len = lengths.max()
        gait_mask = torch.arange(max_len)[None, :] >= lengths[:, None]
        batch_size = len(gait_datas)
        C, H, W = gait_datas[0].shape[1:]
        padded_gait = torch.zeros(batch_size, max_len, C, H, W)
        for i, x in enumerate(gait_datas):
            l = x.shape[0]
            padded_gait[i, :l] = x
        stacked_audio = torch.stack(audio_datas)
        return {"audio": stacked_audio, "gait": (padded_gait, gait_mask)}, torch.stack(labels), healthCodes

