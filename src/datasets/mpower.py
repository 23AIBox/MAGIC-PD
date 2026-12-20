"""mPower dataset access.
"""

from __future__ import annotations

import random
from typing import Optional

import h5py
import pandas as pd
import torch
from torch.utils.data import Dataset

from .collate import collate_gait, collate_multimodal  # noqa: F401  (re-exported for DataLoader)


class _H5BackedDataset(Dataset):

    def __init__(self, h5_path: str, df: pd.DataFrame):
        self.h5_path = h5_path
        self.df = df
        self.h5_file: Optional[h5py.File] = None

    def __len__(self) -> int:
        return len(self.df)

    def _file(self) -> h5py.File:
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r")
        return self.h5_file

    def __del__(self):
        if self.h5_file is not None:
            try:
                self.h5_file.close()
            except Exception:
                pass


class VoiceDS(_H5BackedDataset):

    def __init__(self, h5_path: str, df: pd.DataFrame, datasetpart: str = "", is_val: bool = False):
        super().__init__(h5_path, df)
        self.datasetpart = datasetpart
        self.is_val = is_val

    def __getitem__(self, idx):
        h5_file = self._file()
        row = self.df.iloc[idx]
        health_code = str(row["healthCode"])
        variant = 0 if self.is_val else random.randint(0, 5)
        name = str(row["filename"])
        sgram = torch.from_numpy(h5_file[name][f"{variant}"][:])

        if sgram.ndim == 2:
            sgram = sgram.unsqueeze(0)
        label = torch.tensor(row["label"], dtype=torch.long)
        return sgram, label, health_code


class GaitDS(_H5BackedDataset):

    def __init__(
        self,
        h5_path: str,
        df: pd.DataFrame,
        datasetpart: str = "",
        is_val: bool = False,
        win_length: int = 224,
        overlap: float = 0.75,
    ):
        super().__init__(h5_path, df)
        self.datasetpart = datasetpart
        self.is_val = is_val
        self.win_length = win_length
        self.overlap = overlap

    def __getitem__(self, idx):
        h5_file = self._file()
        row = self.df.iloc[idx]
        health_code = str(row["healthCode"])
        data_f = str(row["accel_all"])
        variant = 0 if self.is_val else random.randint(0, 5)
        data = torch.tensor(h5_file[data_f][f"{variant}"][:])  # [K, 3, F, T]

        label = torch.tensor(row["label"], dtype=torch.long)
        return data, label, health_code

    @staticmethod
    def collate_fn(batch):
        return collate_gait(batch)


class MultimodalDS(Dataset):

    def __init__(self, df: pd.DataFrame, audio_ds: VoiceDS, gait_ds: GaitDS):
        self.df = df
        self.audio_ds = audio_ds
        self.gait_ds = gait_ds

    def __len__(self) -> int:
        return len(self.df)

    def _index_of(self, dataset: Dataset, record_id) -> int:
        matches = dataset.df[dataset.df["recordId"] == record_id].index
        return dataset.df.index.get_loc(matches[0])

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        idx_audio = self._index_of(self.audio_ds, row["recordId_audio"])
        idx_gait = self._index_of(self.gait_ds, row["recordId_gait"])

        audio_data, label, health_code = self.audio_ds[idx_audio]
        gait_data, _, _ = self.gait_ds[idx_gait]
        return {"audio": audio_data, "gait": gait_data}, label, health_code

    @staticmethod
    def collate_fn(batch):
        return collate_multimodal(batch)
