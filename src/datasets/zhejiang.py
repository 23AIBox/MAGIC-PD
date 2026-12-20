"""znDataset: the independent validation cohort collected at Zhejiang Hospital.
"""

from __future__ import annotations

from typing import Optional

import h5py
import pandas as pd
import torch
from torch.utils.data import Dataset

from .collate import collate_gait, collate_multimodal  # noqa: F401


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


class ZnVoiceDS(_H5BackedDataset):

    def __init__(self, h5_path: str, df: pd.DataFrame, datasetpart: str = "Voice1"):
        super().__init__(h5_path, df)
        self.datasetpart = datasetpart

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        subject = str(row["name"])
        name = str(row[self.datasetpart])
        sgram = torch.from_numpy(self._file()[name]["0"][:])
        if sgram.ndim == 2:
            sgram = sgram.unsqueeze(0)
        label = torch.tensor(row["label"], dtype=torch.long)
        return sgram, label, subject


class ZnGaitDS(_H5BackedDataset):

    def __init__(
        self,
        h5_path: str,
        df: pd.DataFrame,
        datasetpart: str = "accelData",
        win_length: int = 224,
        overlap: float = 0.75,
    ):
        super().__init__(h5_path, df)
        self.datasetpart = datasetpart
        self.win_length = win_length
        self.overlap = overlap

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        subject = str(row["name"])
        data_f = str(row["acc_all"])
        data = torch.tensor(self._file()[data_f]["0"][:])
        label = torch.tensor(row["label"], dtype=torch.long)
        return data, label, subject

    @staticmethod
    def collate_fn(batch):
        return collate_gait(batch)


class ZnMultimodalDS(Dataset):

    def __init__(self, df: pd.DataFrame, audio_ds: ZnVoiceDS, gait_ds: ZnGaitDS):
        self.df = df
        self.audio_ds = audio_ds
        self.gait_ds = gait_ds

    def __len__(self) -> int:
        return len(self.df)

    def _index_of(self, dataset: Dataset, record_id) -> int:
        matches = dataset.df[dataset.df["_id"] == record_id].index
        return dataset.df.index.get_loc(matches[0])

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        idx_audio = self._index_of(self.audio_ds, row["_id"])
        idx_gait = self._index_of(self.gait_ds, row["_id"])

        audio_data, label, subject = self.audio_ds[idx_audio]
        gait_data, _, _ = self.gait_ds[idx_gait]
        return {"audio": audio_data, "gait": gait_data}, label, subject

    @staticmethod
    def collate_fn(batch):
        return collate_multimodal(batch)
