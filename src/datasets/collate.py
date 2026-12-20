from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch


def collate_gait(batch: Sequence[Tuple[torch.Tensor, int, str]]):

    inputs = [item[0] for item in batch]
    targets = torch.tensor([item[1] for item in batch])
    subjects = [item[2] for item in batch]

    lengths = torch.tensor([x.shape[0] for x in inputs])
    max_len = int(lengths.max())
    mask = torch.arange(max_len)[None, :] >= lengths[:, None]

    C, H, W = inputs[0].shape[1:]
    padded_x = torch.zeros(len(inputs), max_len, C, H, W)
    for i, x in enumerate(inputs):
        padded_x[i, : x.shape[0]] = x

    return padded_x, targets, subjects, mask


def collate_multimodal(batch):

    audio_datas = [item[0]["audio"] for item in batch]
    gait_datas = [item[0]["gait"] for item in batch]
    labels = [item[1] for item in batch]
    health_codes = [item[2] for item in batch]

    lengths = torch.tensor([x.shape[0] for x in gait_datas])
    max_len = int(lengths.max())
    gait_mask = torch.arange(max_len)[None, :] >= lengths[:, None]

    C, H, W = gait_datas[0].shape[1:]
    padded_gait = torch.zeros(len(gait_datas), max_len, C, H, W)
    for i, x in enumerate(gait_datas):
        padded_gait[i, : x.shape[0]] = x

    stacked_audio = torch.stack(audio_datas)
    return (
        {"audio": stacked_audio, "gait": (padded_gait, gait_mask)},
        torch.as_tensor(labels),
        health_codes,
    )
