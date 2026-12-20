from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.models import MAGICPD
    from src.utils import calculate_metrics, load_model_weights, predict_method
else:
    from .models import MAGICPD
    from .utils import calculate_metrics, load_model_weights, predict_method


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unpack_inputs(inputs, device):
    audio_data = inputs["audio"]
    gait_data = inputs["gait"]

    gait_mask = None
    if isinstance(gait_data, (tuple, list)):
        gait_data, gait_mask = gait_data
        gait_mask = gait_mask.to(device, non_blocking=True)

    return (
        audio_data.to(device, non_blocking=True),
        gait_data.to(device, non_blocking=True),
        gait_mask,
    )


@torch.no_grad()
def inference_multi(model, data_loader, device) -> dict:
    model.eval()
    predictions_by_individual: dict = {}
    labels_by_individual: dict = {}

    for inputs, labels, subjects in data_loader:
        audio_data, gait_data, gait_mask = _unpack_inputs(inputs, device)
        labels = labels.to(device, non_blocking=True)

        outputs = model(audio_data, gait_data, gait_mask)
        probs = F.softmax(outputs, dim=1)[:, 1]

        for i, subject in enumerate(subjects):
            predictions_by_individual.setdefault(subject, []).append(probs[i].item())
            labels_by_individual.setdefault(subject, int(labels[i].item()))

    return {"predictions": predictions_by_individual, "labels": labels_by_individual}


def report(name: str, results: dict, method: str = "avg") -> dict:

    scores, labels, _, _ = predict_method(results["predictions"], results["labels"], method=method)
    metrics = calculate_metrics(scores, labels)
    print(f"\n[{name}]  subjects={len(scores)}  aggregation={method}")
    for key in ("ROC-AUC", "PR-AUC", "F1-score", "Sens@95%Spec", "F1-threshold"):
        print(f"    {key:<14s}: {metrics[key]:.4f}")
    return metrics


def build_loaders(args):

    import pandas as pd

    if __package__ in (None, ""):
        from src.datasets import (
            GaitDS,
            MultimodalDS,
            VoiceDS,
            ZnGaitDS,
            ZnMultimodalDS,
            ZnVoiceDS,
        )
    else:
        from .datasets import (
            GaitDS,
            MultimodalDS,
            VoiceDS,
            ZnGaitDS,
            ZnMultimodalDS,
            ZnVoiceDS,
        )

    loaders = {"mpower": None, "zn": None}

    if args.metadata_voice and args.metadata_walk and args.split:
        voice_df = pd.read_csv(args.metadata_voice)
        gait_df = pd.read_csv(args.metadata_walk)
        merged_df = pd.read_csv(args.split).rename(columns={"label_x": "label"})
        test_df = merged_df[merged_df["healthCode"].isin(
            merged_df[merged_df["train"] == 0]["healthCode"]
        )]
        voice_ds = VoiceDS(args.h5_voice, voice_df, args.datasetpart_voice, is_val=True)
        gait_ds = GaitDS(args.h5_walk, gait_df, args.datasetpart_walk, is_val=True)
        test_ds = MultimodalDS(test_df, voice_ds, gait_ds)
        loaders["mpower"] = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=MultimodalDS.collate_fn,
        )

    if args.metadata_zn and args.h5_voice_zn and args.h5_walk_zn:
        zn_df = pd.read_csv(args.metadata_zn)
        zn_voice_ds = ZnVoiceDS(args.h5_voice_zn, zn_df, args.datasetpart_voice_zn)
        zn_gait_ds = ZnGaitDS(args.h5_walk_zn, zn_df, args.datasetpart_walk_zn)
        zn_ds = ZnMultimodalDS(zn_df, zn_voice_ds, zn_gait_ds)
        loaders["zn"] = DataLoader(
            zn_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=ZnMultimodalDS.collate_fn,
        )

    return loaders


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate MAGIC-PD on mPower and znDataset")

    parser.add_argument("--load_multi_model", type=str, default="", help="checkpoint path")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--gpus", type=str, default="0", help="comma separated GPU ids, '' for CPU")
    parser.add_argument("--val_aggregation", type=str, default="avg", choices=["avg", "max", "random"])

    parser.add_argument("--split", type=str, default="", help="mPower participant split csv")
    parser.add_argument("--h5_voice", type=str, default="")
    parser.add_argument("--h5_walk", type=str, default="")
    parser.add_argument("--metadata_voice", type=str, default="")
    parser.add_argument("--metadata_walk", type=str, default="")
    parser.add_argument("--datasetpart_voice", type=str, default="")
    parser.add_argument("--datasetpart_walk", type=str, default="")

    parser.add_argument("--metadata_zn", type=str, default="")
    parser.add_argument("--h5_voice_zn", type=str, default="")
    parser.add_argument("--h5_walk_zn", type=str, default="")
    parser.add_argument("--datasetpart_voice_zn", type=str, default="Voice1")
    parser.add_argument("--datasetpart_walk_zn", type=str, default="accelData")

    return parser.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)

    if args.gpus:
        device = torch.device(f"cuda:{args.gpus.split(',')[0]}")
    else:
        device = torch.device("cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available, falling back to CPU.")
        device = torch.device("cpu")

    print(vars(args))
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    model = MAGICPD()
    if args.load_multi_model:
        model = load_model_weights(model, args.load_multi_model, map_location=device)
    model = model.to(device).eval()

    loaders = build_loaders(args)
    summary = {}

    if loaders["mpower"] is not None:
        results = inference_multi(model, loaders["mpower"], device)
        summary["mPower"] = report("mPower test set", results, args.val_aggregation)
    else:
        print("mPower metadata not provided -- skipping internal evaluation.")

    if loaders["zn"] is not None:
        results = inference_multi(model, loaders["zn"], device)
        summary["znDataset"] = report("znDataset (external validation)", results, args.val_aggregation)
    else:
        print("znDataset metadata not provided -- skipping external validation.")

    print("\nDone.")
    return summary


if __name__ == "__main__":
    main()
