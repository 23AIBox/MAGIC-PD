from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import MAGICPDConfig
    from src.models import MAGICPD

else:
    from .config import MAGICPDConfig
    from .models import MAGICPD


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="MAGIC-PD forward-pass demo")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--mel-bins", type=int, default=256, help="voice frequency axis")
    parser.add_argument("--voice-frames", type=int, default=1024, help="voice time axis")
    parser.add_argument("--gait-windows", type=int, default=6, help="gait windows per subject")
    parser.add_argument("--gait-freqs", type=int, default=64, help="SS-CWT frequency bins")
    parser.add_argument("--gait-times", type=int, default=224, help="SS-CWT time points")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed)

    config = MAGICPDConfig()
    model = MAGICPD(config=config).eval()

    voice = torch.randn(args.batch_size, 1, args.mel_bins, args.voice_frames)
    gait = torch.randn(args.batch_size, args.gait_windows, 3, args.gait_freqs, args.gait_times)
    gait_mask = torch.zeros(args.batch_size, args.gait_windows, dtype=torch.bool)
    gait_mask[:, -2:] = True  # mark trailing windows as padding

    print(f"voice input : {tuple(voice.shape)}")
    print(f"gait input  : {tuple(gait.shape)}  (mask {tuple(gait_mask.shape)})")

    with torch.no_grad():
        logits, features = model(voice, gait, gait_mask, verbose=True)

    print(f"pooled feats: {tuple(features.shape)}")
    print(f"logits      : {tuple(logits.shape)}")
    print(f"PD probs    : {torch.softmax(logits, dim=1)[:, 1].tolist()}")


if __name__ == "__main__":
    main()
