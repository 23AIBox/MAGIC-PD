## Multimodal digital biomarkers from smartphone voice and gait enable Parkinson's disease screening

## Overview

MAGIC-PD (Multimodal Acoustic-Gait bIdirectional Cross-modal framework for Parkinson's Disease detection) is a multimodal deep learning framework for detecting Parkinson's disease from smartphone-recorded sustained-vowel phonation and walking accelerometry. It represents voice with a multi-feature adaptive Mel spectrogram (MFA-Mel) and gait with a synchrosqueezed continuous wavelet transform (SS-CWT), and fuses the two modalities through a hierarchical Transformer with bidirectional cross-modal attention.

![m](./figs/model-1.jpg)

## Clone the repository

```
git clone https://github.com/23AIBox/MAGIC-PD.git
cd MAGIC-PD
```

## Set up environment

```
pip install -r requirements.txt
```

## Quick check

Run a synthetic forward pass:

```
python src/demo.py
```

## Running the Prediction Script

Evaluate a trained model on the mPower test split and/or the znDataset external cohort:

```
python src/eval.py --load_multi_model <model_path> \
    --split <split.csv> --metadata_voice <voice.csv> --metadata_walk <walk.csv> \
    --h5_voice <voice.h5> --h5_walk <walk.h5> \
    --metadata_zn <zn.csv> --h5_voice_zn <zn_voice.h5> --h5_walk_zn <zn_walk.h5>
```

Each cohort is optional: omit its arguments to skip it. Run `python src/eval.py --help` to see all options.

## Model Weights

Download the pretrained model weights from Google Drive:

https://drive.google.com/drive/folders/1yghJMw8uoDMqwytIQjSk-WBrnUNBvr-g?usp=drive_link
