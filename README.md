## Multimodal digital biomarkers from smartphone voice and gait enable Parkinson's disease screening



## Overview

MAGIC-PD (Multimodal Acoustic-Gait bIdirectional Cross-modal framework for Parkinson's Disease detection) is a multimodal deep learning framework for detecting Parkinson's disease from smartphone-recorded sustained-vowel phonation and walking accelerometry. It represents voice with a multi-feature adaptive Mel spectrogram (MFA-Mel) and gait with a synchrosqueezed continuous wavelet transform (SS-CWT), and fuses the two modalities through a hierarchical Transformer with bidirectional cross-modal attention.

![m](./figs/model-1.jpg)



## Clone the repository

Clone this repository using the following command:

```
git clone https://github.com/23AIBox/MAGIC-PD.git
cd MAGIC-PD

```

## Set up environment

Setup the required environment using requirements.txt with python. While in the project directory run:

```
pip install -r requirement.txt
```



## Running the Prediction Script

Evaluate a trained model:

```
python src/Eval.py --load_multi_model <model_path>
```

Run `python src/Eval.py --help` to see all available options.



## Model Weights

Download the pretrained model weights from Google Drive:

https://drive.google.com/drive/folders/1yghJMw8uoDMqwytIQjSk-WBrnUNBvr-g?usp=drive_link

