from html import parser
import os
from datetime import datetime
import argparse
import pandas as pd
import math, random
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchaudio import transforms
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from torch.nn import init
from torch import nn
from torchvision import models
from torchvision.transforms.functional import resize, to_pil_image, to_tensor
import numpy as np
from scipy.signal import spectrogram
import sys
import h5py
from sklearn.model_selection import train_test_split
import torch.multiprocessing as mp
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import metrics
import librosa
import time
from Dataset import *
import signal
import sys
import gc
from Util import calculate_metrics, inference, inference_multi, validate_aggregation, validate_aggregation_multi, validate_multi
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import warnings
from Model import *




warnings.filterwarnings("ignore", message="In 2.9, this function's implementation will be changed.*")
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*torchaudio\..*deprecated.*TorchCodec.*",
    module="torch_audiomentations|torchaudio" 
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*Transforms now expect an `output_type` argument.*",
    module="torch_audiomentations"
)

try:
    mp.set_start_method('spawn')
except RuntimeError:
    pass


def cleanup():
    print("🔁 ...")
    torch.cuda.empty_cache()
    gc.collect()
    print("✅ ")


def handle_exit(sig, frame):
    print(f"⚠️  {sig}, exit...")
    cleanup()
    sys.exit(0)


signal.signal(signal.SIGINT, handle_exit)  # Ctrl+C
signal.signal(signal.SIGTERM, handle_exit)  # kill 默认

if not torch.cuda.is_available():
    print("No GPU available, terminating the program.")
    sys.exit(1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 适用于多GPU
        # 确保cuDNN的确定性，可能会牺牲一些性能
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"seed: {seed}")




def test(model, val_dl, val_dl_zn, device, timeNow,args=None):
    criterion = nn.CrossEntropyLoss()

    if args.test_mPower:
        results_val = None
        if args.val_aggregation:
            val_loss, val_acc ,val_auc, val_prauc, _, _, _, results_val, predictions_by_individual, labels_by_individual = validate_aggregation_multi(model, val_dl, criterion, device, method=args.val_aggregation, is_test=True, verbose=True)
            if args.save_pred:
                p_l = []
                l_l = []
                id_l = []
                for healthcode, pres in predictions_by_individual.items():
                    p_l.extend(pres)
                    l_l.extend([labels_by_individual[healthcode]]*len(pres))
                    id_l.extend([healthcode] * len(pres))
                pd.DataFrame({'healthCode': id_l, 'label': l_l, 'prediction': p_l}).to_csv(f'./output/predict/multi/{timeNow}_mPower.csv', index=False)

        else:
            val_loss, val_acc ,val_auc, val_prauc = validate_multi(model, val_dl, criterion, device=device)
        if results_val is not None:
            print("    mPower Dataset:")
            print(f'     Validation Loss: {val_loss:.5f}, Accuracy: {val_acc:.5f}')
            for method_name, (prelist, labelist, id_pre_dict, id_label_dict) in results_val.items():
                metrics = calculate_metrics(prelist, labelist)
                print(f"        {method_name}: ROC-AUC: {metrics['ROC-AUC']:.4f}, PR-AUC: {metrics['PR-AUC']:.4f}")
        else:
            print(f'     Validation Loss: {val_loss:.5f}, Accuracy: {val_acc:.5f}, Auc: {val_auc:.5f}, prauc: {val_prauc:.5f}')


    results = inference_multi(model, val_dl_zn, device, verbose=True)
    print(f"    znDataset:")
    for method_name, (prelist, labelist, idlist, id_pre_dict, predictions_by_individual, labels_by_individual) in results.items():
        metrics = calculate_metrics(prelist, labelist)
        print(f"        {method_name}: ROC-AUC: {metrics['ROC-AUC']:.4f}, PR-AUC: {metrics['PR-AUC']:.4f}")
        
        if args.save_pred:
            p_l = []
            l_l = []
            id_l = []
            for healthcode, pres in predictions_by_individual.items():
                p_l.extend(pres)
                l_l.extend([labels_by_individual[healthcode]]*len(pres))
                id_l.extend([healthcode] * len(pres))

            pd.DataFrame({'healthCode': id_l, 'label': l_l, 'prediction': p_l}).to_csv(f'./output/predict/multi/{timeNow}_znDataset.csv', index=False)


    print('Finished Training')


def preprocessing_voice(df_split_path, h5_path, metadata, datasetpart):
    df = pd.read_csv(metadata)
    split_df = pd.read_csv(df_split_path)
    train_df = df[df['healthCode'].isin(split_df[split_df['train'] == 1]['healthCode'])]
    val_df = df[df['healthCode'].isin(split_df[split_df['train'] == 0]['healthCode'])]

    train_ds = AudioDS(h5_path, train_df, datasetpart, is_val=False)
    val_ds = AudioDS(h5_path, val_df, datasetpart, is_val=True)
  
    return train_ds, val_ds, train_df, val_df



def preprocessing_walk(df_split_path, h5_path, metadata, dataset, datasetpart):
    df = pd.read_csv(metadata)
    split_df = pd.read_csv(df_split_path)
    train_df = df[df['healthCode'].isin(split_df[split_df['train']==1]['healthCode'])]
    val_df = df[df['healthCode'].isin(split_df[split_df['train']==0]['healthCode'])]
    
    train_ds = GaitDS(h5_path, train_df, is_val=False, win_length=224, overlap=0.75, dataset=dataset, datasetpart=datasetpart)
    val_ds = GaitDS(h5_path, val_df, is_val=True, win_length=224, overlap=0.75, dataset=dataset, datasetpart=datasetpart)

    return train_ds, val_ds, train_df, val_df



def preprocessing(df_path, df_split_path, h5_path_voice, meta_voice, datasetpart_voice, h5_path_walk, meta_walk, datasetpart_walk, args=None):

    df_merged = pd.read_csv(df_path)
    df_merged = df_merged.rename(columns={"label_x": "label"})
    split_df = pd.read_csv(df_split_path)
    train_merged_df = df_merged[df_merged['healthCode'].isin(split_df[split_df['train']==1]['healthCode'])]
    val_merged_df = df_merged[df_merged['healthCode'].isin(split_df[split_df['train']==0]['healthCode'])]

    train_audio_ds, val_audio_ds, train_audio_df, val_audio_df = preprocessing_voice(df_split_path, h5_path_voice, meta_voice, datasetpart_voice)
    train_gait_ds, val_gait_ds, train_gait_df, val_gait_df = preprocessing_walk(df_split_path, h5_path_walk, meta_walk, "mPower", datasetpart_walk,data_preprocessed=args.data_preprocessed_gait)

    train_dataset = MultimodalDS(train_merged_df, audio_ds=train_audio_ds, gait_ds=train_gait_ds, dataset='mPower')
    val_dataset = MultimodalDS(val_merged_df, audio_ds=val_audio_ds, gait_ds=val_gait_ds, dataset='mPower')

    return train_dataset, val_dataset, train_merged_df, val_merged_df


def preprocessing_zn_voice(h5_path, metadata, datasetpart):
    df = pd.read_csv(metadata)
    val_ds = AudioDS(h5_path, df, datasetpart, is_val=True, dataset='zndataset')
    return val_ds, df


def preprocessing_zn_walk(h5_path, metadata, dataset, datasetpart):
    df = pd.read_csv(metadata, dtype={"accelData0": str})
    val_ds = GaitDS(h5_path, df, is_val=True, win_length=224, overlap=0.75, dataset=dataset, datasetpart=datasetpart)
    return val_ds, df


def preprocessing_zn(metadata, h5_path_voice, datasetpart_voice, h5_path_walk):
    df = pd.read_csv(metadata)

    val_audio_ds, val_audio_df = preprocessing_zn_voice(h5_path=h5_path_voice, metadata=metadata, datasetpart=datasetpart_voice)
    val_gait_ds, val_gait_df = preprocessing_zn_walk(h5_path=h5_path_walk, metadata=metadata, dataset='znDataset', datasetpart=datasetpart_voice)
    val_dataset = MultimodalDS(df, audio_ds=val_audio_ds, gait_ds=val_gait_ds, dataset='znDataset')
    return val_dataset, df



def get_args():
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('true/false')

    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='mPower')
    parser.add_argument('--datasetpart_voice', type=str, default='')
    parser.add_argument('--datasetpart_walk', type=str, default='')
    parser.add_argument('--metadata_voice', type=str, default='')
    parser.add_argument('--metadata_walk', type=str, default='')
    parser.add_argument('--metadata_zn', type=str, default='')

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--accumulation_steps', type=int, default=None)

    parser.add_argument('--val_aggregation', type=str, default="avg", help="max, avg, '")

    parser.add_argument('--load_multi_model', type=str, default='')
    
    parser.add_argument('--data_preprocessed_audio', type=int, default=3)
    parser.add_argument('--data_preprocessed_gait', type=str2bool, default=True)

    parser.add_argument('--gpus', type=str, default='1', help="'0,1,2'")
    parser.add_argument('--seed', type=int, default=2025)

    parser.add_argument('--test_mPower', type=str2bool, default=True)
    parser.add_argument('--save_pred', type=str2bool, default=True)

    args = parser.parse_args()
    return args


def main():
    args = get_args()
    set_seed(args.seed)
    dataset = args.dataset
    datasetpart_voice = args.datasetpart_voice
    datasetpart_walk = args.datasetpart_walk
    batch_size = args.batch_size

    print(vars(args))

    gpu_list = args.gpus.split(',')
    num_gpus = len(gpu_list)
    if num_gpus > 1:
        print(f"\nDataParallel: using {num_gpus} GPUs: {gpu_list}. ")
        device_ids = [int(gpu_id) for gpu_id in gpu_list]
    device = torch.device(f"cuda:{gpu_list[0]}")

    metadata_voice = args.metadata_voice
    h5_path_voice = None
    metadata_walk = args.metadata_walk
    h5_path_walk = None
    df_path = None 
    df_split_path = None

    train_ds, val_ds, train_merged_df, val_merged_df = preprocessing(df_path, df_split_path, h5_path_voice, metadata_voice, datasetpart_voice,
        h5_path_walk, metadata_walk, datasetpart_walk, args=args)
    

    metadata_zn = args.metadata_zn
    h5_path_voice_zn = None
    datasetpart_voice_zn = 'Voice1'
    h5_path_walk_zn = None
    datasetpart_walk_zn = 'accelData'
    val_zn_ds, df = preprocessing_zn(metadata_zn, h5_path_voice=h5_path_voice_zn, datasetpart_voice=datasetpart_voice_zn, h5_path_walk=h5_path_walk_zn, datasetpart_walk=datasetpart_walk_zn)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    val_zn_dl = DataLoader(val_zn_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    myModel = MAGIC_PD()

    if args.load_multi_model:
        checkpoint = torch.load(args.load_multi_model, map_location=device)
        myModel.load_state_dict(checkpoint['model_state_dict'])

    if num_gpus > 1:
        myModel = nn.DataParallel(myModel, device_ids=device_ids)
    myModel = myModel.to(device)

    nowTime = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
    print(nowTime)

    myModel.eval()
    test(myModel, val_dl, val_zn_dl, device, nowTime, args)



if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        cleanup()
        sys.exit(0)