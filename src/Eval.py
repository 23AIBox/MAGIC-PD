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
import Dataset_voice
import Dataset_walk
import Model_multi8
import hybrid_audio_classifier as model
import Model_voice, Model_walk, Model_multi, Model_multi7
import signal
import sys
import gc
import Dataset_multi
from Dataset_voice import CappingSampler, SoundDS_Preprocessed2, ValidIndividualSampler, BalancedIndividualSampler, SoundDS, \
    SoundDS_Preprocessed
from Util import FocalLoss, calculate_metrics, inference, inference_multi, validate_aggregation, validate_aggregation_multi, validate_multi
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import warnings
import train_voice
import train_walk_zn_windows
import train_voice3_zn









warnings.filterwarnings("ignore", message="In 2.9, this function's implementation will be changed.*")
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*torchaudio\..*deprecated.*TorchCodec.*",
    module="torch_audiomentations|torchaudio"  # 可选，进一步限制模块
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
    print("🔁 正在清理资源...")
    torch.cuda.empty_cache()
    gc.collect()
    print("✅ 清理完成，安全退出。")


def handle_exit(sig, frame):
    print(f"⚠️ 接收到退出信号 {sig}，准备退出...")
    cleanup()
    sys.exit(0)


signal.signal(signal.SIGINT, handle_exit)  # Ctrl+C
signal.signal(signal.SIGTERM, handle_exit)  # kill 默认

if not torch.cuda.is_available():
    print("No GPU available, terminating the program.")
    sys.exit(1)


def set_seed(seed):
    """
    设置随机种子以确保结果可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 适用于多GPU
        # 确保cuDNN的确定性，可能会牺牲一些性能
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"🌱 随机种子已设置为: {seed}")


def print_model_structure(model, indent=0, skip_modules=("backbone",)):
    """
    递归地打印模型结构、模块名和参数量。
    可通过 skip_modules 指定要跳过展开的模块（例如 backbone）。
    """
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{' ' * indent}>> {model.__class__.__name__} (总参数: {total_params / 1e6:.2f}M)")

    # for name, module in model.named_children():
    #     # 计算子模块的参数
    #     module_params = sum(p.numel() for p in module.parameters())

    #     # 判断是否需要跳过
    #     if name in skip_modules:
    #         print(f"{' ' * (indent + 2)}- {name}: {module.__class__.__name__} (跳过，参数: {module_params / 1e6:.2f}M)")
    #         continue

    #     # 避免打印空的模块
    #     if not list(module.children()):
    #         print(f"{' ' * (indent + 2)}- {name}: {module.__class__.__name__} (参数: {module_params / 1e6:.2f}M)")
    #     else:
    #         # 递归打印
    #         print(f"{' ' * (indent + 2)}- {name}:")
    #         print_model_structure(module, indent + 4, skip_modules=skip_modules)


def test(model, val_dl, val_dl_zn, device, timeNow,args=None):
    criterion = nn.CrossEntropyLoss()
    # ============ 1、验证集 mPower 验证 ============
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

    # ============ 2、独立测试集 znDataset 验证 ============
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


def val_one(model, device):
    criterion = nn.CrossEntropyLoss()
    meta_voice = 'Data/Preprocessed/mPower/LabelVoice.csv'
    meta_walk = 'Data/Preprocessed/mPower/LabelWalk.csv'
    df_voice = pd.read_csv(meta_voice).rename(columns={"recordId": "recordId_audio", "age": "age_audio"})
    df_walk = pd.read_csv(meta_walk).rename(columns={"recordId": "recordId_gait", "age": "age_gait"})
    datasetpart_walk = 'accel_all'
    if datasetpart_walk == 'accel_all':
        columns = ["accel_walking_outbound.json.items",
                   "accel_walking_return.json.items",
                   "accel_walking_rest.json.items",
                   ]
        # 统计每行在这三列中非空值（非 NaN）的个数
        non_null_counts = df_walk[columns].notnull().sum(axis=1)
        df_walk = df_walk[non_null_counts > 1].copy()
    elif datasetpart_walk == 'accel_walking_outbound.json.items':
        df_walk = df_walk[df_walk['accel_walking_outbound.json.items'].notnull()].copy()
    elif datasetpart_walk == 'accel_walking_return.json.items':
        df_walk = df_walk[df_walk['accel_walking_return.json.items'].notnull()].copy()
    elif datasetpart_walk == 'accel_walking_rest.json.items':
        df_walk = df_walk[df_walk['accel_walking_rest.json.items'].notnull()].copy()

    ids = set(df_walk['healthCode'].tolist()) & set(df_voice['healthCode'].tolist())
    df_walk = df_walk[df_walk['healthCode'].isin(ids)].reset_index(drop=True)
    df_voice = df_voice[df_voice['healthCode'].isin(ids)].reset_index(drop=True)
    split_df = pd.read_csv("./Data/Preprocessed/mPower/Healthcodes_split.csv")
    def select_record(group):
        diag = group["label"].iloc[0]   # 假设同一 subjectID 诊断一致
        
        if diag == 0:
            # HC：保留最后一条
            return group.tail(1)
        elif diag == 1:
            # PD：优先选择 medTimepoint == 指定值 的最后一条
            target = group[group["medTimepoint"] == "Immediately before Parkinson medication"]
            if len(target) > 0:
                return target.tail(1)
            else:
                return group.tail(1)
    val_df_voice = df_voice[df_voice['healthCode'].isin(split_df[split_df['train']==0]['healthCode'])].sort_values(by='createdOn').reset_index(drop=True)
    voice_result_df = (
        val_df_voice
        .groupby("healthCode", group_keys=False)
        .apply(select_record)
        .reset_index(drop=True)
    )
    val_df_walk = df_walk[df_walk['healthCode'].isin(split_df[split_df['train']==0]['healthCode'])].sort_values(by='createdOn').reset_index(drop=True)
    walk_result_df = (
        val_df_walk
        .groupby("healthCode", group_keys=False)
        .apply(select_record)
        .reset_index(drop=True)
    )
    df_merged_val = pd.merge(walk_result_df, voice_result_df, on=['healthCode'], how='inner')
    val_merged_df = df_merged_val.rename(columns={"label_x": "label"})
    
    h5_path_voice = '/home/yhwu/mPower_my/Preprocessed/voicedata_spectrogram_aug_merged_new.h5'
    val_audio_ds = SoundDS_Preprocessed2(h5_path_voice, val_df_voice, '', is_val=True)
    
    h5_path_walk = '/home/yhwu/mPower_my/Preprocessed/WalkData_CWT.h5'
    path_h2l = "Data/Preprocessed/mPower/handle2len.csv"
    handle2len_df = pd.read_csv(path_h2l)
    val_gait_ds = Dataset_walk.SoundDS_Seq(h5_path_walk, val_df_walk, is_val=True, win_length=224, overlap=0.75, dataset='mPower', datasetpart='windows', handle2len_df=handle2len_df, original_sr=100, target_sr=40, augment_prob=0.4, crop_p=0.1)
    
    val_ds = Dataset_multi.MultimodalPDDataset2(val_merged_df, audio_ds=val_audio_ds, gait_ds=val_gait_ds, dataset='mPower')
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True, collate_fn=Dataset_multi.MultimodalPDDataset2.collate_fn)
    val_loss, val_acc ,val_auc, val_prauc, _, _, _, results_val = validate_aggregation_multi(model, val_dl, criterion, device, method='max', is_test=True)
    if results_val is not None:
        print("    mPower Dataset:")
        print(f'     Validation Loss: {val_loss:.5f}, Accuracy: {val_acc:.5f}')
        for method_name, (prelist, labelist, id_pre_dict, id_label_dict) in results_val.items():
            metrics = calculate_metrics(prelist, labelist)
            print(f"        {method_name}: ROC-AUC: {metrics['ROC-AUC']:.4f}, PR-AUC: {metrics['PR-AUC']:.4f}")
            break
    print(f'Validation Loss: {val_loss:.5f}, Accuracy: {val_acc:.5f}, Auc: {val_auc:.5f}, prauc: {val_prauc:.5f}')


def training(model, train_dl, val_dl, val_dl_zn, num_epochs, device, nowTime, freeze_backbone=False, accumulation_steps=None, args=None):
    print("\nTraining Begins")

    # 创建一个统一的访问器，无论是单卡还是多卡，都可以通过它访问原始模型
    model_to_access = model.module if isinstance(model, nn.DataParallel) else model

    if freeze_backbone:
        print("Freezing parameters...")
        if args.mm_model == "MultimodalPDClassifier" or args.mm_model == "MultimodalPDClassifier2" or args.mm_model == "MultimodalPDClassifier1" or args.mm_model == "MultimodalPDClassifier1_singleModal":
            # for param in model_to_access.audio_feature_extractor.backbone.parameters():
            #     param.requires_grad = False
            # for param in model_to_access.gait_feature_extractor.backbone.parameters():
            #     param.requires_grad = False
            for param in model_to_access.audio_feature_extractor.parameters():
                param.requires_grad = False
            for param in model_to_access.gait_feature_extractor.parameters():
                param.requires_grad = False
        elif args.mm_model == "MultimodalPDClassifier_Base" or args.mm_model == "MultimodalPDClassifier3":
            for param in model_to_access.audio_model.parameters():
                param.requires_grad = False
            for param in model_to_access.sensor_model.parameters():
                param.requires_grad = False
        
    else:
        print("Fine tuning...")
        if args.mm_model == "MultimodalPDClassifier_Base":
            for param in model_to_access.parameters():
                param.requires_grad = True
            
            # 先冻结两个子模型所有参数   
            for p in model_to_access.audio_model.parameters():
                p.requires_grad = False
            for p in model_to_access.sensor_model.parameters():
                p.requires_grad = False
            # 只解冻 transformer 模块的参数
            for p in model_to_access.audio_model.transformer.parameters():
                p.requires_grad = True
            for p in model_to_access.sensor_model.transformer.parameters():
                p.requires_grad = True

        else:                
            for param in model_to_access.parameters(): 
                param.requires_grad = True
            if args.mm_model == "MultimodalPDClassifier1" or args.mm_model == "MultimodalPDClassifier1_singleModal":
                for param in model_to_access.gait_feature_extractor.parameters():
                    param.requires_grad = False
            elif args.mm_model == "MultimodalPDClassifier3":
                # 解冻两个单模态模型的 transformer 部分
                for param in model_to_access.audio_model.parameters():
                    param.requires_grad = False
                for param in model_to_access.sensor_model.parameters():
                    param.requires_grad = False
                for param in model_to_access.audio_model.transformer.parameters():
                    param.requires_grad = True
                for param in model_to_access.sensor_model.transformer.parameters():
                    param.requires_grad = True
                
    num_trainable = sum(p.numel() for p in model_to_access.parameters() if p.requires_grad)
    num_total = sum(p.numel() for p in model_to_access.parameters())
    print(f"Trainable parameters: {num_trainable}/{num_total} ({100*num_trainable/num_total:.2f}%)")

    if accumulation_steps:
        print(f"Using gradient accumulation with steps: {accumulation_steps}")

    model.train()
    model = model.to(device)
    best_auc_max = 0
    best_auc_mean = 0
    criterion = nn.CrossEntropyLoss()
    scheduler = None

    if freeze_backbone:
        paras = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = torch.optim.Adam(paras, lr=5e-5, weight_decay=1e-3)
        # optimizer = torch.optim.AdamW(paras, lr=5e-4, weight_decay=1e-3)
        print(optimizer.defaults)
    else:
        if args.mm_model == "MultimodalPDClassifier" or args.mm_model == "MultimodalPDClassifier2" or args.mm_model == "MultimodalPDClassifier1" or args.mm_model == "MultimodalPDClassifier1_singleModal":
            # audio_backbone_params = list(model_to_access.audio_feature_extractor.backbone.parameters())
            # gait_backbone_params = list(model_to_access.gait_feature_extractor.backbone.parameters())
            audio_backbone_params = list(model_to_access.audio_feature_extractor.parameters())
            gait_backbone_params = list(model_to_access.gait_feature_extractor.parameters())
        elif args.mm_model == "MultimodalPDClassifier_Base" or args.mm_model == "MultimodalPDClassifier3":
            audio_backbone_params = list(filter(lambda p: p.requires_grad, model_to_access.audio_model.parameters()))
            gait_backbone_params = list(filter(lambda p: p.requires_grad, model_to_access.sensor_model.parameters()))

        backbone_params = audio_backbone_params + gait_backbone_params
        backbone_param_ids = set(id(p) for p in backbone_params)
        other_params = [p for p in model_to_access.parameters() if p.requires_grad and id(p) not in backbone_param_ids]
        paras = [
            {'params': backbone_params, 'lr': 5e-6},
            {'params': other_params, 'lr': 5e-6}
        ]
        # optimizer = torch.optim.Adam(paras, weight_decay=1e-3)
        optimizer = torch.optim.AdamW(paras, weight_decay=1e-3)
        for i, param_group in enumerate(optimizer.param_groups):
            print(f"Param group {i}:")
            print(
                f"  Learning rate: {param_group['lr']}, Weight decay: {param_group.get('weight_decay', 'Not specified')}, Number of parameters: {len(param_group['params'])}")

    optimizer.zero_grad()
    for epoch in range(num_epochs):
        start_time = time.time()
        running_loss = 0.0
        correct_prediction = 0
        total_prediction = 0

        for i, data in enumerate(train_dl):
            if len(data) == 3:
                inputs, labels, _ = data
                audio_data = inputs["audio"].to(device, non_blocking=True)
                gait_data, gait_mask = inputs["gait"]
                
            gait_data = gait_data.to(device, non_blocking=True)
            gait_mask = gait_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(audio_data, gait_data, gait_mask)

            loss = criterion(outputs, labels)
            running_loss += loss.item()
            if accumulation_steps:
                loss = loss / accumulation_steps
            loss.backward()
            if accumulation_steps:
                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_dl):
                    optimizer.step()
                    optimizer.zero_grad()
            else:
                optimizer.step()
                optimizer.zero_grad()

            _, prediction = torch.max(outputs, 1)
            correct_prediction += (prediction == labels).sum().item()
            total_prediction += prediction.shape[0]

        num_batches = len(train_dl)
        avg_loss = running_loss / num_batches
        acc = correct_prediction / total_prediction
        print(f'\nEpoch: {epoch} / {num_epochs}, Loss: {avg_loss:.5f}, Accuracy: {acc:.5f}')


        # ============ 验证集 mPower 验证 ============
        if args.val_mPower:
            results_val = None
            if args.val_aggregation:
                val_loss, val_acc ,val_auc, val_prauc, _, _, _, results_val = validate_aggregation_multi(model, val_dl, criterion, device, method=args.val_aggregation, is_test=True)
            else:
                val_loss, val_acc ,val_auc, val_prauc= validate_multi(model, val_dl, criterion, device=device)
            if results_val is not None:
                print("    mPower Dataset:")
                print(f'     Validation Loss: {val_loss:.5f}, Accuracy: {val_acc:.5f}')
                for method_name, (prelist, labelist, id_pre_dict, id_label_dict) in results_val.items():
                    metrics = calculate_metrics(prelist, labelist)
                    print(f"        {method_name}: ROC-AUC: {metrics['ROC-AUC']:.4f}, PR-AUC: {metrics['PR-AUC']:.4f}")
            else:
                print(f'     Validation Loss: {val_loss:.5f}, Accuracy: {val_acc:.5f}, Auc: {val_auc:.5f}, prauc: {val_prauc:.5f}')

        val_one(model, device)
        
        # ============ 独立测试集 znDataset 验证 ============
        save_flag = False
        results = inference_multi(model, val_dl_zn, device)
        print(f"    znDataset:")
        zn_auc_mean = 0
        zn_auc_max = 0
        for method_name, (prelist, labelist, id_pre_dict, id_label_dict) in results.items():
            metrics = calculate_metrics(prelist, labelist)
            print(f"        {method_name}: ROC-AUC: {metrics['ROC-AUC']:.4f}, PR-AUC: {metrics['PR-AUC']:.4f}")
            if method_name == "max":
                zn_auc_max = metrics['ROC-AUC']
            elif method_name == "avg":
                zn_auc_mean = metrics['ROC-AUC']
        
        if zn_auc_mean > best_auc_mean:
            best_auc_mean = zn_auc_mean
            print("     ✅Model improved(mean).")

        if zn_auc_max > best_auc_max:
            best_auc_max = zn_auc_max
            print("     ✅Model improved(max).")
            save_flag = True

        elapsed_time = time.time() - start_time
        print(f'     训练耗时 {int(elapsed_time // 60)}分钟')

        # 保存模型
        path_save = f"./output/Multi_model/{nowTime}"
        checkpoint = {
            'model_state_dict': model.state_dict() if not isinstance(model, nn.DataParallel) else model.module.state_dict(),
            # 'optimizer_state_dict': optimizer.state_dict(),
        }
        # if scheduler is not None:
        #     checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        os.makedirs(path_save, exist_ok=True)
        file_name = f"FreezeBackbone_{epoch}.pkl" if freeze_backbone else f"FineTuning_{epoch}.pkl"
        torch.save(checkpoint, f"{path_save}/{file_name}")
        
        if save_flag:
            save_flag = False
            file_name = f"FreezeBackbone_best_model.pkl" if freeze_backbone else f"FineTuning_best_model.pkl"
            torch.save(checkpoint, f"{path_save}/{file_name}")
            print("     ✅Model improved and saved.")
        if epoch == num_epochs - 1:
            file_name = f"FreezeBackbone_last_model.pkl" if freeze_backbone else f"FineTuning_last_model.pkl"
            torch.save(checkpoint, f"{path_save}/{file_name}")
            print("     ✅Model saved(last epoch).")

    print('Finished Training')


def preprocessing_voice(h5_path, metadata, datasetpart, use_adaptive_stft=True, data_preprocessed=True, args=None):
    # 划分训练集、验证集
    df = pd.read_csv(metadata)
    split_df = pd.read_csv("./Data/Preprocessed/mPower/Healthcodes_split.csv")
    train_df = df[df['healthCode'].isin(split_df[split_df['train'] == 1]['healthCode'])]
    val_df = df[df['healthCode'].isin(split_df[split_df['train'] == 0]['healthCode'])]

    print(f"Length of train_df: {len(train_df)}")
    print(f"Length of val_df: {len(val_df)}")
    train_count_0 = train_df[train_df['label'] == 0].shape[0]
    train_count_1 = train_df[train_df['label'] == 1].shape[0]
    val_count_0 = val_df[val_df['label'] == 0].shape[0]
    val_count_1 = val_df[val_df['label'] == 1].shape[0]
    print("checklabel:")
    print(f"train label 0:{train_count_0}")
    print(f"train label 1:{train_count_1}")
    print(f"test label 0:{val_count_0}")
    print(f"test label 1:{val_count_1}")
    unique_train_health_codes = train_df['healthCode'].nunique()
    unique_val_health_codes = val_df['healthCode'].nunique()
    print(f"Number of unique healthCodes in train_df: {unique_train_health_codes}")
    print(f"Number of unique healthCodes in val_df: {unique_val_health_codes}")
    tlabel_counts = train_df.drop_duplicates(subset='healthCode')['label'].value_counts()
    vlabel_counts = val_df.drop_duplicates(subset='healthCode')['label'].value_counts()

    tlabel_0_count = tlabel_counts.get(0, 0)
    tlabel_1_count = tlabel_counts.get(1, 0)
    print("train_indiv:")
    print(f"Number of unique healthCodes with label 0: {tlabel_0_count}")
    print(f"Number of unique healthCodes with label 1: {tlabel_1_count}")

    vlabel_0_count = vlabel_counts.get(0, 0)
    vlabel_1_count = vlabel_counts.get(1, 0)
    print("val_indiv:")
    print(f"Number of unique healthCodes with label 0: {vlabel_0_count}")
    print(f"Number of unique healthCodes with label 1: {vlabel_1_count}")

    if data_preprocessed==2 or data_preprocessed == 3:
        train_ds = SoundDS_Preprocessed2(h5_path, train_df, datasetpart, is_val=False)
        val_ds = SoundDS_Preprocessed2(h5_path, val_df, datasetpart, is_val=True)
        print("Audio sample shape:", val_ds[0][0].shape)
        del val_ds
        val_ds = SoundDS_Preprocessed2(h5_path, val_df, datasetpart, is_val=True)
    elif data_preprocessed==1:
        train_ds = SoundDS_Preprocessed(h5_path, train_df, datasetpart, is_val=False)
        val_ds = SoundDS_Preprocessed(h5_path, val_df, datasetpart, is_val=True)
    else:
        train_ds = SoundDS(h5_path, train_df, datasetpart, is_val=False, use_adaptive_stft=use_adaptive_stft)
        val_ds = SoundDS(h5_path, val_df, datasetpart, is_val=True, use_adaptive_stft=use_adaptive_stft)
    return train_ds, val_ds, train_df, val_df



def preprocessing_walk(h5_path,metadata,dataset, datasetpart, data_preprocessed=True, is_one=False, random_seed=3407, mode=1, args=None, return_wave=False):
    if mode == 0:
        df = pd.read_csv("./Data/Preprocessed/mPower/LabelWalk_all.csv")
        split_df = pd.read_csv("./Data/Preprocessed/mPower/Healthcodes_split.csv")
        train_df = df[df['healthCode'].isin(split_df[split_df['train']==1]['healthCode'])]
        
        df = pd.read_csv("./Data/Preprocessed/mPower/LabelWalk.csv")
        # split_df2 = pd.read_csv("./Data/Preprocessed/mPower/Healthcodes_split.csv")
        val_df = df[df['healthCode'].isin(split_df[split_df['train']==0]['healthCode'])]
    elif mode == 1:
        df = pd.read_csv("./Data/Preprocessed/mPower/LabelWalk.csv")
        split_df = pd.read_csv("./Data/Preprocessed/mPower/Healthcodes_split.csv")
        train_df = df[df['healthCode'].isin(split_df[split_df['train']==1]['healthCode'])]
        val_df = df[df['healthCode'].isin(split_df[split_df['train']==0]['healthCode'])]
    
    
    print(f"Length of train_df: {len(train_df)}")
    print(f"Length of val_df: {len(val_df)}")
    train_count_0 = train_df[train_df['label']==0].shape[0]
    train_count_1 = train_df[train_df['label']==1].shape[0]
    val_count_0 = val_df[val_df['label']==0].shape[0]
    val_count_1 = val_df[val_df['label']==1].shape[0]
    print("checklabel:")
    print(f"train label 0:{train_count_0}")
    print(f"train label 1:{train_count_1}")
    print(f"test label 0:{val_count_0}")
    print(f"test label 1:{val_count_1}")
    unique_train_health_codes = train_df['healthCode'].nunique()
    unique_val_health_codes = val_df['healthCode'].nunique()
    print(f"Number of unique healthCodes in train_df: {unique_train_health_codes}")
    print(f"Number of unique healthCodes in val_df: {unique_val_health_codes}")
    tlabel_counts = train_df.drop_duplicates(subset='healthCode')['label'].value_counts()
    vlabel_counts = val_df.drop_duplicates(subset='healthCode')['label'].value_counts()
    
    tlabel_0_count = tlabel_counts.get(0, 0)
    tlabel_1_count = tlabel_counts.get(1, 0)
    print("train_indiv:")
    print(f"Number of unique healthCodes with label 0: {tlabel_0_count}")
    print(f"Number of unique healthCodes with label 1: {tlabel_1_count}")
    
    vlabel_0_count = vlabel_counts.get(0, 0)
    vlabel_1_count = vlabel_counts.get(1, 0)
    print("val_indiv:")
    print(f"Number of unique healthCodes with label 0: {vlabel_0_count}")
    print(f"Number of unique healthCodes with label 1: {vlabel_1_count}")
    
    path_h2l = "Data/Preprocessed/mPower/handle2len.csv"
    handle2len_df = pd.read_csv(path_h2l)
    print(f"Loaded handle2len from {path_h2l}")
    
    
    if data_preprocessed:
        # train_ds = SoundDS_Preprocessed(h5_path, train_df, is_val=False,dataset=dataset, datasetpart=datasetpart)
        # print("mPower before split shape:", train_ds[0][0].shape)
        # del train_ds
        # train_ds = SoundDS_Preprocessed(h5_path, train_df, is_val=False, dataset=dataset, datasetpart=datasetpart)
        # val_ds = SoundDS_Preprocessed(h5_path, val_df, is_val=True, dataset=dataset, datasetpart=datasetpart)
        
        train_ds = Dataset_walk.SoundDS_Seq(h5_path, train_df, is_val=False, win_length=224, overlap=0.75, dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df, original_sr=100, target_sr=40, augment_prob=0.4, crop_p=0.1)
        print("mPower before split shape:", train_ds[0][0].shape)
        del train_ds
        train_ds = Dataset_walk.SoundDS_Seq(h5_path, train_df, is_val=False, win_length=224, overlap=0.75, dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df, original_sr=100, target_sr=40, augment_prob=0.4, crop_p=0.1)
        val_ds = Dataset_walk.SoundDS_Seq(h5_path, val_df, is_val=True, win_length=224, overlap=0.75, dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df, original_sr=100, target_sr=40, augment_prob=0.4, crop_p=0.1)
        print("mPower before split shape (val):", val_ds[0][0].shape)
        del val_ds
        val_ds = Dataset_walk.SoundDS_Seq(h5_path, val_df, is_val=True, win_length=224, overlap=0.75, dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df, original_sr=100, target_sr=40, augment_prob=0.4, crop_p=0.1)

    else:
        if args.model == "HybridSensorClassifier4_window":
            # 224 0.5 [33, 3, 222, 224] 89min 
            # 448 0.4 [14, 3, 230, 448] 42min
            # 475 0.2 [10, 3, 230, 475] 33分钟 18分钟
            # 224 0.1 [19, 3, 222, 224]        32分钟 (取消mPower val 10min，解冻 26min)
            # window_length=400
            # overlap=0.2
            window_length=224
            overlap=None
            overlap=0.75
            # window_count=10
            window_count=None
            if "outbound" in datasetpart:
                train_ds = Dataset_walk.SoundDS(h5_path, train_df, is_val=False,dataset=dataset, datasetpart="accel_walking_outbound.json.items", handle2len_df=handle2len_df)
            elif datasetpart == "accel_all2_split":
                train_ds = Dataset_walk.SoundDS(h5_path, train_df, is_val=False,dataset=dataset, datasetpart="accel_all", handle2len_df=handle2len_df)
            else:
                train_ds = Dataset_walk.SoundDS(h5_path, train_df, is_val=False,dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df)
            print("mPower before split shape:", train_ds[0][0].shape)
            del train_ds
            train_ds = Dataset_walk.SoundDS_Window(h5_path, train_df, is_val=False, dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df, window_length=window_length, overlap=overlap, window_count=window_count, return_wave=return_wave)
            print("Sample shape:", train_ds[0][0].shape) 
            del train_ds
            train_ds = Dataset_walk.SoundDS_Window(h5_path, train_df, is_val=False, dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df, window_length=window_length, overlap=overlap, window_count=window_count, return_wave=return_wave)
            val_ds = Dataset_walk.SoundDS_Window(h5_path, val_df, is_val=True, dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df, window_length=window_length, overlap=overlap, window_count=window_count, return_wave=return_wave)
        else:
            train_ds = Dataset_walk.SoundDS(h5_path, train_df, is_val=False,dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df)
            print("Sample shape:", train_ds[0][0].shape)
            del train_ds
            train_ds = Dataset_walk.SoundDS(h5_path, train_df, is_val=False,dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df)
            val_ds = Dataset_walk.SoundDS(h5_path, val_df, is_val=True,dataset=dataset, datasetpart=datasetpart, handle2len_df=handle2len_df)

    return train_ds, val_ds, train_df, val_df






def preprocessing(h5_path_voice, meta_voice, datasetpart_voice, h5_path_walk, meta_walk, datasetpart_walk,
                  use_adaptive_stft=True, data_preprocessed=True, random_seed=2025):
    def summary(df, title=""):
        print(f"--- {title} Summary ---")
        print(f"Length of df: {len(df)}")
        count_0 = df[df['label'] == 0].shape[0]
        count_1 = df[df['label'] == 1].shape[0]
        print(f"label 0:{count_0}")
        print(f"label 1:{count_1}")

        print("indiv:")
        unique_health_codes = df['healthCode'].nunique()
        print(f"Number of unique healthCodes: {unique_health_codes}")
        tlabel_counts = df.drop_duplicates(subset='healthCode')['label'].value_counts()
        tlabel_0_count = tlabel_counts.get(0, 0)
        tlabel_1_count = tlabel_counts.get(1, 0)
        print(f"Number of unique healthCodes with label 0: {tlabel_0_count}")
        print(f"Number of unique healthCodes with label 1: {tlabel_1_count}")
        print("-----------------------")

    def summary2(df, title=""):
        print(f"--- {title} Summary ---")
        print("indiv:")
        unique_health_codes = df['healthCode'].nunique()
        print(f"Number of unique healthCodes: {unique_health_codes}")
        tlabel_counts = df.drop_duplicates(subset='healthCode')['label'].value_counts()
        tlabel_0_count = tlabel_counts.get(0, 0)
        tlabel_1_count = tlabel_counts.get(1, 0)
        print(f"Number of unique healthCodes with label 0: {tlabel_0_count}")
        print(f"Number of unique healthCodes with label 1: {tlabel_1_count}")
        print("-----------------------")

    df_voice = pd.read_csv(meta_voice)
    df_walk = pd.read_csv(meta_walk)

    if datasetpart_walk == 'accel_all':
        columns = ["accel_walking_outbound.json.items",
                   "accel_walking_return.json.items",
                   "accel_walking_rest.json.items",
                   ]
        # 统计每行在这三列中非空值（非 NaN）的个数
        non_null_counts = df_walk[columns].notnull().sum(axis=1)
        df_walk = df_walk[non_null_counts > 1].copy()
    elif datasetpart_walk == 'accel_walking_outbound.json.items':
        df_walk = df_walk[df_walk['accel_walking_outbound.json.items'].notnull()].copy()
    elif datasetpart_walk == 'accel_walking_return.json.items':
        df_walk = df_walk[df_walk['accel_walking_return.json.items'].notnull()].copy()
    elif datasetpart_walk == 'accel_walking_rest.json.items':
        df_walk = df_walk[df_walk['accel_walking_rest.json.items'].notnull()].copy()

    ids = set(df_walk['healthCode'].tolist()) & set(df_voice['healthCode'].tolist())
    df_walk = df_walk[df_walk['healthCode'].isin(ids)].reset_index(drop=True)
    df_voice = df_voice[df_voice['healthCode'].isin(ids)].reset_index(drop=True)

    # 划分训练集、验证集
    summary(df_voice, title="Voice Data")
    summary(df_walk, title="Walk Data")

    # 1. 以 healthCode (参与者ID) 为主键进行分组
    #    我们假设同一个 healthCode 的 label 都是一样的
    participant_df = df_voice[['healthCode', 'label']].drop_duplicates().reset_index(drop=True)

    # 2. 为每个参与者创建一个记录列表
    audio_records_map = df_voice.groupby('healthCode')['filename'].apply(list).to_dict()
    gait_records_map = df_walk.groupby('healthCode')[datasetpart_walk].apply(list).to_dict()

    # 3. 将记录列表添加到 participant_df 中
    participant_df['audio_files'] = participant_df['healthCode'].map(audio_records_map)
    participant_df['gait_files'] = participant_df['healthCode'].map(gait_records_map)
    participant_df.reset_index(drop=True, inplace=True)

    split_df = pd.read_csv("./Data/Preprocessed/mPower/Healthcodes_split.csv")
    train_codes = split_df[split_df['train'] == 1]['healthCode'].tolist()
    val_codes = split_df[split_df['train'] == 0]['healthCode'].tolist()
    train_df = participant_df[participant_df['healthCode'].isin(train_codes)].reset_index(drop=True)
    val_df = participant_df[participant_df['healthCode'].isin(val_codes)].reset_index(drop=True)

    summary2(participant_df, title="Combined Data")
    summary2(train_df, title="Train Combined Data")
    summary2(val_df, title="Validation Combined Data")

    train_dataset = Dataset_multi.MultimodalPDDataset(train_df, h5_path_voice, h5_path_walk, is_val=False, use_adaptive_stft=use_adaptive_stft)
    val_dataset = Dataset_multi.MultimodalPDDataset(val_df, h5_path_voice, h5_path_walk, is_val=True, use_adaptive_stft=use_adaptive_stft)

    return train_dataset, val_dataset




def preprocessing2(h5_path_voice, meta_voice, datasetpart_voice, h5_path_walk, meta_walk, datasetpart_walk, 
                   use_adaptive_stft=True, args=None):
    def summary(df, title=""):
        print(f"--- {title} Summary ---")
        print(f"Length of df: {len(df)}")
        count_0 = df[df['label'] == 0].shape[0]
        count_1 = df[df['label'] == 1].shape[0]
        print(f"label 0:{count_0}")
        print(f"label 1:{count_1}")

        print("indiv:")
        unique_health_codes = df['healthCode'].nunique()
        print(f"Number of unique healthCodes: {unique_health_codes}")
        tlabel_counts = df.drop_duplicates(subset='healthCode')['label'].value_counts()
        tlabel_0_count = tlabel_counts.get(0, 0)
        tlabel_1_count = tlabel_counts.get(1, 0)
        print(f"Number of unique healthCodes with label 0: {tlabel_0_count}")
        print(f"Number of unique healthCodes with label 1: {tlabel_1_count}")
        print("-----------------------")


    df_voice = pd.read_csv(meta_voice).rename(columns={"recordId": "recordId_audio", "age": "age_audio"})
    df_walk = pd.read_csv(meta_walk).rename(columns={"recordId": "recordId_gait", "age": "age_gait"})
    

    if datasetpart_walk == 'accel_all':
        columns = ["accel_walking_outbound.json.items",
                   "accel_walking_return.json.items",
                   "accel_walking_rest.json.items",
                   ]
        # 统计每行在这三列中非空值（非 NaN）的个数
        non_null_counts = df_walk[columns].notnull().sum(axis=1)
        df_walk = df_walk[non_null_counts > 1].copy()
    elif datasetpart_walk == 'accel_walking_outbound.json.items':
        df_walk = df_walk[df_walk['accel_walking_outbound.json.items'].notnull()].copy()
    elif datasetpart_walk == 'accel_walking_return.json.items':
        df_walk = df_walk[df_walk['accel_walking_return.json.items'].notnull()].copy()
    elif datasetpart_walk == 'accel_walking_rest.json.items':
        df_walk = df_walk[df_walk['accel_walking_rest.json.items'].notnull()].copy()

    ids = set(df_walk['healthCode'].tolist()) & set(df_voice['healthCode'].tolist())
    df_walk = df_walk[df_walk['healthCode'].isin(ids)].reset_index(drop=True)
    df_voice = df_voice[df_voice['healthCode'].isin(ids)].reset_index(drop=True)

    # 划分训练集、验证集
    summary(df_voice, title="Voice Data")
    summary(df_walk, title="Walk Data")

    df_merged = pd.merge(df_walk, df_voice, on=['healthCode', 'createdOn', 'medTimepoint'], how='inner')
    df_merged = df_merged.rename(columns={"label_x": "label"})
    split_df = pd.read_csv("./Data/Preprocessed/mPower/Healthcodes_split.csv")
    train_merged_df = df_merged[df_merged['healthCode'].isin(split_df[split_df['train']==1]['healthCode'])]
    val_merged_df = df_merged[df_merged['healthCode'].isin(split_df[split_df['train']==0]['healthCode'])]
    print(f"================================= mPower ==================================================")
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Multimodal Data (mPower) <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    print(f"===========================================================================================")
    summary(df_merged, title="Combined Data")
    summary(train_merged_df, title="Train Combined Data")

    summary(val_merged_df, title="Validation Combined Data")
    
    
    
    print(f"===========================================================================================")
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Voice Data (mPower) <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    print(f"===========================================================================================")
    train_audio_ds, val_audio_ds, train_audio_df, val_audio_df = preprocessing_voice(h5_path_voice, meta_voice, datasetpart_voice, data_preprocessed=args.data_preprocessed_audio, use_adaptive_stft=use_adaptive_stft, args=args)
    print(f"===========================================================================================")
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Walk Data (mPower) <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    print(f"===========================================================================================")
    train_gait_ds, val_gait_ds, train_gait_df, val_gait_df = preprocessing_walk(h5_path_walk, meta_walk, "mPower", datasetpart_walk,data_preprocessed=args.data_preprocessed_gait ,args=args)
    
    
    train_dataset = Dataset_multi.MultimodalPDDataset2(train_merged_df, audio_ds=train_audio_ds, gait_ds=train_gait_ds, dataset='mPower')
    val_dataset = Dataset_multi.MultimodalPDDataset2(val_merged_df, audio_ds=val_audio_ds, gait_ds=val_gait_ds, dataset='mPower')

    return train_dataset, val_dataset, train_merged_df, val_merged_df



def preprocessing_zn(metadata, h5_path_voice, datasetpart_voice, h5_path_walk, datasetpart_walk, use_adaptive_stft=True, args=None):

    def summary(df, title=""):
        print(f"--- {title} Summary ---")
        print(f"Length of df: {len(df)}")
        count_0 = df[df['label'] == 0].shape[0]
        count_1 = df[df['label'] == 1].shape[0]
        print(f"label 0:{count_0}")
        print(f"label 1:{count_1}")

        print("indiv:")
        unique_health_codes = df['name'].nunique()
        print(f"Number of unique healthCodes: {unique_health_codes}")
        tlabel_counts = df.drop_duplicates(subset='name')['label'].value_counts()
        tlabel_0_count = tlabel_counts.get(0, 0)
        tlabel_1_count = tlabel_counts.get(1, 0)
        print(f"Number of unique healthCodes with label 0: {tlabel_0_count}")
        print(f"Number of unique healthCodes with label 1: {tlabel_1_count}")
        print("-----------------------")

    df = pd.read_csv(metadata)
    df = df.dropna(subset=['Voice1', 'acc_all'])
    print(f"================================= znDataset ===============================================")
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Multimodal Data (znDataset) <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    print(f"===========================================================================================")
    summary(df, title="Combined Data")
    
    print(f"===========================================================================================")
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Voice Data (znDataset) <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    print(f"===========================================================================================")
    val_audio_ds, val_audio_df = train_voice3_zn.preprocessing_zn(h5_path=h5_path_voice, metadata=metadata, datasetpart=datasetpart_voice, use_adaptive_stft=use_adaptive_stft, args=args,  data_preprocessed=args.data_preprocessed_audio)
    
    print(f"===========================================================================================")
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Walk Data (znDataset) <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    print(f"===========================================================================================")
    val_gait_ds, val_gait_df = train_walk_zn_windows.preprocessing_zn(h5_path=h5_path_walk, metadata=metadata, dataset='znDataset',datasetpart=datasetpart_voice,data_preprocessed=args.data_preprocessed_gait, args=args)
    val_dataset = Dataset_multi.MultimodalPDDataset2(df, audio_ds=val_audio_ds, gait_ds=val_gait_ds, dataset='znDataset')
    print(f"===========================================================================================")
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
            raise argparse.ArgumentTypeError('布尔值应为 true/false')

    parser = argparse.ArgumentParser()

    # 训练参数
    parser.add_argument('--dataset', type=str, default='mPower')
    parser.add_argument('--datasetpart_voice', type=str, default='Voice1', help=' , Voice1, Voice2')
    parser.add_argument('--datasetpart_walk', type=str, default='windows')
    parser.add_argument('--model_voice', type=str, default='HybridAudioClassifier3')
    parser.add_argument('--model_walk', type=str, default='HybridSensorClassifier4_window', help="HybridSensorClassifier4_window, HybridSensorClassifier3")

    parser.add_argument('--use_adaptive_stft', type=str2bool, default=True)

    parser.add_argument('--freeze_backbone', type=str2bool, default=True)
    parser.add_argument('--val_mPower', type=str2bool, default=True)
    
    parser.add_argument('--epochs1', type=int, default=50)
    parser.add_argument('--epochs2', type=int, default=100)

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--accumulation_steps', type=int, default=None)

    parser.add_argument('--sample', type=str, default="capping", help="capping, None")
    parser.add_argument('--val_aggregation', type=str, default="avg", help="max, avg, 空字符串")
    # model_path = 'output/Voice_model/2025-09-03-23:51:31/FineTuning_best_model.pkl' # logv50
    # model_path = 'output/Voice_model/2025-09-04-10:57:15/FineTuning_best_model.pkl' # logv51
    # model_path = "output/Voice_model/2025-09-08-16:02:43/FineTuning_best_model.pkl"  # logv53
    # model_path = "output/Voice_model/2025-11-03-09:16:29/FineTuning_best_model.pkl"  # logv3.1
    model_path = "output/Voice_model/2025-12-31-14:50:06/FineTuning_best_model.pkl"  # logv13.1_zn_heal
    parser.add_argument('--load_voice_model', type=str, default=model_path)

    # model_path = "output/Walk_model/2025-09-03-17:38:44/FineTuning_best_model.pkl" # logw7
    # model_path = "output/Walk_model/2025-09-04-23:37:28/FineTuning_best_model.pkl" # logw9
    # model_path = "output/Walk_model/2025-09-09-23:08:51/FineTuning_best_model.pkl"  # logw11
    # model_path = "output/Walk_model/2025-11-30-23:32:29/FreezeBackbone_98.pkl"  # logw48_zn
    # model_path = "output/Walk_model/2025-11-30-23:32:29/FreezeBackbone_97.pkl"  # logw48_zn
    # model_path = "output/Walk_model/2026-01-09-17:04:19/FreezeBackbone_72.pkl"  # logw59zn
    # model_path = "output/Walk_model/2026-01-09-17:09:16/FineTuning_52.pkl"  # logw60zn avg: ROC-AUC: 0.8873 0.5897
    model_path = "output/Walk_model/2026-01-09-17:09:16/FineTuning_25.pkl"  # logw60zn avg: ROC-AUC: 0.8611 0.7205
    
    parser.add_argument('--load_walk_model', type=str, default=model_path)

    # model_path = "output/Multi_model/2025-12-26-17:31:38/FreezeBackbone_last_model.pkl"
    # model_path = "output/Multi_model/2026-01-03-15:08:08/FreezeBackbone_46.pkl" # log_mm_zn22
    model_path = "output/Multi_model/2026-01-12-14:56:33/FreezeBackbone_49.pkl" # log_mm_zn32
    # model_path = None
    parser.add_argument('--load_multi_model', type=str, default=model_path)
    parser.add_argument('--mm_model', type=str, default="MultimodalPDClassifier3", help="MultimodalPDClassifier, MultimodalPDClassifier_Base, MultimodalPDClassifier2, MultimodalPDClassifier1,MultimodalPDClassifier3, MultimodalPDClassifier1_singleModal")
    

    parser.add_argument('--data_preprocessed_audio', type=int, default=3)
    parser.add_argument('--data_preprocessed_gait', type=str2bool, default=True)

    parser.add_argument('--gpus', type=str, default='1', help="使用的GPU编号，多个用逗号分隔，如 '0,1,2'，其中排在第一位的GPU ID为主卡")
    parser.add_argument('--seed', type=int, default=2025, help='用于复现性的随机种子')

    parser.add_argument('--test_mode', type=str2bool, default=True, help="切换为测试模式")
    parser.add_argument('--test_mPower', type=str2bool, default=True, help="在测试模式下，是否使用mPower进行测试")
    parser.add_argument('--save_pred', type=str2bool, default=True, help="在测试模式下，是否保存预测结果")
    
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    set_seed(args.seed)
    dataset = args.dataset
    datasetpart_voice = args.datasetpart_voice
    datasetpart_walk = args.datasetpart_walk
    batch_size = args.batch_size
    use_adaptive_stft = args.use_adaptive_stft
    print(vars(args))

    gpu_list = args.gpus.split(',')
    num_gpus = len(gpu_list)
    if num_gpus > 1:
        print(f"\nDataParallel: using {num_gpus} GPUs: {gpu_list}. ")
        device_ids = [int(gpu_id) for gpu_id in gpu_list]
    device = torch.device(f"cuda:{gpu_list[0]}")
    # ====================== 数据集 =======================
    # 语音数据
    # mPower 数据集
    metadata_voice = 'Data/Preprocessed/mPower/LabelVoice.csv'
    h5_path_voice = None
    if args.data_preprocessed_audio == 2:
        h5_path_voice = '/home/yhwu/mPower_my/Preprocessed/voicedata_spectrogram_aug_merged.h5'
    elif args.data_preprocessed_audio == 1:
        h5_path_voice = '/home/yhwu/mPower_my/Preprocessed/voicedata_spectrogram.h5'
    elif args.data_preprocessed_audio == 3:
        h5_path_voice = '/home/yhwu/mPower_my/Preprocessed/voicedata_spectrogram_aug_merged_new.h5'
    else:
        h5_path_voice = '/home/yhwu/mPower_my/HDF5/VoiceData.h5'
    datasetpart_voice = ''
    

    # 步态数据
    # mPower 数据集
    metadata_walk = 'Data/Preprocessed/mPower/LabelWalk.csv'
    # h5_path_walk = '/home/yhwu/mPower_my/HDF5/WalkData.h5'
    h5_path_walk = '/home/yhwu/mPower_my/Preprocessed/WalkData_CWT.h5'
    if 'outbound' in datasetpart_walk:
        datasetpart_walk = "accel_walking_outbound.json.items"
    elif 'return' in datasetpart_walk:
        datasetpart_walk = "accel_walking_return.json.items"
    elif 'rest' in datasetpart_walk:
        datasetpart_walk = "accel_walking_rest.json.items"

    train_ds, val_ds, train_merged_df, val_merged_df = preprocessing2(h5_path_voice, metadata_voice, datasetpart_voice,
        h5_path_walk, metadata_walk, datasetpart_walk,
        use_adaptive_stft=use_adaptive_stft, args=args)
    
    # zn-dataset 数据集
    metadata_zn = './Data/Preprocessed/znDataset/label.csv'
    # metadata_zn = 'Data/Preprocessed/znDataset/label_25_10_15.csv'
    h5_path_voice_zn = '/home/yhwu/znDataset_tf/HDF5/VoiceData.h5'
    datasetpart_voice_zn = 'Voice1'
    if args.data_preprocessed_audio == 3:
        h5_path_voice_zn = '/home/yhwu/znDataset_tf/Preprocessed/voicedata_spectrogram_aug_new.h5'
    h5_path_walk_zn = '/home/yhwu/znDataset_tf/Preprocessed/WalkData_CWT_zn.h5'
    datasetpart_walk_zn = 'accelData'
    val_zn_ds, df = preprocessing_zn(metadata_zn, h5_path_voice=h5_path_voice_zn, datasetpart_voice=datasetpart_voice_zn, 
                                                  h5_path_walk=h5_path_walk_zn, datasetpart_walk=datasetpart_walk_zn,
                                    use_adaptive_stft=use_adaptive_stft, args=args)
    print(f"Train Dataset Size: {len(train_ds)}, Validation Dataset Size: {len(val_ds)}")
    print(f"Using {'Adaptive STFT' if use_adaptive_stft else 'Original STFT'}")
    if args.sample == 'capping':
        print(f"\nUsing CappingSampler...")
        train_sampler = CappingSampler(train_merged_df, 3)
        train_dl = DataLoader(train_ds, sampler=train_sampler, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=Dataset_multi.MultimodalPDDataset2.collate_fn)
        val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=Dataset_multi.MultimodalPDDataset2.collate_fn)
        val_zn_dl = DataLoader(val_zn_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=Dataset_multi.MultimodalPDDataset2.collate_fn)
    else:
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=Dataset_multi.MultimodalPDDataset2.collate_fn)
        val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=Dataset_multi.MultimodalPDDataset2.collate_fn)
        val_zn_dl = DataLoader(val_zn_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=Dataset_multi.MultimodalPDDataset2.collate_fn)

    # ====================== 模型 =======================
    # 语音模型
    # audio_model = Model_voice.HybridAudioClassifier3(num_classes=2, base_model='resnext101_32x8d')
    audio_model = Model_voice.HybridAudioClassifier3_2(num_classes=2, base_model='EfficientNet-B0', block_height=256, block_width=256, overlap_ratio=0.5)
    if args.load_voice_model:
        checkpoint = torch.load(args.load_voice_model, map_location=device)
        audio_model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded: {args.load_voice_model}.")
    
    # 步态模型
    if args.model_walk == "HybridSensorClassifier3":
        gait_model = Model_walk.HybridSensorClassifier3(num_classes=2, base_model='resnext', block_height=254, block_width=475, overlap_ratio=0.2)
    elif args.model_walk == "HybridSensorClassifier4_window":
        gait_model = Model_walk.HybridSensorClassifier4_window(num_classes=2, base_model='resnext', pos_embedding_enable=True)
    if args.load_walk_model:
        checkpoint = torch.load(args.load_walk_model, map_location=device)
        gait_model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded: {args.load_walk_model}.")

    # 多模态模型
    if args.mm_model == "MultimodalPDClassifier":
        myModel = Model_multi.MultimodalPDClassifier(audio_model, gait_model)
    elif args.mm_model == "MultimodalPDClassifier_Base":
        myModel = Model_multi.MultimodalPDClassifier_Base(audio_model, gait_model)
    elif args.mm_model == "MultimodalPDClassifier2":
        myModel = Model_multi.MultimodalPDClassifier2(audio_model, gait_model)
    elif args.mm_model == "MultimodalPDClassifier1":
        # myModel = Model_multi7.MultimodalPDClassifier1()
        myModel = Model_multi8.MultimodalPDClassifier1(audio_model, gait_model, audio_model_backbone='EfficientNet-B0', gait_model_backbone="resnext", block_height=256, block_width=256, overlap_ratio=0.5)
    elif args.mm_model == "MultimodalPDClassifier1_singleModal":
        myModel = Model_multi7.MultimodalPDClassifier1_singleModal(audio_dropout_rate=True, gait_dropout_rate=False)
    elif args.mm_model == "MultimodalPDClassifier3":
        myModel = Model_multi7.MultimodalPDClassifier3(audio_model, gait_model)
    
    if args.load_multi_model:
        checkpoint = torch.load(args.load_multi_model, map_location=device)
        myModel.load_state_dict(checkpoint['model_state_dict'])
        print(f"Multi model loaded: {args.load_multi_model}.")


    print("\n模型结构：")
    print_model_structure(myModel)

    if num_gpus > 1:
        myModel = nn.DataParallel(myModel, device_ids=device_ids)
    myModel = myModel.to(device)

    nowTime = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
    print(nowTime)
    start_time = time.time()
    # ====================== 训练 =======================
    if not args.test_mode:
        myModel.train()
        if args.freeze_backbone:
            training(myModel, train_dl, val_dl, val_zn_dl, args.epochs1, device, nowTime=nowTime, freeze_backbone=True,
                    accumulation_steps=args.accumulation_steps, args=args)
        training(myModel, train_dl, val_dl, val_zn_dl, args.epochs2, device, nowTime=nowTime,
                accumulation_steps=args.accumulation_steps, args=args)
    else:
        myModel.eval()
        test(myModel, val_dl, val_zn_dl, device, nowTime, args)

    elapsed_time = time.time() - start_time
    print(f'训练耗时 {int(elapsed_time // 3600)}小时 {int((elapsed_time % 3600) // 60)}分钟')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        cleanup()
        sys.exit(0)