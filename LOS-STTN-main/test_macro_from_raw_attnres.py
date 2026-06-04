# -*- coding: utf-8 -*-
"""
直接从原始 PEMS08/pems08.npz 的 data 生成测试样本并评估 LOS 分类性能
不依赖 prepareData 生成好的监督学习 .npz 文件

当前通道定义（已确认）：
channel 0 = flow
channel 1 = occupancy
channel 2 = speed
channel 3 = LOS

当前模型 FS_STTransformer_AttnRes 实际只使用：
- flow  = channel 0
- speed = channel 2

这份代码默认“严格复现你当前 prepareData 的处理逻辑”：
1) 从原始 data 中滑窗生成样本
2) 先生成 all_samples，再按 6:2:2 划分 train/val/test
3) 只对 x 做标准化
4) 用 test 集评估 LOS（channel 3）

如果你以后想改成“先按时间切分、再滑窗”，我可以再给你一版。
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    accuracy_score
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'lib'))

try:
    from lib.utils_res import get_adjacency_matrix
except Exception:
    from lib.utils import get_adjacency_matrix

from FS_STTransformer_AttnRes import FS_ST_Transformer


# =========================================================
# 1. 与 prepareData 一致的滑窗函数
# =========================================================
def search_data(sequence_length, num_of_depend, label_start_idx,
                num_for_predict, units, points_per_hour):
    if points_per_hour <= 0:
        raise ValueError("points_per_hour should be greater than 0!")

    if label_start_idx + num_for_predict > sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = label_start_idx - points_per_hour * units * i
        end_idx = start_idx + num_for_predict
        if start_idx >= 0:
            x_idx.append((start_idx, end_idx))
        else:
            return None

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]


def get_sample_indices(data_sequence, num_of_weeks, num_of_days, num_of_hours,
                       label_start_idx, num_for_predict, points_per_hour=12):
    """
    data_sequence: (L, N, F)
    返回:
        week_sample/day_sample/hour_sample: (T, N, F)
        target: (T_out, N, F)
    """
    week_sample, day_sample, hour_sample = None, None, None

    if label_start_idx + num_for_predict > data_sequence.shape[0]:
        return week_sample, day_sample, hour_sample, None

    if num_of_weeks > 0:
        week_indices = search_data(
            data_sequence.shape[0], num_of_weeks,
            label_start_idx, num_for_predict,
            7 * 24, points_per_hour
        )
        if not week_indices:
            return None, None, None, None

        week_sample = np.concatenate([data_sequence[i:j] for i, j in week_indices], axis=0)

    if num_of_days > 0:
        day_indices = search_data(
            data_sequence.shape[0], num_of_days,
            label_start_idx, num_for_predict,
            24, points_per_hour
        )
        if not day_indices:
            return None, None, None, None

        day_sample = np.concatenate([data_sequence[i:j] for i, j in day_indices], axis=0)

    if num_of_hours > 0:
        hour_indices = search_data(
            data_sequence.shape[0], num_of_hours,
            label_start_idx, num_for_predict,
            1, points_per_hour
        )
        if not hour_indices:
            return None, None, None, None

        hour_sample = np.concatenate([data_sequence[i:j] for i, j in hour_indices], axis=0)

    target = data_sequence[label_start_idx: label_start_idx + num_for_predict]
    return week_sample, day_sample, hour_sample, target


# =========================================================
# 2. 在线构造与 prepareData 一致的数据集
# =========================================================
def normalization(train, val, test):
    """
    train, val, test: (B, N, F, T)
    """
    assert train.shape[1:] == val.shape[1:] and val.shape[1:] == test.shape[1:]

    mean = train.mean(axis=(0, 1, 3), keepdims=True)
    std = train.std(axis=(0, 1, 3), keepdims=True)
    std = np.where(std == 0, 1.0, std)

    def normalize(x):
        return (x - mean) / std

    train_norm = normalize(train)
    val_norm = normalize(val)
    test_norm = normalize(test)

    return {'_mean': mean, '_std': std}, train_norm, val_norm, test_norm


def build_dataset_from_raw(
    raw_npz_path,
    num_of_weeks,
    num_of_days,
    num_of_hours,
    num_for_predict,
    points_per_hour=12
):
    """
    严格复现你当前 prepareData 的处理顺序：
    先 all_samples，再 6:2:2 切分，再标准化 x
    """
    obj = np.load(raw_npz_path)
    data_seq = obj['data']  # (L, N, F)

    print("raw data shape:", data_seq.shape)
    print("raw data dtype:", data_seq.dtype)

    all_samples = []

    for idx in range(data_seq.shape[0]):
        sample = get_sample_indices(
            data_seq,
            num_of_weeks,
            num_of_days,
            num_of_hours,
            idx,
            num_for_predict,
            points_per_hour
        )

        if ((sample[0] is None) and (sample[1] is None) and (sample[2] is None)):
            continue

        week_sample, day_sample, hour_sample, target = sample

        current_sample = []

        if num_of_weeks > 0:
            week_sample = np.expand_dims(week_sample, axis=0).transpose((0, 2, 3, 1))  # (1,N,F,T)
            current_sample.append(week_sample)

        if num_of_days > 0:
            day_sample = np.expand_dims(day_sample, axis=0).transpose((0, 2, 3, 1))
            current_sample.append(day_sample)

        if num_of_hours > 0:
            hour_sample = np.expand_dims(hour_sample, axis=0).transpose((0, 2, 3, 1))
            current_sample.append(hour_sample)

        target = np.expand_dims(target, axis=0).transpose((0, 2, 3, 1))  # (1,N,F,T_out)
        current_sample.append(target)

        time_sample = np.expand_dims(np.array([idx]), axis=0)  # (1,1)
        current_sample.append(time_sample)

        all_samples.append(current_sample)

    split_line1 = int(len(all_samples) * 0.6)
    split_line2 = int(len(all_samples) * 0.8)

    training_set = [np.concatenate(i, axis=0) for i in zip(*all_samples[:split_line1])]
    validation_set = [np.concatenate(i, axis=0) for i in zip(*all_samples[split_line1: split_line2])]
    testing_set = [np.concatenate(i, axis=0) for i in zip(*all_samples[split_line2:])]

    # x
    train_x = np.concatenate(training_set[:-2], axis=-1)  # (B,N,F,T')
    val_x = np.concatenate(validation_set[:-2], axis=-1)
    test_x = np.concatenate(testing_set[:-2], axis=-1)

    # target
    train_target = training_set[-2]  # (B,N,F,T_out)
    val_target = validation_set[-2]
    test_target = testing_set[-2]

    # timestamp
    train_timestamp = training_set[-1]
    val_timestamp = validation_set[-1]
    test_timestamp = testing_set[-1]

    # normalize x only
    stats, train_x_norm, val_x_norm, test_x_norm = normalization(train_x, val_x, test_x)

    all_data = {
        'train': {
            'x': train_x_norm.astype(np.float32),
            'target': train_target.astype(np.float32),
            'timestamp': train_timestamp,
        },
        'val': {
            'x': val_x_norm.astype(np.float32),
            'target': val_target.astype(np.float32),
            'timestamp': val_timestamp,
        },
        'test': {
            'x': test_x_norm.astype(np.float32),
            'target': test_target.astype(np.float32),
            'timestamp': test_timestamp,
        },
        'stats': {
            '_mean': stats['_mean'].astype(np.float32),
            '_std': stats['_std'].astype(np.float32),
        }
    }

    print('train x:', all_data['train']['x'].shape)
    print('train target:', all_data['train']['target'].shape)
    print('val x:', all_data['val']['x'].shape)
    print('val target:', all_data['val']['target'].shape)
    print('test x:', all_data['test']['x'].shape)
    print('test target:', all_data['test']['target'].shape)
    print('mean shape:', all_data['stats']['_mean'].shape)
    print('std shape:', all_data['stats']['_std'].shape)

    return all_data


# =========================================================
# 3. Dataset / DataLoader
# =========================================================
class TrafficDataset(Dataset):
    def __init__(self, x, target):
        self.x = torch.from_numpy(x).float()
        self.target = torch.from_numpy(target).float()

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.target[idx]


def build_dataloaders_from_raw(
    raw_npz_path,
    num_of_weeks,
    num_of_days,
    num_of_hours,
    num_for_predict,
    points_per_hour,
    batch_size
):
    all_data = build_dataset_from_raw(
        raw_npz_path=raw_npz_path,
        num_of_weeks=num_of_weeks,
        num_of_days=num_of_days,
        num_of_hours=num_of_hours,
        num_for_predict=num_for_predict,
        points_per_hour=points_per_hour
    )

    train_dataset = TrafficDataset(all_data['train']['x'], all_data['train']['target'])
    val_dataset = TrafficDataset(all_data['val']['x'], all_data['val']['target'])
    test_dataset = TrafficDataset(all_data['test']['x'], all_data['test']['target'])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    train_target_tensor = torch.from_numpy(all_data['train']['target']).float()
    val_target_tensor = torch.from_numpy(all_data['val']['target']).float()
    test_target_tensor = torch.from_numpy(all_data['test']['target']).float()

    _mean = torch.from_numpy(all_data['stats']['_mean']).float()
    _std = torch.from_numpy(all_data['stats']['_std']).float()

    return (
        train_loader, train_target_tensor,
        val_loader, val_target_tensor,
        test_loader, test_target_tensor,
        _mean, _std
    )


# =========================================================
# 4. 评估函数
# =========================================================
def safe_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def compute_cls_metrics(y_true, y_pred, labels):
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred,
        labels=labels,
        average='macro',
        zero_division=0
    )

    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred,
        labels=labels,
        average='weighted',
        zero_division=0
    )

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": float(acc),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": cm.tolist(),
    }


def predict_and_save_results_my(
    net,
    data_loader,
    data_target_tensor,
    global_step,
    params_path,
    data_type,
    fixed_labels=None,
    target_channel=3
):
    if fixed_labels is None:
        fixed_labels = [0, 1, 2, 3, 4, 5]

    net.eval()

    with torch.no_grad():
        data_target_tensor = data_target_tensor.cpu().numpy()
        loader_length = len(data_loader)

        flow_input = []
        occupancy_input = []
        speed_input = []
        los_hist_input = []

        integration_prediction = []

        first_batch_logged = False

        for batch_index, batch_data in enumerate(data_loader):
            encoder_inputs, labels = batch_data

            if not first_batch_logged:
                print("\n================ Model / Batch Diagnosis ================\n")
                print('encoder_inputs.shape:', tuple(encoder_inputs.shape))
                print('labels.shape:        ', tuple(labels.shape))
                print('target_channel:      ', target_channel)
                first_batch_logged = True

            flow_input.append(encoder_inputs[:, :, 0, :].cpu().numpy())
            occupancy_input.append(encoder_inputs[:, :, 1, :].cpu().numpy())
            speed_input.append(encoder_inputs[:, :, 2, :].cpu().numpy())
            los_hist_input.append(encoder_inputs[:, :, 3, :].cpu().numpy())

            encoder_inputs = encoder_inputs.to(device)          # (B,N,F,T)
            logits = net(encoder_inputs.permute(0, 2, 1, 3))   # -> (B,6,N,T)

            if batch_index == 0:
                print('logits.shape:        ', tuple(logits.shape))
                print('num_classes from model:', logits.shape[1])

            pred = torch.max(F.softmax(logits, dim=1), 1)[1]    # (B,N,T)
            integration_prediction.append(pred.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print('predicting data set batch %s / %s' % (batch_index + 1, loader_length))

        flow_input = np.concatenate(flow_input, 0)
        occupancy_input = np.concatenate(occupancy_input, 0)
        speed_input = np.concatenate(speed_input, 0)
        los_hist_input = np.concatenate(los_hist_input, 0)
        integration_prediction = np.concatenate(integration_prediction, 0)

        print('flow_input:', flow_input.shape)
        print('occupancy_input:', occupancy_input.shape)
        print('speed_input:', speed_input.shape)
        print('los_hist_input:', los_hist_input.shape)
        print('integration_prediction:', integration_prediction.shape)
        print('data_target_tensor:', data_target_tensor.shape)

        los_target_all = data_target_tensor[:, :, target_channel, :].astype(np.int64)

        print("\n================ Label Space ================\n")
        print("unique targets:", np.unique(los_target_all))
        print("unique preds:  ", np.unique(integration_prediction))
        print("labels used:   ", fixed_labels)

        output_filename = os.path.join(
            params_path,
            f'output_epoch_{global_step}_{data_type}_from_raw_cls.npz'
        )
        np.savez(
            output_filename,
            flow_input=flow_input,
            occupancy_input=occupancy_input,
            speed_input=speed_input,
            los_hist_input=los_hist_input,
            integration_prediction=integration_prediction,
            data_target_tensor=data_target_tensor
        )
        print('saved npz:', output_filename)

        integration_excel_list = []
        prediction_length = integration_prediction.shape[2]
        per_horizon_metrics = []

        print("\n================ Horizon Metrics ================\n")
        for i in range(prediction_length):
            y_true_i = los_target_all[:, :, i].reshape(-1)
            y_pred_i = integration_prediction[:, :, i].reshape(-1)

            h_metrics = compute_cls_metrics(y_true_i, y_pred_i, fixed_labels)
            per_horizon_metrics.append({"horizon": i + 1, **h_metrics})

            print('current epoch: %s, predict %s points' % (global_step, i + 1))
            print('integration_Accuracy: %.6f' % h_metrics["accuracy"])
            print('integration_Macro_Precision: %.6f' % h_metrics["macro_precision"])
            print('integration_Macro_Recall: %.6f' % h_metrics["macro_recall"])
            print('integration_Macro_F1: %.6f' % h_metrics["macro_f1"])

            integration_excel_list.extend([
                h_metrics["macro_precision"],
                h_metrics["macro_recall"],
                h_metrics["macro_f1"]
            ])

        integration_all_true = los_target_all.reshape(-1)
        integration_all_pred = integration_prediction.reshape(-1).astype(np.int64)

        overall_metrics = compute_cls_metrics(integration_all_true, integration_all_pred, fixed_labels)

        print('================================')
        print('integration all Accuracy: %.6f' % overall_metrics["accuracy"])
        print('integration all Macro Precision: %.6f' % overall_metrics["macro_precision"])
        print('integration all Macro Recall: %.6f' % overall_metrics["macro_recall"])
        print('integration all Macro F1: %.6f' % overall_metrics["macro_f1"])

        print("\n================ Overall Per-Class Report ================\n")
        print(classification_report(
            integration_all_true,
            integration_all_pred,
            labels=fixed_labels,
            digits=6,
            zero_division=0
        ))

        print("\n================ Overall Confusion Matrix ================\n")
        print(np.array(overall_metrics["confusion_matrix"]))

        integration_excel_list.extend([
            overall_metrics["macro_precision"],
            overall_metrics["macro_recall"],
            overall_metrics["macro_f1"]
        ])

        horizon_12_metrics = None
        if prediction_length >= 12:
            horizon_12_metrics = per_horizon_metrics[11]

            h12_true = los_target_all[:, :, 11].reshape(-1)
            h12_pred = integration_prediction[:, :, 11].reshape(-1).astype(np.int64)

            print("\n================ Horizon-12 Metrics ================\n")
            print('integration_Accuracy: %.6f' % horizon_12_metrics["accuracy"])
            print('integration_Macro_Precision: %.6f' % horizon_12_metrics["macro_precision"])
            print('integration_Macro_Recall: %.6f' % horizon_12_metrics["macro_recall"])
            print('integration_Macro_F1: %.6f' % horizon_12_metrics["macro_f1"])

            print("\n================ Horizon-12 Per-Class Report ================\n")
            print(classification_report(
                h12_true,
                h12_pred,
                labels=fixed_labels,
                digits=6,
                zero_division=0
            ))

            print("\n================ Horizon-12 Confusion Matrix ================\n")
            print(np.array(horizon_12_metrics["confusion_matrix"]))

        print('integration_excel_list', integration_excel_list)

        results = {
            "from_raw_data": True,
            "channel_meaning": {
                "0": "flow",
                "1": "occupancy",
                "2": "speed",
                "3": "LOS"
            },
            "target_channel": target_channel,
            "labels_used": fixed_labels,
            "overall": overall_metrics,
            "per_horizon": per_horizon_metrics,
            "horizon_12": horizon_12_metrics
        }

        result_json = os.path.join(
            params_path,
            f'macro_metrics_epoch_{global_step}_{data_type}_from_raw.json'
        )
        with open(result_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print('saved json:', result_json)
        return results


# =========================================================
# 5. 主函数
# =========================================================
if __name__ == '__main__':
    # ========= 路径 =========
    raw_filename = os.path.join(BASE_DIR, 'PEMS08', 'pems08.npz')
    adj_filename = os.path.join(BASE_DIR, 'PEMS08', 'distance.csv')
    params_path = os.path.join(BASE_DIR, 'Experiment', 'PEMS08_AttnRes')
    best_epoch = 86

    # ========= 数据参数 =========
    num_of_vertices = 170
    num_of_hours = 1
    num_of_days = 0
    num_of_weeks = 0
    points_per_hour = 12
    num_for_predict = 12
    batch_size = 8

    # ========= 标签 =========
    TARGET_CHANNEL = 3
    FIXED_LABELS = [0, 1, 2, 3, 4, 5]

    # ========= 设备 =========
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = DEVICE
    print("device =", device)

    # ========= 从原始数据在线构造 DataLoader =========
    train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = \
        build_dataloaders_from_raw(
            raw_npz_path=raw_filename,
            num_of_weeks=num_of_weeks,
            num_of_days=num_of_days,
            num_of_hours=num_of_hours,
            num_for_predict=num_for_predict,
            points_per_hour=points_per_hour,
            batch_size=batch_size
        )

    # ========= 邻接矩阵 =========
    adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
    A = torch.Tensor(adj_mx)

    # ========= 模型参数（必须与训练一致） =========
    in_channels = 1
    embed_size = 256
    time_num = 288
    num_layers = 3
    T_dim = 12
    output_T_dim = 12
    heads = 8
    cheb_K = 3
    forward_expansion = 4
    dropout = 0

    # ========= 模型 =========
    net = FS_ST_Transformer(
        A,
        in_channels,
        embed_size,
        time_num,
        num_layers,
        T_dim,
        output_T_dim,
        heads,
        cheb_K,
        forward_expansion,
        num_of_vertices,
        dropout
    )
    net.to(device)

    # ========= 加载权重 =========
    params_filename = os.path.join(params_path, f'epoch_{best_epoch}.params')
    print('load weight from:', params_filename)
    if not os.path.exists(params_filename):
        raise FileNotFoundError(f'找不到权重文件: {params_filename}')

    state_dict = safe_torch_load(params_filename, device)
    net.load_state_dict(state_dict, strict=True)

    # ========= 评估 =========
    results = predict_and_save_results_my(
        net=net,
        data_loader=test_loader,
        data_target_tensor=test_target_tensor,
        global_step=best_epoch,
        params_path=params_path,
        data_type='test',
        fixed_labels=FIXED_LABELS,
        target_channel=TARGET_CHANNEL
    )

    print("\n================ Final Result ================\n")
    print("Epoch:", best_epoch)

    print("\n[Overall: Flatten All Horizons / Future 1 Hour]")
    print("Accuracy:        %.6f" % results["overall"]["accuracy"])
    print("Macro Precision: %.6f" % results["overall"]["macro_precision"])
    print("Macro Recall:    %.6f" % results["overall"]["macro_recall"])
    print("Macro F1:        %.6f" % results["overall"]["macro_f1"])

    if results["horizon_12"] is not None:
        print("\n[Horizon-12 Only / 60-min Point]")
        print("Accuracy:        %.6f" % results["horizon_12"]["accuracy"])
        print("Macro Precision: %.6f" % results["horizon_12"]["macro_precision"])
        print("Macro Recall:    %.6f" % results["horizon_12"]["macro_recall"])
        print("Macro F1:        %.6f" % results["horizon_12"]["macro_f1"])
