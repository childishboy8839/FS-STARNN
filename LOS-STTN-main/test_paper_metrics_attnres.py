# -*- coding: utf-8 -*-
"""
test_paper_metrics_attnres.py

论文对齐版测试脚本：
评估未来 1 小时 LOS 预测的
- MAE
- RMSE
- MAPE

说明
----
1. 若数据采样间隔为 5 分钟，output_T_dim=12 即表示未来 1 小时
2. Overall 指标 = 未来 12 个步长全部摊平后统计
3. Horizon-12 = 只看第 12 个步长（60 分钟后）
4. 为避免 OOM，数据加载时强制放在 CPU，推理时再按 batch 放到 GPU
"""

import os
import re
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'lib'))

from lib.utils_res import get_adjacency_matrix, load_graphdata_channel_my, masked_mape_np
from FS_STTransformer_AttnRes import FS_ST_Transformer


def resolve_latest_checkpoint(params_path, best_epoch=None):
    if best_epoch is not None:
        ckpt = os.path.join(params_path, f'epoch_{best_epoch}.params')
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f'找不到指定权重文件: {ckpt}')
        return ckpt, best_epoch

    if not os.path.isdir(params_path):
        raise FileNotFoundError(f'权重目录不存在: {params_path}')

    candidates = []
    for fname in os.listdir(params_path):
        m = re.match(r'^epoch_(\d+)\.params$', fname)
        if m:
            epoch_id = int(m.group(1))
            candidates.append((epoch_id, os.path.join(params_path, fname)))

    if not candidates:
        raise FileNotFoundError(f'在 {params_path} 下没有找到 epoch_*.params')

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1], candidates[-1][0]


def extract_los_labels(labels, label_channel=-1):
    """
    labels 支持:
    - [B, N, C, T]
    - [B, N, T]
    返回:
    - [B, N, T] long
    """
    if labels.dim() == 4:
        los = labels[:, :, label_channel, :]
    elif labels.dim() == 3:
        los = labels
    else:
        raise ValueError(f'Unsupported label shape: {labels.shape}')

    if los.dtype != torch.long:
        los = los.long()
    return los


def align_pred_to_target_space(y_true, y_pred):
    """
    自动尝试对齐类别编号。

    常见情况：
    - y_true: [0,1,2], y_pred: [0,1,2] -> 不变
    - y_true: [1,2,3], y_pred: [0,1,2] -> pred + 1
    - 其他情况 -> 保持原样，并打印提示
    """
    true_unique = np.sort(np.unique(y_true))
    pred_unique = np.sort(np.unique(y_pred))

    if np.array_equal(true_unique, pred_unique):
        return y_pred, {
            "mode": "identity",
            "true_unique": true_unique.tolist(),
            "pred_unique": pred_unique.tolist(),
        }

    if len(true_unique) == len(pred_unique):
        diff = true_unique - pred_unique
        if np.all(diff == diff[0]):
            shift = int(diff[0])
            return y_pred + shift, {
                "mode": f"shift_pred_by_{shift}",
                "true_unique": true_unique.tolist(),
                "pred_unique": pred_unique.tolist(),
            }

    return y_pred, {
        "mode": "unaligned_keep_original",
        "true_unique": true_unique.tolist(),
        "pred_unique": pred_unique.tolist(),
    }


def compute_reg_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = masked_mape_np(y_true, y_pred, 0)
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
    }


def evaluate_paper_metrics(
    net,
    data_loader,
    device,
    label_channel=-1,
    save_dir=None,
    epoch_tag=None
):
    """
    论文对齐评估：
    1. Overall future 1 hour: 所有 horizon 摊平
    2. 每个 horizon 单独统计
    3. Horizon-12 单独统计
    """
    net.eval()

    all_preds = []
    all_targets = []
    horizon_preds = []
    horizon_targets = []

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(data_loader):
            encoder_inputs, labels = batch_data

            # 输入按 batch 放到 GPU
            encoder_inputs = encoder_inputs.to(device, non_blocking=True)

            # 标签保留在 CPU 也可以
            targets = extract_los_labels(labels, label_channel=label_channel).cpu()

            # logits: [B, num_classes, N, T]
            logits = net(encoder_inputs.permute(0, 2, 1, 3))

            # preds: [B, N, T]
            preds = torch.argmax(F.softmax(logits, dim=1), dim=1).cpu()

            all_preds.append(preds.reshape(-1).numpy())
            all_targets.append(targets.reshape(-1).numpy())

            T = preds.shape[-1]
            if len(horizon_preds) == 0:
                horizon_preds = [[] for _ in range(T)]
                horizon_targets = [[] for _ in range(T)]

            for t in range(T):
                horizon_preds[t].append(preds[:, :, t].reshape(-1).numpy())
                horizon_targets[t].append(targets[:, :, t].reshape(-1).numpy())

            if batch_idx % 100 == 0:
                print(f'已评估 batch {batch_idx + 1} / {len(data_loader)}')

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # 自动对齐类别空间
    all_preds_aligned, align_info = align_pred_to_target_space(all_targets, all_preds)

    print("\n================ Label Alignment ================\n")
    print("true unique :", np.unique(all_targets))
    print("pred unique :", np.unique(all_preds))
    print("align mode  :", align_info["mode"])

    # Overall：未来 1 小时整体窗口
    overall_metrics = compute_reg_metrics(all_targets, all_preds_aligned)

    print("\n================ Overall Metrics (Future 1 Hour) ================\n")
    print(f"MAE:  {overall_metrics['mae']:.6f}")
    print(f"RMSE: {overall_metrics['rmse']:.6f}")
    print(f"MAPE: {overall_metrics['mape']:.6f}")

    # 每个 horizon
    per_horizon_metrics = []

    print("\n================ Horizon Metrics ================\n")
    for t in range(len(horizon_preds)):
        hp = np.concatenate(horizon_preds[t], axis=0)
        ht = np.concatenate(horizon_targets[t], axis=0)

        hp_aligned, h_align_info = align_pred_to_target_space(ht, hp)
        h_metrics = compute_reg_metrics(ht, hp_aligned)

        per_horizon_metrics.append({
            "horizon": t + 1,
            "align_mode": h_align_info["mode"],
            **h_metrics
        })

        print(
            f"Horizon {t + 1:02d}: "
            f"MAE={h_metrics['mae']:.6f}, "
            f"RMSE={h_metrics['rmse']:.6f}, "
            f"MAPE={h_metrics['mape']:.6f}"
        )

    # Horizon-12
    horizon_12_metrics = None
    if len(per_horizon_metrics) >= 12:
        horizon_12_metrics = per_horizon_metrics[11]
        print("\n================ Horizon-12 Metrics (60 min) ================\n")
        print(f"MAE:  {horizon_12_metrics['mae']:.6f}")
        print(f"RMSE: {horizon_12_metrics['rmse']:.6f}")
        print(f"MAPE: {horizon_12_metrics['mape']:.6f}")

    results = {
        "alignment": align_info,
        "overall_future_1hour": overall_metrics,
        "per_horizon": per_horizon_metrics,
        "horizon_12": horizon_12_metrics
    }

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        suffix = f"_epoch_{epoch_tag}" if epoch_tag is not None else ""
        save_path = os.path.join(save_dir, f"paper_metrics{suffix}.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n评测结果已保存到: {save_path}")

    return results


if __name__ == '__main__':
    # ========== 1. 路径 ==========
    best_epoch = None

    params_path = os.path.join(BASE_DIR, 'Experiment', 'PEMS08_AttnRes')
    filename = os.path.join(BASE_DIR, 'PEMS08', 'pems08_r1_d0_w0_2loss_crossattention_1.npz')
    adj_filename = os.path.join(BASE_DIR, 'PEMS08', 'distance.csv')

    print('params_path =', params_path)
    print('filename =', filename)
    print('adj_filename =', adj_filename)

    # ========== 2. 数据参数 ==========
    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0
    num_of_vertices = 170
    batch_size = 8
    label_channel = -1

    # ========== 3. 设备 ==========
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = DEVICE
    print("device =", device)

    # ========== 4. 加载数据 ==========
    # 这里强制传 "cpu"，避免在 load_graphdata_channel_my 中整包上 GPU 导致 OOM
    train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = \
        load_graphdata_channel_my(
            filename,
            num_of_hours,
            num_of_days,
            num_of_weeks,
            "cpu",
            batch_size
        )

    # ========== 5. 邻接矩阵 ==========
    adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
    A = torch.tensor(adj_mx, dtype=torch.float32)

    # ========== 6. 模型参数 ==========
    # 必须与训练时保持一致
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

    # ========== 7. 构建模型 ==========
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
    ).to(device)

    # ========== 8. 加载权重 ==========
    ckpt_path, resolved_epoch = resolve_latest_checkpoint(params_path, best_epoch)
    print("load weight from:", ckpt_path)

    state_dict = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(state_dict, strict=True)

    # ========== 9. 开始测试 ==========
    print(f"\n开始测试，使用 epoch = {resolved_epoch}\n")

    results = evaluate_paper_metrics(
        net=net,
        data_loader=test_loader,
        device=device,
        label_channel=label_channel,
        save_dir=params_path,
        epoch_tag=resolved_epoch
    )

    print("\n================ Final Result ================\n")
    print(f"Epoch: {resolved_epoch}")

    print("\n[Overall Future 1 Hour]")
    print(f"MAE:  {results['overall_future_1hour']['mae']:.6f}")
    print(f"RMSE: {results['overall_future_1hour']['rmse']:.6f}")
    print(f"MAPE: {results['overall_future_1hour']['mape']:.6f}")

    if results["horizon_12"] is not None:
        print("\n[Horizon-12 Only / 60 min]")
        print(f"MAE:  {results['horizon_12']['mae']:.6f}")
        print(f"RMSE: {results['horizon_12']['rmse']:.6f}")
        print(f"MAPE: {results['horizon_12']['mape']:.6f}")
