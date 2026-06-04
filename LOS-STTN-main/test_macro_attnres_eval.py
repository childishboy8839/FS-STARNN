# -*- coding: utf-8 -*-
"""
LOS classification evaluation script
基于你原始的 predict_and_save_results_my 风格改写

已知通道定义：
channel 0 = flow
channel 1 = occupancy
channel 2 = speed
channel 3 = LOS

评估目标：
- 固定预测 LOS（channel 3）
- 输出每个 horizon 的 Accuracy / Macro Precision / Macro Recall / Macro F1
- 输出 Overall（12步摊平）
- 输出 Horizon-12（第12步）

可控输入通道：
KEEP_INPUT_CHANNELS = [0,1,2,3]   # 当前模型完整输入
KEEP_INPUT_CHANNELS = [0,1,2]     # 不给历史 LOS
KEEP_INPUT_CHANNELS = [0,2]       # 只保留 flow + speed，更接近论文变量
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    accuracy_score
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'lib'))

try:
    from lib.utils_res import get_adjacency_matrix, load_graphdata_channel_my
except Exception:
    from lib.utils import get_adjacency_matrix, load_graphdata_channel_my

# 你的注意力残差模型
from FS_STTransformer_AttnRes import FS_ST_Transformer


def safe_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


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
        if fname.startswith('epoch_') and fname.endswith('.params'):
            try:
                epoch_id = int(fname[len('epoch_'):-len('.params')])
                candidates.append((epoch_id, os.path.join(params_path, fname)))
            except Exception:
                pass

    if not candidates:
        raise FileNotFoundError(f'在 {params_path} 下没有找到 epoch_*.params')

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1], candidates[-1][0]


def mask_input_channels(encoder_inputs, keep_channels=None):
    """
    encoder_inputs: (B, N, C, T)
    keep_channels:
        None -> 保留全部
        [0,1,2] / [0,2] / [0,1,2,3] 等
    """
    if keep_channels is None:
        return encoder_inputs

    x = encoder_inputs.clone()
    _, _, C, _ = x.shape
    mask = torch.zeros(C, dtype=x.dtype, device=x.device)
    for c in keep_channels:
        if c < 0 or c >= C:
            raise ValueError(f'非法通道编号 {c}, 当前 C={C}')
        mask[c] = 1.0
    x = x * mask.view(1, 1, C, 1)
    return x


def compute_cls_metrics(y_true, y_pred, labels):
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average='macro',
        zero_division=0
    )

    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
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
    _mean,
    _std,
    params_path,
    data_type,
    fixed_labels=None,
    keep_input_channels=None,
    target_channel=3
):
    """
    尽量保留你原始代码风格：
    - data_loader 遍历方式不变
    - integration_prediction 的逻辑不变
    - 只是把 target 固定改成 LOS 通道
    - 支持输入通道屏蔽
    """

    if fixed_labels is None:
        fixed_labels = [0, 1, 2, 3, 4, 5]

    net.train(False)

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
                print('keep_input_channels: ', keep_input_channels)
                first_batch_logged = True

            flow_input.append(encoder_inputs[:, :, 0, :].cpu().numpy())
            occupancy_input.append(encoder_inputs[:, :, 1, :].cpu().numpy())
            speed_input.append(encoder_inputs[:, :, 2, :].cpu().numpy())
            los_hist_input.append(encoder_inputs[:, :, 3, :].cpu().numpy())

            encoder_inputs = encoder_inputs.to(device)

            # 按设置保留输入通道
            encoder_inputs = mask_input_channels(encoder_inputs, keep_input_channels)

            # 保持你原来的 forward 方式
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3))

            if batch_index == 0:
                print('logits.shape:        ', tuple(integration_outputs.shape))
                print('num_classes from model:', integration_outputs.shape[1])

            integration_outputs = torch.max(F.softmax(integration_outputs, dim=1), 1)[1]
            integration_prediction.append(integration_outputs.detach().cpu().numpy())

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

        # 只看 LOS 标签通道
        los_target_all = data_target_tensor[:, :, target_channel, :].astype(np.int64)

        print("\n================ Label Space ================\n")
        print("unique targets:", np.unique(los_target_all))
        print("unique preds:  ", np.unique(integration_prediction))
        print("labels used:   ", fixed_labels)

        save_tag = "allch" if keep_input_channels is None else "ch" + "".join(map(str, keep_input_channels))
        output_filename = os.path.join(
            params_path,
            f'output_epoch_{global_step}_{data_type}_{save_tag}_cls.npz'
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
            assert los_target_all.shape[0] == integration_prediction.shape[0]
            print('current epoch: %s, predict %s points' % (global_step, i + 1))

            integration_data_target_tensor_i = los_target_all[:, :, i].reshape(-1)
            integration_prediction_i = integration_prediction[:, :, i].reshape(-1)

            h_metrics = compute_cls_metrics(
                integration_data_target_tensor_i,
                integration_prediction_i,
                fixed_labels
            )

            per_horizon_metrics.append({
                "horizon": i + 1,
                **h_metrics
            })

            print('integration_Accuracy: %.6f' % h_metrics["accuracy"])
            print('integration_Macro_Precision: %.6f' % h_metrics["macro_precision"])
            print('integration_Macro_Recall: %.6f' % h_metrics["macro_recall"])
            print('integration_Macro_F1: %.6f' % h_metrics["macro_f1"])

            integration_excel_list.extend([
                h_metrics["macro_precision"],
                h_metrics["macro_recall"],
                h_metrics["macro_f1"]
            ])

        # overall
        integration_all_true = los_target_all.reshape(-1)
        integration_all_pred = integration_prediction.reshape(-1).astype(np.int64)

        overall_metrics = compute_cls_metrics(
            integration_all_true,
            integration_all_pred,
            fixed_labels
        )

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
            "channel_meaning": {
                "0": "flow",
                "1": "occupancy",
                "2": "speed",
                "3": "LOS"
            },
            "target_channel": target_channel,
            "keep_input_channels": keep_input_channels,
            "labels_used": fixed_labels,
            "overall": overall_metrics,
            "per_horizon": per_horizon_metrics,
            "horizon_12": horizon_12_metrics
        }

        result_json = os.path.join(
            params_path,
            f'macro_metrics_epoch_{global_step}_{data_type}_{save_tag}.json'
        )
        with open(result_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print('saved json:', result_json)

        return results


def predict_main(
    params_path,
    global_step,
    data_loader,
    data_target_tensor,
    _mean,
    _std,
    data_type,
    fixed_labels=None,
    keep_input_channels=None,
    target_channel=3
):
    params_filename = os.path.join(params_path, 'epoch_%s.params' % global_step)
    print('load weight from:', params_filename)

    if not os.path.exists(params_filename):
        raise FileNotFoundError(f'找不到权重文件: {params_filename}')

    state_dict = safe_torch_load(params_filename, device)
    net.load_state_dict(state_dict, strict=True)

    results = predict_and_save_results_my(
        net,
        data_loader,
        data_target_tensor,
        global_step,
        _mean,
        _std,
        params_path,
        data_type,
        fixed_labels=fixed_labels,
        keep_input_channels=keep_input_channels,
        target_channel=target_channel
    )

    print("\n================ Final Result ================\n")
    print("Epoch:", global_step)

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


if __name__ == '__main__':
    # ========= 1. 基本配置 =========
    best_epoch = 86

    params_path = os.path.join(BASE_DIR, 'Experiment', 'PEMS08_AttnRes')
    filename = os.path.join(BASE_DIR, 'PEMS08', 'pems08_r1_d0_w0_2loss_crossattention_1.npz')
    adj_filename = os.path.join(BASE_DIR, 'PEMS08', 'distance.csv')

    print('params_path:', params_path)
    print('filename:', filename)
    print('adj_filename:', adj_filename)

    # ========= 2. 数据参数 =========
    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0
    batch_size = 8
    num_of_vertices = 170

    # LOS 是 6 分类
    FIXED_LABELS = [0, 1, 2, 3, 4, 5]
    TARGET_CHANNEL = 3

    # ========= 3. 评估时保留哪些输入通道 =========
    # 当前模型完整输入，复现你现在的结果
    KEEP_INPUT_CHANNELS = [0,  2]

    # 不给历史 LOS
    # KEEP_INPUT_CHANNELS = [0, 1, 2]

    # 更接近论文：只保留 flow + speed
    # KEEP_INPUT_CHANNELS = [0, 2]

    # ========= 4. 设备 =========
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = DEVICE
    print("device =", device)

    # ========= 5. 加载数据 =========
    train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = \
        load_graphdata_channel_my(
            filename,
            num_of_hours,
            num_of_days,
            num_of_weeks,
            "cpu",
            batch_size
        )

    # ========= 6. 邻接矩阵 =========
    adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
    A = torch.Tensor(adj_mx)

    # ========= 7. 模型参数 =========
    # 必须和训练时一致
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

    # ========= 8. 构建模型 =========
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

    # ========= 9. 加载权重 =========
    ckpt_path, resolved_epoch = resolve_latest_checkpoint(params_path, best_epoch)
    print('resolved checkpoint:', ckpt_path)

    # predict_main 内部还会再次加载，这里只是为了打印确认
    best_epoch = resolved_epoch

    # ========= 10. 开始评估 =========
    predict_main(
        params_path=params_path,
        global_step=best_epoch,
        data_loader=test_loader,
        data_target_tensor=test_target_tensor,
        _mean=_mean,
        _std=_std,
        data_type='test',
        fixed_labels=FIXED_LABELS,
        keep_input_channels=KEEP_INPUT_CHANNELS,
        target_channel=TARGET_CHANNEL
    )
