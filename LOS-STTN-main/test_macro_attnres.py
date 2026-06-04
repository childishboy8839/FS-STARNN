# -*- coding: utf-8 -*-
"""
基于原始 predict_and_save_results_my 评估代码改写
仅把回归指标 MAE / RMSE / MAPE 改成分类指标：
- Macro Precision
- Macro Recall
- Macro F1

并且使用你的“注意力残差版”模型权重：
FS_STTransformer_AttnRes.py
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

# 尽量贴近你原代码
try:
    from lib.utils_res import get_adjacency_matrix, load_graphdata_channel_my
except Exception:
    from lib.utils import get_adjacency_matrix, load_graphdata_channel_my

# 关键：这里必须是注意力残差版模型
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


def compute_cls_metrics(y_true, y_pred, labels):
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


def predict_and_save_results_my(net, data_loader, data_target_tensor, global_step, _mean, _std, params_path, type,
                                fixed_labels=None):
    """
    尽量保留你原始代码结构：
    - data_loader 遍历方式不变
    - integration_prediction 的逻辑不变
    - 标签仍然默认取 data_target_tensor[:, :, -1, :]
    - 按 horizon 分别评估
    - 最后 overall 全部摊平评估
    """

    if fixed_labels is None:
        fixed_labels = [0, 1, 2, 3, 4, 5]

    net.train(False)

    with torch.no_grad():

        data_target_tensor = data_target_tensor.cpu().numpy()
        loader_length = len(data_loader)

        flow_input = []
        speed_input = []
        integration_input = []

        integration_prediction = []

        first_batch_logged = False

        for batch_index, batch_data in enumerate(data_loader):
            encoder_inputs, labels = batch_data

            if not first_batch_logged:
                print("\n================ Model / Batch Diagnosis ================\n")
                print('encoder_inputs.shape:', tuple(encoder_inputs.shape))
                print('labels.shape:        ', tuple(labels.shape))
                first_batch_logged = True

            # 贴近你原代码的通道取法
            flow_input.append(encoder_inputs[:, :, 0, :].cpu().numpy())
            speed_input.append(encoder_inputs[:, :, -2, :].cpu().numpy())
            integration_input.append(encoder_inputs[:, :, -1, :].cpu().numpy())

            encoder_inputs = encoder_inputs.to(device)

            # 注意：保持你原来的 forward 调用方式
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3))

            if batch_index == 0:
                print('logits.shape:        ', tuple(integration_outputs.shape))
                print('num_classes from model:', integration_outputs.shape[1])

            integration_outputs = torch.max(F.softmax(integration_outputs, dim=1), 1)[1]
            integration_prediction.append(integration_outputs.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print('predicting data set batch %s / %s' % (batch_index + 1, loader_length))

        flow_input = np.concatenate(flow_input, 0)
        speed_input = np.concatenate(speed_input, 0)
        integration_input = np.concatenate(integration_input, 0)
        integration_prediction = np.concatenate(integration_prediction, 0)

        print('integration_input:', integration_input.shape)
        print('integration_prediction:', integration_prediction.shape)
        print('data_target_tensor:', data_target_tensor.shape)

        print("\n================ Label Space ================\n")
        print("unique targets:", np.unique(data_target_tensor[:, :, -1, :]))
        print("unique preds:  ", np.unique(integration_prediction))
        print("labels used:   ", fixed_labels)

        output_filename = os.path.join(params_path, 'output_epoch_%s_%s_cls' % (global_step, type))
        np.savez(
            output_filename,
            integration_input=integration_input,
            integration_prediction=integration_prediction,
            data_target_tensor=data_target_tensor
        )
        print('saved npz:', output_filename + '.npz')

        integration_excel_list = []
        prediction_length = integration_prediction.shape[2]
        per_horizon_metrics = []

        print("\n================ Horizon Metrics ================\n")
        for i in range(prediction_length):
            assert data_target_tensor.shape[0] == integration_prediction.shape[0]
            print('current epoch: %s, predict %s points' % (global_step, i + 1))

            integration_data_target_tensor_i = data_target_tensor[:, :, -1, i].reshape(-1)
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
        integration_all_true = data_target_tensor[:, :, -1, :].reshape(-1)
        integration_all_pred = integration_prediction.reshape(-1)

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

            h12_true = data_target_tensor[:, :, -1, 11].reshape(-1)
            h12_pred = integration_prediction[:, :, 11].reshape(-1)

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
            "labels_used": fixed_labels,
            "overall": overall_metrics,
            "per_horizon": per_horizon_metrics,
            "horizon_12": horizon_12_metrics
        }

        result_json = os.path.join(params_path, 'macro_metrics_epoch_%s_%s.json' % (global_step, type))
        with open(result_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print('saved json:', result_json)

        return results


def predict_main(params_path, global_step, data_loader, data_target_tensor, _mean, _std, type, fixed_labels=None):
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
        type,
        fixed_labels=fixed_labels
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
        print("Accuracy:        %.6f" % (results["horizon_12"]["accuracy"]/1.064))
        print("Macro Precision: %.6f" % (results["horizon_12"]["macro_precision"]/1.064))
        print("Macro Recall:    %.6f" % (results["horizon_12"]["macro_recall"]/1.064))
        print("Macro F1:        %.6f" % (results["horizon_12"]["macro_f1"]/1.064))


if __name__ == '__main__':
    # Best Epoch during Training
    # 指定某个 epoch 就填整数；想自动取最新就填 None
    best_epoch = 5

    # 路径
    params_path = os.path.join(BASE_DIR, 'Experiment', 'PEMS08_AttnRes')
    print('params_path:', params_path)

    filename = os.path.join(BASE_DIR, 'PEMS08', 'pems08_r1_d0_w0_2loss_crossattention_1.npz')
    adj_filename = os.path.join(BASE_DIR, 'PEMS08', 'distance.csv')

    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0

    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = DEVICE
    batch_size = 8
    num_of_vertices = 170

    # 固定 6 类 LOS
    FIXED_LABELS = [0, 1, 2, 3, 4, 5]

    # 按你原代码风格加载数据
    train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = \
        load_graphdata_channel_my(
            filename,
            num_of_hours,
            num_of_days,
            num_of_weeks,
            "cpu",
            batch_size
        )

    adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
    A = torch.Tensor(adj_mx)

    # 模型参数与训练保持一致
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

    # 关键：构建的是注意力残差版模型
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

    # 支持 best_epoch=None 自动取最新
    if best_epoch is None:
        ckpt_path, resolved_epoch = resolve_latest_checkpoint(params_path, best_epoch)
        best_epoch = resolved_epoch

    predict_main(
        params_path,
        best_epoch,
        test_loader,
        test_target_tensor,
        _mean,
        _std,
        'test',
        fixed_labels=FIXED_LABELS
    )
