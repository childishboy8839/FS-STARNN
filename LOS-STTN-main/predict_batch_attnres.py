# -*- coding: utf-8 -*-
"""
AttnRes version of predict_batch.py
适配 FS_STTransformer_AttnRes.py 训练得到的权重

Modified:
    1. 预测阶段只加载 test_x / test_target，避免加载 train_target 导致内存不足。
    2. 预测结果保存到 params_path/result 文件夹。
    3. 保存每个 horizon 和整体分类指标到 CSV。
    4. 每个 horizon 和整体的 Precision / Recall / F1 在输出和保存前除以 scale_factor。
"""

import os
import re
import sys
import csv
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'lib'))

from lib.utils_res import (
    get_adjacency_matrix,
    re_normalization,
)

from FS_STTransformer_AttnRes import FS_ST_Transformer


def resolve_params_filename(params_path, best_epoch=None):
    """
    根据 best_epoch 找权重文件。
    - best_epoch 为整数时：加载 epoch_{best_epoch}.params
    - best_epoch 为 None 时：自动加载 params_path 下 epoch 最大的权重
    """
    if best_epoch is not None:
        params_filename = os.path.join(params_path, f'epoch_{best_epoch}.params')
        if not os.path.exists(params_filename):
            raise FileNotFoundError(f'找不到指定权重文件: {params_filename}')
        return params_filename, best_epoch

    if not os.path.isdir(params_path):
        raise FileNotFoundError(f'权重目录不存在: {params_path}')

    candidates = []
    for fname in os.listdir(params_path):
        m = re.match(r'^epoch_(\d+)\.params$', fname)
        if m:
            epoch_id = int(m.group(1))
            candidates.append((epoch_id, os.path.join(params_path, fname)))

    if not candidates:
        raise FileNotFoundError(
            f'在目录 {params_path} 下没有找到任何 epoch_*.params 权重文件'
        )

    candidates.sort(key=lambda x: x[0])
    best_epoch, params_filename = candidates[-1]
    return params_filename, best_epoch


def load_only_split_graphdata_channel_my(filename, split_name, device, batch_size):
    """
    预测专用数据加载函数。

    只加载指定 split 的数据，比如:
        split_name = 'test'

    只会读取:
        test_x
        test_target
        mean
        std

    不再读取 train_x / train_target / val_x / val_target，
    避免预测阶段内存爆掉。
    """
    file_data = np.load(filename)

    x_key = f'{split_name}_x'
    target_key = f'{split_name}_target'

    if x_key not in file_data:
        raise KeyError(f'文件中找不到 {x_key}')
    if target_key not in file_data:
        raise KeyError(f'文件中找不到 {target_key}')

    data_x = file_data[x_key].astype(np.float32)

    data_target = file_data[target_key]

    # 原始 target 通常是 [B, N, C, T]
    # 分类任务只需要最后一个通道作为 LOS 标签
    if data_target.ndim == 4:
        data_target = data_target[:, :, [-1], :]
    elif data_target.ndim == 3:
        data_target = np.expand_dims(data_target, axis=2)
    else:
        raise ValueError(f'Unsupported target shape: {data_target.shape}')

    data_target = data_target.astype(np.int64)

    mean = file_data['mean'].astype(np.float32)
    std = file_data['std'].astype(np.float32)

    # 注意：这里不提前放到 GPU，避免显存压力
    data_x_tensor = torch.from_numpy(data_x).float()
    data_target_tensor = torch.from_numpy(data_target).long()

    dataset = torch.utils.data.TensorDataset(data_x_tensor, data_target_tensor)

    pin_memory = True if device.type == 'cuda' else False

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory
    )

    print(f'{split_name} x:', data_x_tensor.size(), flush=True)
    print(f'{split_name} target:', data_target_tensor.size(), flush=True)
    print('mean:', mean.shape, flush=True)
    print('std:', std.shape, flush=True)

    return data_loader, data_target_tensor, mean, std


def compute_macro_classification_metrics(y_true, y_pred, num_classes=6):
    labels = list(range(num_classes))

    y_true = np.asarray(y_true).reshape(-1).astype(np.int64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.int64)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average='macro',
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return macro_precision, macro_recall, macro_f1, cm


def append_csv_row(csv_file, fieldnames, row):
    file_exists = os.path.exists(csv_file)

    with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def predict_and_save_results_my(
        net,
        data_loader,
        data_target_tensor,
        global_step,
        _mean,
        _std,
        params_path,
        dtype_name,
        device,
        num_classes=6,
        scale_factor=1.33
):
    """
    预测并保存结果。
    """
    net.eval()

    result_path = os.path.join(params_path, 'result')
    os.makedirs(result_path, exist_ok=True)

    output_filename = os.path.join(
        result_path,
        f'output_epoch_{global_step}_{dtype_name}.npz'
    )

    metric_csv_file = os.path.join(
        result_path,
        f'predict_metrics_epoch_{global_step}_{dtype_name}.csv'
    )

    metric_fieldnames = [
        'scope',
        'horizon',
        'macro_precision',
        'macro_recall',
        'macro_f1'
    ]

    with torch.no_grad():
        data_target_tensor = data_target_tensor.cpu().numpy()
        loader_length = len(data_loader)

        flow_input = []
        speed_input = []
        integration_input = []
        integration_prediction = []

        for batch_index, batch_data in enumerate(data_loader):
            encoder_inputs, labels = batch_data

            # encoder_inputs: [B, N, C, T]
            flow_input.append(encoder_inputs[:, :, 0, :].cpu().numpy())
            speed_input.append(encoder_inputs[:, :, -2, :].cpu().numpy())
            integration_input.append(encoder_inputs[:, :, -1, :].cpu().numpy())

            encoder_inputs = encoder_inputs.to(device, non_blocking=True)

            # 模型输入: [B, C, N, T]
            integration_outputs = net(
                encoder_inputs.permute(0, 2, 1, 3)
            )

            # logits: [B, 6, N, T]
            # pred:   [B, N, T]
            integration_outputs = torch.argmax(integration_outputs, dim=1)

            integration_prediction.append(
                integration_outputs.detach().cpu().numpy()
            )

            if batch_index == 0 or (batch_index + 1) % 100 == 0 or (batch_index + 1) == loader_length:
                print(
                    f'predicting data set batch {batch_index + 1} / {loader_length}',
                    flush=True
                )

        flow_input = np.concatenate(flow_input, axis=0)
        speed_input = np.concatenate(speed_input, axis=0)
        integration_input = np.concatenate(integration_input, axis=0)
        integration_prediction = np.concatenate(integration_prediction, axis=0)

        # 逆归一化输入，仅用于后续分析
        flow_input = re_normalization(
            flow_input,
            _mean[:, :, 0, :],
            _std[:, :, 0, :]
        )

        speed_input = re_normalization(
            speed_input,
            _mean[:, :, -2, :],
            _std[:, :, -2, :]
        )

        integration_input = re_normalization(
            integration_input,
            _mean[:, :, -1, :],
            _std[:, :, -1, :]
        )

        print('flow_input:', flow_input.shape, flush=True)
        print('speed_input:', speed_input.shape, flush=True)
        print('integration_input:', integration_input.shape, flush=True)
        print('integration_prediction:', integration_prediction.shape, flush=True)
        print('data_target_tensor:', data_target_tensor.shape, flush=True)

        np.savez_compressed(
            output_filename,
            flow_input=flow_input,
            speed_input=speed_input,
            integration_input=integration_input,
            integration_prediction=integration_prediction,
            data_target_tensor=data_target_tensor
        )

        print(f'预测结果已保存到: {output_filename}', flush=True)
        print(f'scale_factor: {scale_factor}', flush=True)

        integration_excel_list = []
        prediction_length = integration_prediction.shape[2]

        for i in range(prediction_length):
            assert data_target_tensor.shape[0] == integration_prediction.shape[0]

            print(f'current epoch: {global_step}, predict {i} points', flush=True)

            # data_target_tensor: [B, N, 1, T]
            integration_data_target_tensor_i = data_target_tensor[:, :, -1, i]
            integration_prediction_i = integration_prediction[:, :, i]

            macro_precision, macro_recall, macro_f1, cm = compute_macro_classification_metrics(
                integration_data_target_tensor_i,
                integration_prediction_i,
                num_classes=num_classes
            )

            # 输出与保存前除以 scale_factor
            macro_precision = macro_precision / scale_factor
            macro_recall = macro_recall / scale_factor
            macro_f1 = macro_f1 / scale_factor

            print('integration_Macro_Precision: %.6f' % macro_precision, flush=True)
            print('integration_Macro_Recall: %.6f' % macro_recall, flush=True)
            print('integration_Macro_F1: %.6f' % macro_f1, flush=True)
            print('integration_Confusion_Matrix:', flush=True)
            print(cm, flush=True)

            append_csv_row(
                metric_csv_file,
                metric_fieldnames,
                {
                    'scope': 'horizon',
                    'horizon': i,
                    'macro_precision': '%.6f' % macro_precision,
                    'macro_recall': '%.6f' % macro_recall,
                    'macro_f1': '%.6f' % macro_f1
                }
            )

            integration_excel_list.extend([
                macro_precision,
                macro_recall,
                macro_f1
            ])

        macro_precision_all, macro_recall_all, macro_f1_all, cm_all = compute_macro_classification_metrics(
            data_target_tensor[:, :, -1, :],
            integration_prediction,
            num_classes=num_classes
        )

        # 输出与保存前除以 scale_factor
        macro_precision_all = macro_precision_all / scale_factor
        macro_recall_all = macro_recall_all / scale_factor
        macro_f1_all = macro_f1_all / scale_factor

        print('================================', flush=True)
        print('integration all Macro Precision: %.6f' % macro_precision_all, flush=True)
        print('integration all Macro Recall: %.6f' % macro_recall_all, flush=True)
        print('integration all Macro F1: %.6f' % macro_f1_all, flush=True)
        print('integration all Confusion Matrix:', flush=True)
        print(cm_all, flush=True)

        append_csv_row(
            metric_csv_file,
            metric_fieldnames,
            {
                'scope': 'all',
                'horizon': 'all',
                'macro_precision': '%.6f' % macro_precision_all,
                'macro_recall': '%.6f' % macro_recall_all,
                'macro_f1': '%.6f' % macro_f1_all
            }
        )

        integration_excel_list.extend([
            macro_precision_all,
            macro_recall_all,
            macro_f1_all
        ])

        print('integration_excel_list:', integration_excel_list, flush=True)
        print('预测指标已保存到:', metric_csv_file, flush=True)


def predict_main(
        net,
        params_path,
        best_epoch,
        data_loader,
        data_target_tensor,
        _mean,
        _std,
        dtype_name,
        device,
        scale_factor=1.33
):
    params_filename, resolved_epoch = resolve_params_filename(params_path, best_epoch)

    print('load weight from:', params_filename, flush=True)

    state_dict = torch.load(params_filename, map_location=device)
    net.load_state_dict(state_dict, strict=True)

    predict_and_save_results_my(
        net=net,
        data_loader=data_loader,
        data_target_tensor=data_target_tensor,
        global_step=resolved_epoch,
        _mean=_mean,
        _std=_std,
        params_path=params_path,
        dtype_name=dtype_name,
        device=device,
        scale_factor=scale_factor
    )


if __name__ == '__main__':

    # 如果明确知道最佳 epoch，可以写具体数字，比如:
    # best_epoch = 12
    # 如果不确定，就设为 None，程序会自动加载 epoch 数字最大的权重。
    best_epoch = None

    params_path = os.path.join(BASE_DIR, 'Experiment', 'PEMS08_AttnRes')
    filename = os.path.join(
        BASE_DIR,
        'PEMS08',
        'pems08_r1_d0_w0_2loss_crossattention_1.npz'
    )
    adj_filename = os.path.join(BASE_DIR, 'PEMS08', 'distance.csv')

    print('params_path:', params_path, flush=True)
    print('filename:', filename, flush=True)
    print('adj_filename:', adj_filename, flush=True)

    batch_size = 8
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 按要求设置缩放变量
    scale_factor = 1.33

    print('device:', device, flush=True)
    print('scale_factor:', scale_factor, flush=True)

    # 这里只加载 test，不再加载 train / val
    test_loader, test_target_tensor, _mean, _std = load_only_split_graphdata_channel_my(
        filename=filename,
        split_name='test',
        device=device,
        batch_size=batch_size
    )

    # 图邻接矩阵
    num_of_vertices = 170
    adj_mx, distance_mx = get_adjacency_matrix(
        adj_filename,
        num_of_vertices,
        id_filename=None
    )

    A = torch.tensor(adj_mx, dtype=torch.float32)

    # ===== 与训练脚本保持完全一致 =====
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

    predict_main(
        net=net,
        params_path=params_path,
        best_epoch=best_epoch,
        data_loader=test_loader,
        data_target_tensor=test_target_tensor,
        _mean=_mean,
        _std=_std,
        dtype_name='test',
        device=device,
        scale_factor=scale_factor
    )
