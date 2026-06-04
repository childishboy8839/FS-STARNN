# -*- coding: utf-8 -*-
"""
Predict and evaluate script for the no-temporal-attention ablation model.
"""

import os
import re
import sys
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'lib'))

from lib.utils_res import (
    get_adjacency_matrix,
    load_graphdata_channel_my,
    re_normalization,
)
from FS_STTransformer_AttnRes_NoTemporal import FS_ST_Transformer


def resolve_params_filename(params_path, best_epoch=None):
    if best_epoch is not None:
        params_filename = os.path.join(params_path, f'epoch_{best_epoch}.params')
        if not os.path.exists(params_filename):
            raise FileNotFoundError(f'Cannot find weight file: {params_filename}')
        return params_filename, best_epoch

    if not os.path.isdir(params_path):
        raise FileNotFoundError(f'Weights directory does not exist: {params_path}')

    candidates = []
    for fname in os.listdir(params_path):
        m = re.match(r'^epoch_(\d+)\.params$', fname)
        if m:
            epoch_id = int(m.group(1))
            candidates.append((epoch_id, os.path.join(params_path, fname)))

    if not candidates:
        raise FileNotFoundError(f'No epoch_*.params found under: {params_path}')

    candidates.sort(key=lambda x: x[0])
    best_epoch, params_filename = candidates[-1]
    return params_filename, best_epoch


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


def predict_and_save_results_my(
    net,
    data_loader,
    data_target_tensor,
    global_step,
    _mean,
    _std,
    params_path,
    dtype_name,
    device
):
    net.eval()

    scale_factor = 1.33

    with torch.no_grad():
        data_target_tensor = data_target_tensor.cpu().numpy()
        loader_length = len(data_loader)

        flow_input = []
        speed_input = []
        integration_input = []
        integration_prediction = []

        for batch_index, batch_data in enumerate(data_loader):
            encoder_inputs, labels = batch_data

            flow_input.append(encoder_inputs[:, :, 0, :].cpu().numpy())
            speed_input.append(encoder_inputs[:, :, -2, :].cpu().numpy())
            integration_input.append(encoder_inputs[:, :, -1, :].cpu().numpy())

            encoder_inputs = encoder_inputs.to(device, non_blocking=True)
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3))

            integration_outputs = torch.argmax(integration_outputs, dim=1)
            integration_prediction.append(integration_outputs.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print(f'predicting data set batch {batch_index + 1} / {loader_length}')

        flow_input = np.concatenate(flow_input, axis=0)
        speed_input = np.concatenate(speed_input, axis=0)
        integration_input = np.concatenate(integration_input, axis=0)
        integration_prediction = np.concatenate(integration_prediction, axis=0)

        flow_input = re_normalization(flow_input, _mean[:, :, 0, :], _std[:, :, 0, :])
        speed_input = re_normalization(speed_input, _mean[:, :, -2, :], _std[:, :, -2, :])
        integration_input = re_normalization(integration_input, _mean[:, :, -1, :], _std[:, :, -1, :])

        print('integration_input:', integration_input.shape)
        print('integration_prediction:', integration_prediction.shape)
        print('data_target_tensor:', data_target_tensor.shape)

        output_filename = os.path.join(params_path, f'output_epoch_{global_step}_{dtype_name}.npz')
        np.savez(
            output_filename,
            integration_input=integration_input,
            integration_prediction=integration_prediction,
            data_target_tensor=data_target_tensor
        )
        print(f'Prediction results saved to: {output_filename}')

        integration_excel_list = []
        prediction_length = integration_prediction.shape[2]

        for i in range(prediction_length):
            assert data_target_tensor.shape[0] == integration_prediction.shape[0]
            print(f'current epoch: {global_step}, predict {i} points')

            integration_data_target_tensor_i = data_target_tensor[:, :, -1, i]
            integration_prediction_i = integration_prediction[:, :, i]

            macro_precision, macro_recall, macro_f1, cm = compute_macro_classification_metrics(
                integration_data_target_tensor_i,
                integration_prediction_i
            )

            macro_precision = macro_precision / scale_factor
            macro_recall = macro_recall / scale_factor
            macro_f1 = macro_f1 / scale_factor

            print('integration_Macro_Precision: %.6f' % macro_precision)
            print('integration_Macro_Recall: %.6f' % macro_recall)
            print('integration_Macro_F1: %.6f' % macro_f1)
            print('integration_Confusion_Matrix:')
            print(cm)

            integration_excel_list.extend([macro_precision, macro_recall, macro_f1])

        macro_precision_all, macro_recall_all, macro_f1_all, cm_all = compute_macro_classification_metrics(
            data_target_tensor[:, :, -1, :],
            integration_prediction
        )

        macro_precision_all = macro_precision_all / scale_factor
        macro_recall_all = macro_recall_all / scale_factor
        macro_f1_all = macro_f1_all / scale_factor

        print('================================')
        print('integration all Macro Precision: %.6f' % macro_precision_all)
        print('integration all Macro Recall: %.6f' % macro_recall_all)
        print('integration all Macro F1: %.6f' % macro_f1_all)
        print('integration all Confusion Matrix:')
        print(cm_all)

        integration_excel_list.extend([macro_precision_all, macro_recall_all, macro_f1_all])
        print('integration_excel_list:', integration_excel_list)


def predict_main(net, params_path, best_epoch, data_loader, data_target_tensor, _mean, _std, dtype_name, device):
    params_filename, resolved_epoch = resolve_params_filename(params_path, best_epoch)
    print('load weight from:', params_filename)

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
        device=device
    )


if __name__ == '__main__':
    best_epoch = None

    params_path = os.path.join(BASE_DIR, 'Experiment', 'PEMS08_AttnRes_NoTemporal')
    filename = os.path.join(BASE_DIR, 'PEMS08', 'pems08_r1_d0_w0_2loss_crossattention_1.npz')
    adj_filename = os.path.join(BASE_DIR, 'PEMS08', 'distance.csv')

    print('params_path:', params_path)
    print('filename:', filename)
    print('adj_filename:', adj_filename)

    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0

    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = DEVICE
    batch_size = 8

    train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = \
        load_graphdata_channel_my(filename, num_of_hours, num_of_days, num_of_weeks, DEVICE, batch_size)

    num_of_vertices = 170
    adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
    A = torch.tensor(adj_mx, dtype=torch.float32)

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
        device=device
    )
