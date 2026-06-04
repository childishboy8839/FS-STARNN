import os
import csv
import numpy as np
import torch
import torch.utils.data
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
    confusion_matrix,
)
from scipy.sparse.linalg import eigs


# =========================================================
# Basic normalization utilities
# =========================================================
def re_normalization(x, mean, std):
    x = x * std + mean
    return x


def max_min_normalization(x, _max, _min):
    x = 1.0 * (x - _min) / (_max - _min)
    x = x * 2.0 - 1.0
    return x


def re_max_min_normalization(x, _max, _min):
    x = (x + 1.0) / 2.0
    x = 1.0 * x * (_max - _min) + _min
    return x


def masked_mape_np(y_true, y_pred, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)

        mask = mask.astype('float32')
        mask /= np.mean(mask)

        mape = np.abs(
            np.divide(
                np.subtract(y_pred, y_true).astype('float32'),
                y_true
            )
        )
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape) * 100


# =========================================================
# Graph utilities
# =========================================================
def get_adjacency_matrix(distance_df_filename, num_of_vertices, id_filename=None):
    """
    Parameters
    ----------
    distance_df_filename: str, path of the csv file containing edges information
    num_of_vertices: int, number of vertices

    Returns
    ----------
    A: np.ndarray, adjacency matrix
    distaneA: np.ndarray, distance matrix
    """
    if 'npy' in distance_df_filename:
        adj_mx = np.load(distance_df_filename)
        return adj_mx, None

    A = np.zeros((int(num_of_vertices), int(num_of_vertices)), dtype=np.float32)
    distaneA = np.zeros((int(num_of_vertices), int(num_of_vertices)), dtype=np.float32)

    if id_filename:
        with open(id_filename, 'r') as f:
            id_dict = {
                int(i): idx for idx, i in enumerate(f.read().strip().split('\n'))
            }

        with open(distance_df_filename, 'r') as f:
            f.readline()
            reader = csv.reader(f)
            for row in reader:
                if len(row) != 3:
                    continue
                i, j, distance = int(row[0]), int(row[1]), float(row[2])
                A[id_dict[i], id_dict[j]] = 1
                distaneA[id_dict[i], id_dict[j]] = distance
        return A, distaneA

    with open(distance_df_filename, 'r') as f:
        f.readline()
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 3:
                continue
            i, j, distance = int(row[0]), int(row[1]), float(row[2])
            A[i, j] = 1
            distaneA[i, j] = distance

    return A, distaneA


def scaled_Laplacian(W):
    """
    compute \tilde{L}
    """
    assert W.shape[0] == W.shape[1]

    D = np.diag(np.sum(W, axis=1))
    L = D - W
    lambda_max = eigs(L, k=1, which='LR')[0].real

    return (2 * L) / lambda_max - np.identity(W.shape[0])


def cheb_polynomial(L_tilde, K):
    """
    compute a list of Chebyshev polynomials from T_0 to T_{K-1}
    """
    N = L_tilde.shape[0]
    cheb_polynomials = [np.identity(N), L_tilde.copy()]

    for i in range(2, K):
        cheb_polynomials.append(
            2 * L_tilde * cheb_polynomials[i - 1] - cheb_polynomials[i - 2]
        )

    return cheb_polynomials


# =========================================================
# Data loading
# =========================================================
def load_graphdata_channel1(dataset_name, num_of_hours, num_of_days, num_of_weeks,
                            DEVICE, batch_size, shuffle=True):
    """
    单通道版本，保留原始接口。
    """
    file = os.path.basename(dataset_name).split('.')[0]
    dirpath = os.path.dirname(dataset_name)
    filename = os.path.join(
        dirpath,
        file + '_r' + str(num_of_hours) + '_d' + str(num_of_days) + '_w' + str(num_of_weeks)
    )

    print('load file:', filename)

    file_data = np.load(filename + '.npz')
    train_x = file_data['train_x'][:, :, 0:1, :]
    train_target = file_data['train_target']

    val_x = file_data['val_x'][:, :, 0:1, :]
    val_target = file_data['val_target']

    test_x = file_data['test_x'][:, :, 0:1, :]
    test_target = file_data['test_target']

    mean = file_data['mean'][:, :, 0:1, :]
    std = file_data['std'][:, :, 0:1, :]

    train_x_tensor = torch.from_numpy(train_x).float().to(DEVICE)
    train_target_tensor = torch.from_numpy(train_target).float().to(DEVICE)
    train_dataset = torch.utils.data.TensorDataset(train_x_tensor, train_target_tensor)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)

    val_x_tensor = torch.from_numpy(val_x).float().to(DEVICE)
    val_target_tensor = torch.from_numpy(val_target).float().to(DEVICE)
    val_dataset = torch.utils.data.TensorDataset(val_x_tensor, val_target_tensor)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    test_x_tensor = torch.from_numpy(test_x).float().to(DEVICE)
    test_target_tensor = torch.from_numpy(test_target).float().to(DEVICE)
    test_dataset = torch.utils.data.TensorDataset(test_x_tensor, test_target_tensor)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print('train:', train_x_tensor.size(), train_target_tensor.size())
    print('val:', val_x_tensor.size(), val_target_tensor.size())
    print('test:', test_x_tensor.size(), test_target_tensor.size())

    return (
        train_loader, train_target_tensor,
        val_loader, val_target_tensor,
        test_loader, test_target_tensor,
        mean, std
    )


def load_graphdata_channel_my(filename, num_of_hours, num_of_days, num_of_weeks,
                              DEVICE, batch_size, shuffle=True):
    """
    多通道版本。
    预期:
        x shape: [B, N, F, T]
        target shape: [B, N, C, T] 或 [B, N, T]
    """
    file_data = np.load(filename)

    train_x = file_data['train_x']
    train_target = file_data['train_target']

    val_x = file_data['val_x']
    val_target = file_data['val_target']

    test_x = file_data['test_x']
    test_target = file_data['test_target']

    mean = file_data['mean']
    std = file_data['std']

    train_x_tensor = torch.from_numpy(train_x).float().to(DEVICE)
    train_target_tensor = torch.from_numpy(train_target).float().to(DEVICE)
    train_dataset = torch.utils.data.TensorDataset(train_x_tensor, train_target_tensor)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)

    val_x_tensor = torch.from_numpy(val_x).float().to(DEVICE)
    val_target_tensor = torch.from_numpy(val_target).float().to(DEVICE)
    val_dataset = torch.utils.data.TensorDataset(val_x_tensor, val_target_tensor)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    test_x_tensor = torch.from_numpy(test_x).float().to(DEVICE)
    test_target_tensor = torch.from_numpy(test_target).float().to(DEVICE)
    test_dataset = torch.utils.data.TensorDataset(test_x_tensor, test_target_tensor)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print('train:', train_x_tensor.size(), train_target_tensor.size())
    print('val:', val_x_tensor.size(), val_target_tensor.size())
    print('test:', test_x_tensor.size(), test_target_tensor.size())

    return (
        train_loader, train_target_tensor,
        val_loader, val_target_tensor,
        test_loader, test_target_tensor,
        mean, std
    )


# =========================================================
# Classification helpers
# =========================================================
def extract_los_labels(labels, label_channel=-1):
    """
    支持两种情况:
    1) labels: [B, N, C, T] -> 取 labels[:, :, label_channel, :]
    2) labels: [B, N, T]    -> 直接返回

    返回:
        [B, N, T], long
    """
    if labels.dim() == 4:
        return labels[:, :, label_channel, :].long()
    elif labels.dim() == 3:
        return labels.long()
    else:
        raise ValueError(f'Unsupported label shape: {labels.shape}')


def logits_to_preds(logits):
    """
    logits: [B, num_classes, N, T]
    preds : [B, N, T]
    """
    return torch.argmax(logits, dim=1)


def compute_cls_metrics_from_logits(logits, labels, num_classes=6):
    """
    logits: [B, num_classes, N, T]
    labels: [B, N, T]

    return dict:
        loss-independent classification metrics
    """
    preds = logits_to_preds(logits)

    y_true = labels.detach().cpu().reshape(-1).numpy()
    y_pred = preds.detach().cpu().reshape(-1).numpy()

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return {
        'acc': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'confusion_matrix': cm
    }


def compute_horizon_metrics_from_logits(logits, labels, num_classes=6):
    """
    按每个未来时间步分别计算 accuracy / macro-f1

    logits: [B, num_classes, N, T]
    labels: [B, N, T]
    """
    preds = logits_to_preds(logits)  # [B, N, T]
    T = labels.shape[-1]

    results = []
    for t in range(T):
        y_true = labels[:, :, t].detach().cpu().reshape(-1).numpy()
        y_pred = preds[:, :, t].detach().cpu().reshape(-1).numpy()

        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        results.append({
            'horizon': t,
            'acc': acc,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1
        })

    return results


# =========================================================
# Validation for classification
# =========================================================
def compute_val_loss_sttn(net, val_loader, criterion, sw, epoch,
                          label_channel=-1, num_classes=6, limit=None):
    """
    分类任务验证函数，保持旧函数名以兼容原脚本。

    参数
    ----------
    net: model
    val_loader: DataLoader
    criterion: CrossEntropyLoss
    sw: SummaryWriter
    epoch: int
    label_channel: 默认最后一个通道为 LOS 标签
    num_classes: 分类数
    limit: 可选，限制验证 batch 数

    返回
    ----------
    validation_loss: float
    """
    net.eval()

    val_losses = []
    val_accs = []
    val_macro_f1s = []
    val_weighted_f1s = []

    with torch.no_grad():
        val_loader_length = len(val_loader)

        for batch_index, batch_data in enumerate(val_loader, start=1):
            encoder_inputs, labels = batch_data

            integration_labels = extract_los_labels(labels, label_channel=label_channel)   # [B,N,T]
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3)).float()         # [B,6,N,T]

            loss = criterion(integration_outputs, integration_labels)
            metrics = compute_cls_metrics_from_logits(
                integration_outputs,
                integration_labels,
                num_classes=num_classes
            )

            val_losses.append(loss.item())
            val_accs.append(metrics['acc'])
            val_macro_f1s.append(metrics['macro_f1'])
            val_weighted_f1s.append(metrics['weighted_f1'])

            if batch_index == 1 or batch_index % 100 == 0 or batch_index == val_loader_length:
                print(
                    'validation batch %s / %s, loss: %.4f, acc: %.4f, macro_f1: %.4f'
                    % (
                        batch_index,
                        val_loader_length,
                        loss.item(),
                        metrics['acc'],
                        metrics['macro_f1']
                    ),
                    flush=True
                )

            if (limit is not None) and batch_index >= limit:
                break

    validation_loss = float(np.mean(val_losses))
    validation_acc = float(np.mean(val_accs))
    validation_macro_f1 = float(np.mean(val_macro_f1s))
    validation_weighted_f1 = float(np.mean(val_weighted_f1s))

    if sw is not None:
        sw.add_scalar('validation_loss', validation_loss, epoch)
        sw.add_scalar('validation_acc', validation_acc, epoch)
        sw.add_scalar('validation_macro_f1', validation_macro_f1, epoch)
        sw.add_scalar('validation_weighted_f1', validation_weighted_f1, epoch)

    return validation_loss


def compute_val_loss_sttn_full(net, val_loader, criterion, sw, epoch,
                               label_channel=-1, num_classes=6, limit=None):
    """
    返回完整验证指标版本。
    """
    net.eval()

    val_losses = []
    val_accs = []
    val_macro_f1s = []
    val_weighted_f1s = []

    with torch.no_grad():
        val_loader_length = len(val_loader)

        for batch_index, batch_data in enumerate(val_loader, start=1):
            encoder_inputs, labels = batch_data

            integration_labels = extract_los_labels(labels, label_channel=label_channel)
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3)).float()

            loss = criterion(integration_outputs, integration_labels)
            metrics = compute_cls_metrics_from_logits(
                integration_outputs, integration_labels, num_classes=num_classes
            )

            val_losses.append(loss.item())
            val_accs.append(metrics['acc'])
            val_macro_f1s.append(metrics['macro_f1'])
            val_weighted_f1s.append(metrics['weighted_f1'])

            if batch_index == 1 or batch_index % 100 == 0 or batch_index == val_loader_length:
                print(
                    'validation batch %s / %s, loss: %.4f, acc: %.4f, macro_f1: %.4f'
                    % (
                        batch_index,
                        val_loader_length,
                        loss.item(),
                        metrics['acc'],
                        metrics['macro_f1']
                    ),
                    flush=True
                )

            if (limit is not None) and batch_index >= limit:
                break

    validation_loss = float(np.mean(val_losses))
    validation_acc = float(np.mean(val_accs))
    validation_macro_f1 = float(np.mean(val_macro_f1s))
    validation_weighted_f1 = float(np.mean(val_weighted_f1s))

    if sw is not None:
        sw.add_scalar('validation_loss', validation_loss, epoch)
        sw.add_scalar('validation_acc', validation_acc, epoch)
        sw.add_scalar('validation_macro_f1', validation_macro_f1, epoch)
        sw.add_scalar('validation_weighted_f1', validation_weighted_f1, epoch)

    return validation_loss, validation_acc, validation_macro_f1, validation_weighted_f1


# =========================================================
# Test / save results for classification
# =========================================================
def evaluate_on_test_cls(net, test_loader, sw=None, epoch=0,
                         label_channel=-1, num_classes=6, print_horizon=True):
    """
    分类测试集评估:
        overall acc / macro-f1 / weighted-f1 / confusion matrix
        可选按每个 horizon 打印
    """
    net.eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        test_loader_length = len(test_loader)

        for batch_index, batch_data in enumerate(test_loader, start=1):
            encoder_inputs, labels = batch_data

            integration_labels = extract_los_labels(labels, label_channel=label_channel)
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3)).float()

            all_logits.append(integration_outputs.detach().cpu())
            all_labels.append(integration_labels.detach().cpu())

            if batch_index == 1 or batch_index % 100 == 0 or batch_index == test_loader_length:
                print(
                    'predicting testing set batch %s / %s'
                    % (batch_index, test_loader_length),
                    flush=True
                )

    logits = torch.cat(all_logits, dim=0)   # [B,6,N,T]
    labels = torch.cat(all_labels, dim=0)   # [B,N,T]

    metrics = compute_cls_metrics_from_logits(logits, labels, num_classes=num_classes)

    print('========== Overall Test Metrics ==========', flush=True)
    print('Accuracy: %.4f' % metrics['acc'], flush=True)
    print('Macro-F1: %.4f' % metrics['macro_f1'], flush=True)
    print('Weighted-F1: %.4f' % metrics['weighted_f1'], flush=True)
    print('Confusion Matrix:\n%s' % metrics['confusion_matrix'], flush=True)

    if sw is not None:
        sw.add_scalar('test_acc', metrics['acc'], epoch)
        sw.add_scalar('test_macro_f1', metrics['macro_f1'], epoch)
        sw.add_scalar('test_weighted_f1', metrics['weighted_f1'], epoch)

    if print_horizon:
        horizon_metrics = compute_horizon_metrics_from_logits(logits, labels, num_classes=num_classes)
        print('========== Horizon Metrics ==========', flush=True)
        for item in horizon_metrics:
            print(
                'horizon %d | acc: %.4f | macro_f1: %.4f | weighted_f1: %.4f'
                % (
                    item['horizon'],
                    item['acc'],
                    item['macro_f1'],
                    item['weighted_f1']
                ),
                flush=True
            )
            if sw is not None:
                sw.add_scalar(f'test_acc_h{item["horizon"]}', item['acc'], epoch)
                sw.add_scalar(f'test_macro_f1_h{item["horizon"]}', item['macro_f1'], epoch)
                sw.add_scalar(f'test_weighted_f1_h{item["horizon"]}', item['weighted_f1'], epoch)

    return metrics


def predict_and_save_results_cls(net, data_loader, global_step, params_path, data_type='test',
                                 label_channel=-1, num_classes=6):
    """
    保存分类任务结果:
        logits / preds / labels / confusion matrix
    """
    net.eval()

    all_inputs = []
    all_logits = []
    all_labels = []

    with torch.no_grad():
        loader_length = len(data_loader)

        for batch_index, batch_data in enumerate(data_loader, start=1):
            encoder_inputs, labels = batch_data

            integration_labels = extract_los_labels(labels, label_channel=label_channel)
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3)).float()

            all_inputs.append(encoder_inputs.detach().cpu().numpy())
            all_logits.append(integration_outputs.detach().cpu())
            all_labels.append(integration_labels.detach().cpu())

            if batch_index == 1 or batch_index % 100 == 0 or batch_index == loader_length:
                print(
                    'predicting data set batch %s / %s'
                    % (batch_index, loader_length),
                    flush=True
                )

    inputs = np.concatenate(all_inputs, axis=0)
    logits = torch.cat(all_logits, dim=0)     # [B,6,N,T]
    labels = torch.cat(all_labels, dim=0)     # [B,N,T]
    preds = logits_to_preds(logits)           # [B,N,T]

    metrics = compute_cls_metrics_from_logits(logits, labels, num_classes=num_classes)

    output_filename = os.path.join(params_path, f'output_epoch_{global_step}_{data_type}.npz')
    np.savez(
        output_filename,
        input=inputs,
        logits=logits.numpy(),
        preds=preds.numpy(),
        labels=labels.numpy(),
        confusion_matrix=metrics['confusion_matrix']
    )

    print('saved to:', output_filename, flush=True)
    print('Accuracy: %.4f' % metrics['acc'], flush=True)
    print('Macro-F1: %.4f' % metrics['macro_f1'], flush=True)
    print('Weighted-F1: %.4f' % metrics['weighted_f1'], flush=True)

    return metrics


# =========================================================
# Keep old regression evaluation if you still need it
# =========================================================
def compute_val_loss_mstgcn(net, val_loader, criterion, sw, epoch, limit=None):
    """
    旧版回归验证函数，保留。
    """
    net.train(False)

    with torch.no_grad():
        val_loader_length = len(val_loader)
        tmp = []

        for batch_index, batch_data in enumerate(val_loader):
            encoder_inputs, labels = batch_data
            outputs = net(encoder_inputs)
            loss = criterion(outputs, labels)
            tmp.append(loss.item())

            if batch_index % 100 == 0:
                print(
                    'validation batch %s / %s, loss: %.2f'
                    % (batch_index + 1, val_loader_length, loss.item()),
                    flush=True
                )

            if (limit is not None) and batch_index >= limit:
                break

        validation_loss = sum(tmp) / len(tmp)
        if sw is not None:
            sw.add_scalar('validation_loss', validation_loss, epoch)

    return validation_loss


def evaluate_on_test_mstgcn(net, test_loader, test_target_tensor, sw, epoch, _mean, _std):
    """
    旧版回归测试函数，保留。
    """
    net.train(False)

    with torch.no_grad():
        test_loader_length = len(test_loader)
        test_target_tensor = test_target_tensor.cpu().numpy()
        prediction = []

        for batch_index, batch_data in enumerate(test_loader):
            encoder_inputs, labels = batch_data
            outputs = net(encoder_inputs)
            prediction.append(outputs.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print(
                    'predicting testing set batch %s / %s'
                    % (batch_index + 1, test_loader_length),
                    flush=True
                )

        prediction = np.concatenate(prediction, 0)
        prediction_length = prediction.shape[2]

        for i in range(prediction_length):
            assert test_target_tensor.shape[0] == prediction.shape[0]
            print('current epoch: %s, predict %s points' % (epoch, i), flush=True)
            mae = mean_absolute_error(test_target_tensor[:, :, i], prediction[:, :, i])
            rmse = mean_squared_error(test_target_tensor[:, :, i], prediction[:, :, i]) ** 0.5
            mape = masked_mape_np(test_target_tensor[:, :, i], prediction[:, :, i], 0)
            print('MAE: %.2f' % mae, flush=True)
            print('RMSE: %.2f' % rmse, flush=True)
            print('MAPE: %.2f' % mape, flush=True)
            print()

            if sw:
                sw.add_scalar('MAE_%s_points' % i, mae, epoch)
                sw.add_scalar('RMSE_%s_points' % i, rmse, epoch)
                sw.add_scalar('MAPE_%s_points' % i, mape, epoch)


def predict_and_save_results_mstgcn(net, data_loader, data_target_tensor, global_step,
                                    _mean, _std, params_path, data_type):
    """
    旧版回归保存函数，保留。
    """
    net.train(False)

    with torch.no_grad():
        data_target_tensor = data_target_tensor.cpu().numpy()
        loader_length = len(data_loader)

        prediction = []
        input_data = []

        for batch_index, batch_data in enumerate(data_loader):
            encoder_inputs, labels = batch_data

            input_data.append(encoder_inputs[:, :, 0:1].cpu().numpy())
            outputs = net(encoder_inputs)
            prediction.append(outputs.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print(
                    'predicting data set batch %s / %s'
                    % (batch_index + 1, loader_length),
                    flush=True
                )

        input_data = np.concatenate(input_data, 0)
        input_data = re_normalization(input_data, _mean, _std)

        prediction = np.concatenate(prediction, 0)

        print('input:', input_data.shape, flush=True)
        print('prediction:', prediction.shape, flush=True)
        print('data_target_tensor:', data_target_tensor.shape, flush=True)

        output_filename = os.path.join(params_path, 'output_epoch_%s_%s' % (global_step, data_type))
        np.savez(
            output_filename,
            input=input_data,
            prediction=prediction,
            data_target_tensor=data_target_tensor
        )

        excel_list = []
        prediction_length = prediction.shape[2]

        for i in range(prediction_length):
            assert data_target_tensor.shape[0] == prediction.shape[0]
            print('current epoch: %s, predict %s points' % (global_step, i), flush=True)

            mae = mean_absolute_error(data_target_tensor[:, :, i], prediction[:, :, i])
            rmse = mean_squared_error(data_target_tensor[:, :, i], prediction[:, :, i]) ** 0.5
            mape = masked_mape_np(data_target_tensor[:, :, i], prediction[:, :, i], 0)

            print('MAE: %.2f' % mae, flush=True)
            print('RMSE: %.2f' % rmse, flush=True)
            print('MAPE: %.2f' % mape, flush=True)

            excel_list.extend([mae, rmse, mape])

        mae = mean_absolute_error(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1))
        rmse = mean_squared_error(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1)) ** 0.5
        mape = masked_mape_np(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0)

        print('all MAE: %.2f' % mae, flush=True)
        print('all RMSE: %.2f' % rmse, flush=True)
        print('all MAPE: %.2f' % mape, flush=True)

        excel_list.extend([mae, rmse, mape])
        print(excel_list, flush=True)
