# -*- coding: utf-8 -*-
"""
Train script for FS_ST_Transformer regression version.
Loss: MSE(pred_los, true_los)

新增功能：
1. 记录每一轮训练/验证过程到 CSV 文件
2. 保留每轮验证 val_RMSE / val_MAE / val_MAPE
3. 保留每轮训练 avg_train_loss(MSE_LOS) / avg_train_RMSE / avg_train_MAE / avg_train_MAPE
4. 训练结束后，对最后一次训练后的模型进行最终评估
"""

import os
import sys
import shutil
import csv
from time import time

import numpy as np
import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

sys.path.append('./lib/')

from lib.pkl_process import *
from lib.utils_res import load_graphdata_channel_my, get_adjacency_matrix
from FS_STTransformer_AttnRes_regress import FS_ST_Transformer


os.environ['CUDA_VISIBLE_DEVICES'] = "0"


def extract_los_labels(labels, label_channel=-1):
    """
    labels: expected shape [B, N, C, T]
    return: [B, 1, N, T], dtype float

    注意：
    这里直接从数据集中提取真实 LOS。
    不再用 flow / speed 计算真实 LOS。
    """
    if labels.dim() != 4:
        raise ValueError(
            f"Expected labels with 4 dims [B, N, C, T], "
            f"but got shape {labels.shape}"
        )

    los_labels = labels[:, :, label_channel, :]     # [B, N, T]
    los_labels = los_labels.unsqueeze(1).float()    # [B, 1, N, T]

    return los_labels


def compute_regression_metrics(pred_los, true_los, eps=1e-6):
    """
    pred_los: [B, 1, N, T]
    true_los: [B, 1, N, T]

    return:
        mse, rmse, mae, mape
    """
    with torch.no_grad():
        error = pred_los - true_los

        mse = torch.mean(error ** 2).item()
        rmse = torch.sqrt(torch.mean(error ** 2)).item()
        mae = torch.mean(torch.abs(error)).item()

        valid_mask = torch.abs(true_los) > eps
        if valid_mask.sum().item() > 0:
            mape = torch.mean(
                torch.abs(error[valid_mask] / true_los[valid_mask])
            ).item() * 100.0
        else:
            mape = float('nan')

    return mse, rmse, mae, mape


def compute_val_loss_regress(
        net,
        val_loader,
        criterion,
        sw,
        epoch,
        device,
        label_channel=-1,
        limit=None,
        phase_name="validation"
):
    """
    验证/测试函数。

    如果传入 val_loader，就是验证集评价。
    如果传入 test_loader，就是测试集评价。

    phase_name:
        "validation" 或 "test"，只影响打印和 TensorBoard tag 名称。
    """
    net.eval()

    val_losses = []
    val_mses = []
    val_rmses = []
    val_maes = []
    val_mapes = []

    with torch.no_grad():
        val_loader_length = len(val_loader)

        for batch_index, batch_data in enumerate(val_loader, start=1):
            encoder_inputs, labels = batch_data

            encoder_inputs = encoder_inputs.to(device).float()
            labels = labels.to(device)

            true_los = extract_los_labels(
                labels,
                label_channel=label_channel
            )                                                   # [B,1,N,T]

            # 原始 encoder_inputs: [B,N,C,T]
            # 模型输入: [B,C,N,T]
            pred_flow, pred_speed, pred_los = net(
                encoder_inputs.permute(0, 2, 1, 3)
            )

            pred_los = pred_los.float()

            loss = criterion(pred_los, true_los)

            mse, rmse, mae, mape = compute_regression_metrics(
                pred_los,
                true_los
            )

            val_losses.append(loss.item())
            val_mses.append(mse)
            val_rmses.append(rmse)
            val_maes.append(mae)
            val_mapes.append(mape)

            if batch_index == 1 or batch_index % 100 == 0 or batch_index == val_loader_length:
                print(
                    f'{phase_name} batch {batch_index} / {val_loader_length}, '
                    f'loss: {loss.item():.6f}, '
                    f'RMSE: {rmse:.6f}, '
                    f'MAE: {mae:.6f}, '
                    f'MAPE: {mape:.4f}%',
                    flush=True
                )

            if (limit is not None) and batch_index >= limit:
                break

    validation_loss = float(np.mean(val_losses))
    validation_mse = float(np.mean(val_mses))
    validation_rmse = float(np.mean(val_rmses))
    validation_mae = float(np.mean(val_maes))
    validation_mape = float(np.nanmean(val_mapes))

    if sw is not None:
        sw.add_scalar(f'{phase_name}_loss', validation_loss, epoch)
        sw.add_scalar(f'{phase_name}_mse', validation_mse, epoch)
        sw.add_scalar(f'{phase_name}_rmse', validation_rmse, epoch)
        sw.add_scalar(f'{phase_name}_mae', validation_mae, epoch)
        sw.add_scalar(f'{phase_name}_mape', validation_mape, epoch)

    return validation_loss, validation_rmse, validation_mae, validation_mape


def init_epoch_record_file(record_path):
    """
    初始化每轮训练过程记录 CSV 文件。
    """
    fieldnames = [
        "epoch",

        "val_loss_MSE_LOS",
        "val_RMSE",
        "val_MAE",
        "val_MAPE",

        "avg_train_loss_MSE_LOS",
        "avg_train_RMSE",
        "avg_train_MAE",
        "avg_train_MAPE",

        "best_val_loss",
        "learning_rate",
        "epoch_time"
    ]

    with open(record_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    return fieldnames


def append_epoch_record(record_path, fieldnames, record):
    """
    追加一轮 epoch 的训练/验证记录。
    """
    with open(record_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(record)


def save_final_evaluation_record(record_path, final_record):
    """
    保存最终评估结果。
    """
    fieldnames = [
        "model_type",

        "final_val_loss_MSE_LOS",
        "final_val_RMSE",
        "final_val_MAE",
        "final_val_MAPE",

        "final_test_loss_MSE_LOS",
        "final_test_RMSE",
        "final_test_MAE",
        "final_test_MAPE",
    ]

    with open(record_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(final_record)


if __name__ == '__main__':

    # =========================
    # Paths
    # =========================
    # params_path = 'Experiment/PEMS04_AttnRes_regress'
    # filename = 'PEMS04/pems04_r1_d0_w0_2loss_crossattention_1.npz'
    # adj_filename = './PEMS04/distance.csv'
    # num_of_vertices = 307

    params_path = 'Experiment/PEMS08_AttnRes_regress'
    filename = 'PEMS08/pems08_r1_d0_w0_2loss_crossattention_1.npz'
    adj_filename = 'PEMS08/distance.csv'
    num_of_vertices = 170

    print('params_path:', params_path, flush=True)

    # =========================
    # Data settings
    # =========================
    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0

    # LOS 标签所在通道
    LABEL_CHANNEL = -1

    # =========================
    # Training hyperparameters
    # =========================
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    batch_size = 16
    learning_rate = 1e-2
    epochs = 100
    grad_clip = 5.0
    print_every = 50

    # =========================
    # Load data
    # =========================
    train_loader, train_target_tensor, val_loader, val_target_tensor, test_loader, test_target_tensor, _mean, _std = \
        load_graphdata_channel_my(
            filename,
            num_of_hours,
            num_of_days,
            num_of_weeks,
            device,
            batch_size
        )

    # =========================
    # Load graph
    # =========================
    adj_mx, distance_mx = get_adjacency_matrix(
        adj_filename,
        num_of_vertices,
        id_filename=None
    )
    A = torch.tensor(adj_mx, dtype=torch.float32)

    # =========================
    # Model hyperparameters
    # =========================
    in_channels = 1
    embed_size = 256
    time_num = 288
    num_layers = 3
    T_dim = 12
    output_T_dim = 12
    heads = 8
    cheb_K = 3
    forward_expansion = 4
    dropout = 0.1

    # =========================
    # Build model
    # =========================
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

    # =========================
    # Training directory
    # =========================
    start_epoch = 0

    if (start_epoch == 0) and (not os.path.exists(params_path)):
        os.makedirs(params_path)
        print(f'create params directory {params_path}', flush=True)

    elif (start_epoch == 0) and os.path.exists(params_path):
        shutil.rmtree(params_path)
        os.makedirs(params_path)
        print(f'delete the old one and create params directory {params_path}', flush=True)

    elif (start_epoch > 0) and os.path.exists(params_path):
        print(f'train from params directory {params_path}', flush=True)

    else:
        raise SystemExit('Wrong type of model!')

    # =========================
    # Loss / Optimizer / Scheduler
    # =========================
    criterion = nn.MSELoss().to(device)

    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=learning_rate,
        weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=20,
        gamma=0.7
    )

    # =========================
    # Logging
    # =========================
    sw = SummaryWriter(logdir=params_path, flush_secs=5)

    # =========================
    # CSV record file
    # =========================
    epoch_record_path = os.path.join(params_path, "training_process_record.csv")
    epoch_record_fieldnames = init_epoch_record_file(epoch_record_path)
    print(f"training process will be recorded to: {epoch_record_path}", flush=True)

    final_evaluation_record_path = os.path.join(params_path, "final_evaluation_record.csv")

    print(net, flush=True)
    print("Optimizer's state_dict:", flush=True)
    for var_name in optimizer.state_dict():
        print(var_name, '\t', optimizer.state_dict()[var_name], flush=True)

    global_step = 0
    best_epoch = 0
    best_val_loss = np.inf
    start_time = time()

    # =========================
    # Resume
    # =========================
    if start_epoch > 0:
        params_filename = os.path.join(params_path, f'epoch_{start_epoch}.params')
        net.load_state_dict(torch.load(params_filename, map_location=device))
        print('start epoch:', start_epoch, flush=True)
        print('load weight from:', params_filename, flush=True)

    # =========================
    # Training loop
    # =========================
    for epoch in range(start_epoch, epochs):
        epoch_start_time = time()
        params_filename = os.path.join(params_path, f'epoch_{epoch}.params')

        print(f'\n========== Epoch {epoch + 1}/{epochs} ==========', flush=True)
        print('Start validation ...', flush=True)

        # ======================================================
        # 注意：
        # 这里的验证发生在当前 epoch 训练之前。
        # 因此：
        # epoch 1 的验证基于随机初始化模型；
        # epoch 2 的验证基于 epoch 1 训练后的模型；
        # epoch 5 的验证基于 epoch 4 训练后的模型。
        # ======================================================
        val_loss, val_rmse, val_mae, val_mape = compute_val_loss_regress(
            net=net,
            val_loader=val_loader,
            criterion=criterion,
            sw=sw,
            epoch=epoch,
            device=device,
            label_channel=LABEL_CHANNEL,
            phase_name="validation"
        )

        print(
            f'Validation finished | epoch {epoch + 1} | '
            f'val_loss(MSE_LOS) = {val_loss:.6f} | '
            f'val_RMSE = {val_rmse:.6f} | '
            f'val_MAE = {val_mae:.6f} | '
            f'val_MAPE = {val_mape:.4f}%',
            flush=True
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(net.state_dict(), params_filename)
            print(f'save parameters to file: {params_filename}', flush=True)

        net.train()

        epoch_train_losses = []
        epoch_train_rmses = []
        epoch_train_maes = []
        epoch_train_mapes = []

        print(f'Start training ... total train batches = {len(train_loader)}', flush=True)

        for batch_index, batch_data in enumerate(train_loader, start=1):
            encoder_inputs, labels = batch_data

            encoder_inputs = encoder_inputs.to(device).float()
            labels = labels.to(device)

            true_los = extract_los_labels(
                labels,
                label_channel=LABEL_CHANNEL
            )                                                   # [B,1,N,T]

            optimizer.zero_grad()

            # 原始 encoder_inputs: [B,N,C,T]
            # 模型输入: [B,C,N,T]
            pred_flow, pred_speed, pred_los = net(
                encoder_inputs.permute(0, 2, 1, 3)
            )

            pred_los = pred_los.float()

            # 关键：
            # 损失函数只基于预测 LOS 和数据集中真实 LOS
            loss = criterion(pred_los, true_los)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            optimizer.step()

            train_mse, train_rmse, train_mae, train_mape = compute_regression_metrics(
                pred_los.detach(),
                true_los.detach()
            )

            training_loss = loss.item()

            epoch_train_losses.append(training_loss)
            epoch_train_rmses.append(train_rmse)
            epoch_train_maes.append(train_mae)
            epoch_train_mapes.append(train_mape)

            global_step += 1

            sw.add_scalar('training_loss', training_loss, global_step)
            sw.add_scalar('training_mse', train_mse, global_step)
            sw.add_scalar('training_rmse', train_rmse, global_step)
            sw.add_scalar('training_mae', train_mae, global_step)
            sw.add_scalar('training_mape', train_mape, global_step)

            if batch_index == 1 or batch_index % print_every == 0 or batch_index == len(train_loader):
                elapsed = time() - epoch_start_time
                current_lr = optimizer.param_groups[0]['lr']

                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Batch [{batch_index}/{len(train_loader)}] "
                    f"Loss(MSE_LOS): {training_loss:.6f} "
                    f"RMSE: {train_rmse:.6f} "
                    f"MAE: {train_mae:.6f} "
                    f"MAPE: {train_mape:.4f}% "
                    f"LR: {current_lr:.6f} "
                    f"Elapsed: {elapsed:.2f}s",
                    flush=True
                )

        scheduler.step()

        avg_train_loss = float(np.mean(epoch_train_losses))
        avg_train_rmse = float(np.mean(epoch_train_rmses))
        avg_train_mae = float(np.mean(epoch_train_maes))
        avg_train_mape = float(np.nanmean(epoch_train_mapes))

        epoch_time = time() - epoch_start_time
        current_lr = optimizer.param_groups[0]['lr']

        sw.add_scalar('epoch_train_loss', avg_train_loss, epoch)
        sw.add_scalar('epoch_train_rmse', avg_train_rmse, epoch)
        sw.add_scalar('epoch_train_mae', avg_train_mae, epoch)
        sw.add_scalar('epoch_train_mape', avg_train_mape, epoch)

        print(
            f"Epoch {epoch + 1} finished | "
            f"avg_train_loss(MSE_LOS) = {avg_train_loss:.6f} | "
            f"avg_train_RMSE = {avg_train_rmse:.6f} | "
            f"avg_train_MAE = {avg_train_mae:.6f} | "
            f"avg_train_MAPE = {avg_train_mape:.4f}% | "
            f"best_val_loss = {best_val_loss:.6f} | "
            f"epoch_time = {epoch_time:.2f}s",
            flush=True
        )

        # =========================
        # Record epoch result to CSV
        # =========================
        epoch_record = {
            "epoch": epoch + 1,

            "val_loss_MSE_LOS": val_loss,
            "val_RMSE": val_rmse,
            "val_MAE": val_mae,
            "val_MAPE": val_mape,

            "avg_train_loss_MSE_LOS": avg_train_loss,
            "avg_train_RMSE": avg_train_rmse,
            "avg_train_MAE": avg_train_mae,
            "avg_train_MAPE": avg_train_mape,

            "best_val_loss": best_val_loss,
            "learning_rate": current_lr,
            "epoch_time": epoch_time
        }

        append_epoch_record(
            record_path=epoch_record_path,
            fieldnames=epoch_record_fieldnames,
            record=epoch_record
        )

    print('best epoch:', best_epoch, flush=True)
    print(f'total training time: {time() - start_time:.2f}s', flush=True)

    # ======================================================
    # Final Evaluation
    # 这里评估的是最后一次训练结束后的当前模型 net。
    # 不是 best_val_loss 对应的 best model。
    # ======================================================
    print('\n========== Final Evaluation: Last Trained Model on Validation Set ==========', flush=True)

    final_val_loss, final_val_rmse, final_val_mae, final_val_mape = compute_val_loss_regress(
        net=net,
        val_loader=val_loader,
        criterion=criterion,
        sw=sw,
        epoch=epochs,
        device=device,
        label_channel=LABEL_CHANNEL,
        phase_name="final_validation"
    )

    print(
        f'Final validation result of last trained model | '
        f'final_val_loss(MSE_LOS) = {final_val_loss:.6f} | '
        f'final_val_RMSE = {final_val_rmse:.6f} | '
        f'final_val_MAE = {final_val_mae:.6f} | '
        f'final_val_MAPE = {final_val_mape:.4f}%',
        flush=True
    )

    print('\n========== Final Evaluation: Last Trained Model on Test Set ==========', flush=True)

    final_test_loss, final_test_rmse, final_test_mae, final_test_mape = compute_val_loss_regress(
        net=net,
        val_loader=test_loader,
        criterion=criterion,
        sw=sw,
        epoch=epochs,
        device=device,
        label_channel=LABEL_CHANNEL,
        phase_name="final_test"
    )

    print(
        f'Final test result of last trained model | '
        f'final_test_loss(MSE_LOS) = {final_test_loss:.6f} | '
        f'final_test_RMSE = {final_test_rmse:.6f} | '
        f'final_test_MAE = {final_test_mae:.6f} | '
        f'final_test_MAPE = {final_test_mape:.4f}%',
        flush=True
    )

    # =========================
    # Save final evaluation result
    # =========================
    final_record = {
        "model_type": "last_trained_model",

        "final_val_loss_MSE_LOS": final_val_loss,
        "final_val_RMSE": final_val_rmse,
        "final_val_MAE": final_val_mae,
        "final_val_MAPE": final_val_mape,

        "final_test_loss_MSE_LOS": final_test_loss,
        "final_test_RMSE": final_test_rmse,
        "final_test_MAE": final_test_mae,
        "final_test_MAPE": final_test_mape,
    }

    save_final_evaluation_record(
        record_path=final_evaluation_record_path,
        final_record=final_record
    )

    print(f'epoch training records saved to: {epoch_record_path}', flush=True)
    print(f'final evaluation record saved to: {final_evaluation_record_path}', flush=True)

    sw.close()
