# -*- coding: utf-8 -*-
"""
Train script for FS_ST_Transformer with Attention Residual
"""

import os
import sys
import shutil
from time import time

import numpy as np
import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

sys.path.append('./lib/')

from lib.pkl_process import *
from lib.utils_res import load_graphdata_channel_my, get_adjacency_matrix
from FS_STTransformer_AttnRes import FS_ST_Transformer


os.environ['CUDA_VISIBLE_DEVICES'] = "0"


def extract_los_labels(labels, label_channel=-1):
    """
    labels: expected shape [B, N, C, T]
    return: [B, N, T], dtype long
    """
    if labels.dim() != 4:
        raise ValueError(f"Expected labels with 4 dims [B, N, C, T], but got shape {labels.shape}")
    los_labels = labels[:, :, label_channel, :].long()
    return los_labels


def compute_classification_metrics(logits, labels):
    """
    logits: [B, 6, N, T]
    labels: [B, N, T]
    """
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)  # [B, N, T]
        correct = (preds == labels).float().mean().item()
    return correct


def compute_val_loss_cls(net, val_loader, criterion, sw, epoch, label_channel=-1, limit=None):
    net.eval()

    val_losses = []
    val_accs = []

    with torch.no_grad():
        val_loader_length = len(val_loader)

        for batch_index, batch_data in enumerate(val_loader, start=1):
            encoder_inputs, labels = batch_data

            integration_labels = extract_los_labels(labels, label_channel=label_channel)  # [B,N,T]
            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3)).float()        # [B,6,N,T]

            loss = criterion(integration_outputs, integration_labels)
            acc = compute_classification_metrics(integration_outputs, integration_labels)

            val_losses.append(loss.item())
            val_accs.append(acc)

            if batch_index == 1 or batch_index % 100 == 0 or batch_index == val_loader_length:
                print(
                    f'validation batch {batch_index} / {val_loader_length}, '
                    f'loss: {loss.item():.4f}, acc: {acc:.4f}',
                    flush=True
                )

            if (limit is not None) and batch_index >= limit:
                break

    validation_loss = float(np.mean(val_losses))
    validation_acc = float(np.mean(val_accs))

    if sw is not None:
        sw.add_scalar('validation_loss', validation_loss, epoch)
        sw.add_scalar('validation_acc', validation_acc, epoch)

    return validation_loss, validation_acc


if __name__ == '__main__':

    # =========================
    # Paths
    # =========================
    # params_path = 'Experiment/PEMS04_AttnRes'
    # filename = 'PEMS04/pems04_r1_d0_w0_2loss_crossattention_1.npz'
    # adj_filename = './PEMS04/distance.csv'
    # num_of_vertices = 307

    params_path = 'Experiment/PEMS08_AttnRes'
    filename = 'LOS-STTN-main/PEMS08/pems08_r1_d0_w0_2loss_crossattention_1.npz'
    adj_filename = 'LOS-STTN-main/PEMS08/distance.csv'
    num_of_vertices = 170

    print('params_path:', params_path, flush=True)

    # =========================
    # Data settings
    # =========================
    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0

    # 如果你的 LOS 标签不在最后一个通道，请改这里
    LABEL_CHANNEL = -1

    # =========================
    # Training hyperparameters
    # =========================
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    batch_size = 8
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
    adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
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
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)

    # =========================
    # Logging
    # =========================
    sw = SummaryWriter(logdir=params_path, flush_secs=5)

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

        val_loss, val_acc = compute_val_loss_cls(
            net=net,
            val_loader=val_loader,
            criterion=criterion,
            sw=sw,
            epoch=epoch,
            label_channel=LABEL_CHANNEL
        )

        print(
            f'Validation finished | epoch {epoch + 1} | '
            f'val_loss = {val_loss:.4f} | val_acc = {val_acc:.4f}',
            flush=True
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(net.state_dict(), params_filename)
            print(f'save parameters to file: {params_filename}', flush=True)

        net.train()
        epoch_train_loss = 0.0
        epoch_train_acc = 0.0

        print(f'Start training ... total train batches = {len(train_loader)}', flush=True)

        for batch_index, batch_data in enumerate(train_loader, start=1):
            encoder_inputs, labels = batch_data

            integration_labels = extract_los_labels(labels, label_channel=LABEL_CHANNEL)   # [B,N,T]

            optimizer.zero_grad()

            integration_outputs = net(encoder_inputs.permute(0, 2, 1, 3)).float()         # [B,6,N,T]
            loss = criterion(integration_outputs, integration_labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            optimizer.step()

            train_acc = compute_classification_metrics(integration_outputs, integration_labels)
            training_loss = loss.item()

            epoch_train_loss += training_loss
            epoch_train_acc += train_acc
            global_step += 1

            sw.add_scalar('training_loss', training_loss, global_step)
            sw.add_scalar('training_acc', train_acc, global_step)

            if batch_index == 1 or batch_index % print_every == 0 or batch_index == len(train_loader):
                elapsed = time() - epoch_start_time
                current_lr = optimizer.param_groups[0]['lr']
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Batch [{batch_index}/{len(train_loader)}] "
                    f"Loss: {training_loss:.4f} "
                    f"Acc: {train_acc:.4f} "
                    f"LR: {current_lr:.6f} "
                    f"Elapsed: {elapsed:.2f}s",
                    flush=True
                )

        scheduler.step()

        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_train_acc = epoch_train_acc / len(train_loader)
        epoch_time = time() - epoch_start_time

        sw.add_scalar('epoch_train_loss', avg_train_loss, epoch)
        sw.add_scalar('epoch_train_acc', avg_train_acc, epoch)

        print(
            f"Epoch {epoch + 1} finished | "
            f"avg_train_loss = {avg_train_loss:.4f} | "
            f"avg_train_acc = {avg_train_acc:.4f} | "
            f"best_val_loss = {best_val_loss:.4f} | "
            f"epoch_time = {epoch_time:.2f}s",
            flush=True
        )

    print('best epoch:', best_epoch, flush=True)
    print(f'total training time: {time() - start_time:.2f}s', flush=True)
