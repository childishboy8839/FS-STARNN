# -*- coding: utf-8 -*-
"""
AttnRes validation / leakage diagnosis script.

It reports:
- model metrics on test set
- metrics under different input-channel masks
- persistence baseline from historical LOS
- output difference between full input and flow+speed only
"""

import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.append(os.path.join(BASE_DIR, 'lib'))

from lib.utils_res import get_adjacency_matrix, load_graphdata_channel_my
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
            raise FileNotFoundError(f'Checkpoint not found: {ckpt}')
        return ckpt, best_epoch

    candidates = []
    for fname in os.listdir(params_path):
        m = re.match(r'^epoch_(\d+)\.params$', fname)
        if m:
            candidates.append((int(m.group(1)), os.path.join(params_path, fname)))

    if not candidates:
        raise FileNotFoundError(f'No epoch_*.params found in {params_path}')

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1], candidates[-1][0]


def mask_input_channels(x, keep_channels=None):
    if keep_channels is None:
        return x

    y = x.clone()
    _, _, c, _ = y.shape
    mask = torch.zeros(c, dtype=y.dtype, device=y.device)
    for ch in keep_channels:
        if ch < 0 or ch >= c:
            raise ValueError(f'Invalid channel index: {ch}, total channels = {c}')
        mask[ch] = 1.0
    return y * mask.view(1, 1, c, 1)


def compute_metrics(y_true, y_pred, labels):
    y_true = np.asarray(y_true).reshape(-1).astype(np.int64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.int64)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='weighted', zero_division=0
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


@torch.no_grad()
def evaluate_model(net, data_loader, data_target_tensor, device, keep_input_channels=None, target_channel=3):
    net.eval()

    all_logits = []
    all_labels = []
    all_last_hist_los = []

    for batch_data in data_loader:
        encoder_inputs, labels = batch_data
        all_last_hist_los.append(encoder_inputs[:, :, target_channel, -1].cpu().numpy())

        encoder_inputs = encoder_inputs.to(device)
        encoder_inputs = mask_input_channels(encoder_inputs, keep_input_channels)

        logits = net(encoder_inputs.permute(0, 2, 1, 3))
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels[:, :, target_channel, :].detach().cpu())

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0).numpy().astype(np.int64)
    preds = torch.argmax(logits, dim=1).numpy().astype(np.int64)
    last_hist_los = np.concatenate(all_last_hist_los, axis=0).astype(np.int64)

    labels_used = list(range(int(np.max(labels)) + 1))
    overall = compute_metrics(labels, preds, labels_used)

    per_horizon = []
    for i in range(preds.shape[2]):
        per_horizon.append({
            "horizon": i + 1,
            **compute_metrics(labels[:, :, i], preds[:, :, i], labels_used),
        })

    persistence_pred = np.repeat(last_hist_los[:, :, None], preds.shape[2], axis=2)
    persistence = compute_metrics(labels, persistence_pred, labels_used)

    return {
        "overall": overall,
        "per_horizon": per_horizon,
        "persistence": persistence,
        "logits": logits,
        "preds": preds,
        "labels": labels,
        "last_hist_los": last_hist_los,
    }


def main():
    best_epoch = None
    params_path = os.path.join(BASE_DIR, 'Experiment', 'PEMS08_AttnRes')
    filename = os.path.join(BASE_DIR, 'PEMS08', 'pems08_r1_d0_w0_2loss_crossattention_1.npz')
    adj_filename = os.path.join(BASE_DIR, 'PEMS08', 'distance.csv')

    num_of_hours, num_of_days, num_of_weeks = 1, 0, 0
    batch_size = 8
    num_of_vertices = 170
    target_channel = 3
    fixed_labels = [0, 1, 2, 3, 4, 5]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    print("params_path:", params_path)
    print("filename:", filename)
    print("adj_filename:", adj_filename)

    _, _, _, _, test_loader, test_target_tensor, _mean, _std = load_graphdata_channel_my(
        filename,
        num_of_hours,
        num_of_days,
        num_of_weeks,
        "cpu",
        batch_size,
    )

    adj_mx, _ = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename=None)
    A = torch.tensor(adj_mx, dtype=torch.float32)

    net = FS_ST_Transformer(
        A,
        in_channels=1,
        embed_size=256,
        time_num=288,
        num_layers=3,
        T_dim=12,
        output_T_dim=12,
        heads=8,
        cheb_K=3,
        forward_expansion=4,
        num_of_vertices=num_of_vertices,
        dropout=0,
    ).to(device)

    ckpt_path, resolved_epoch = resolve_latest_checkpoint(params_path, best_epoch)
    print("checkpoint:", ckpt_path)
    print("epoch:", resolved_epoch)
    net.load_state_dict(safe_torch_load(ckpt_path, device), strict=True)

    variants = {
        "full": None,
        "flow_speed": [0, 2],
        "flow_only": [0],
        "speed_only": [2],
        "no_los_channel": [0, 1, 2],
    }

    reports = {}
    reference_logits = None

    for name, keep_channels in variants.items():
        print(f"\n=== evaluating: {name} ===")
        result = evaluate_model(
            net=net,
            data_loader=test_loader,
            data_target_tensor=test_target_tensor,
            device=device,
            keep_input_channels=keep_channels,
            target_channel=target_channel,
        )
        reports[name] = {
            "overall": result["overall"],
            "per_horizon": result["per_horizon"],
            "persistence": result["persistence"],
        }

        print("overall acc:", round(result["overall"]["accuracy"], 6))
        print("overall macro_f1:", round(result["overall"]["macro_f1"], 6))
        print("persistence acc:", round(result["persistence"]["accuracy"], 6))
        print("persistence macro_f1:", round(result["persistence"]["macro_f1"], 6))

        if name == "full":
            reference_logits = result["logits"]

    # exact output equivalence check
    masked_result = evaluate_model(
        net=net,
        data_loader=test_loader,
        data_target_tensor=test_target_tensor,
        device=device,
        keep_input_channels=[0, 2],
        target_channel=target_channel,
    )
    diff = (reference_logits - masked_result["logits"]).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())

    out = {
        "checkpoint": ckpt_path,
        "epoch": resolved_epoch,
        "device": device,
        "target_channel": target_channel,
        "channel_meaning": {
            "0": "flow",
            "1": "occupancy",
            "2": "speed",
            "3": "LOS",
        },
        "input_variants": list(variants.keys()),
        "reports": reports,
        "full_vs_flow_speed_diff": {
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
        },
    }

    out_path = os.path.join(params_path, f'validation_diagnostics_epoch_{resolved_epoch}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n=== full vs flow_speed diff ===")
    print("max_abs_diff:", max_abs_diff)
    print("mean_abs_diff:", mean_abs_diff)
    print("saved:", out_path)


if __name__ == '__main__':
    main()
