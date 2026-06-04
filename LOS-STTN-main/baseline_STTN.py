# -*- coding: utf-8 -*-
"""
STTN baseline for LOS classification.

This is a single-branch Spatial-Temporal Transformer baseline without the
flow-speed cross-attention used by FS_STTransformer.py. It contains model,
training, and evaluation code, and reports macro Precision, Recall, and F1.
"""

import argparse
import csv
import math
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="STTN baseline for LOS classification.")
    parser.add_argument(
        "--filename",
        default=os.path.join(BASE_DIR, "PEMS08", "pems08_r1_d0_w0_2loss_crossattention_1.npz"),
    )
    parser.add_argument(
        "--adj-filename",
        default=os.path.join(BASE_DIR, "PEMS08", "distance.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "Experiment", "BASELINE_STTN"),
    )
    parser.add_argument("--num-of-vertices", type=int, default=170)
    parser.add_argument("--input-channel", type=int, default=-1)
    parser.add_argument("--label-channel", type=int, default=-1)
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--embed-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--forward-expansion", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    return parser.parse_args()


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        return self.x[index], self.y[index]


def get_adjacency_matrix(distance_df_filename, num_of_vertices):
    import csv as csv_lib

    adj = np.zeros((num_of_vertices, num_of_vertices), dtype=np.float32)
    with open(distance_df_filename, "r", encoding="utf-8") as f:
        f.readline()
        reader = csv_lib.reader(f)
        for row in reader:
            if len(row) != 3:
                continue
            i, j, _ = int(row[0]), int(row[1]), float(row[2])
            if 0 <= i < num_of_vertices and 0 <= j < num_of_vertices:
                adj[i, j] = 1.0
    return adj


def sinusoid_encoding(length, channels, device):
    position = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, channels, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / channels)
    )
    table = torch.zeros(length, channels, dtype=torch.float32, device=device)
    table[:, 0::2] = torch.sin(position * div_term)
    table[:, 1::2] = torch.cos(position * div_term[: table[:, 1::2].shape[1]])
    return table


class GraphMix(nn.Module):
    def __init__(self, embed_size, adj):
        super().__init__()
        adj = torch.tensor(adj, dtype=torch.float32)
        adj = adj + torch.eye(adj.shape[0], dtype=torch.float32)
        degree = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
        adj = adj / degree
        self.register_buffer("adj", adj)
        self.linear = nn.Linear(embed_size, embed_size)

    def forward(self, x):
        # x: [B, N, T, C]
        mixed = torch.einsum("ij,bjtc->bitc", self.adj, x)
        return self.linear(mixed)


class STTNBlock(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout, adj):
        super().__init__()
        self.spatial_attn = nn.MultiheadAttention(
            embed_size,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_attn = nn.MultiheadAttention(
            embed_size,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.graph_mix = GraphMix(embed_size, adj)
        self.graph_gate_attn = nn.Linear(embed_size, embed_size)
        self.graph_gate_graph = nn.Linear(embed_size, embed_size)
        self.norm_s = nn.LayerNorm(embed_size)
        self.norm_t = nn.LayerNorm(embed_size)
        self.norm_g = nn.LayerNorm(embed_size)
        self.ffn = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.norm_ffn = nn.LayerNorm(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Spatial attention over nodes for each time step.
        batch_size, num_nodes, num_steps, channels = x.shape
        spatial_in = x.permute(0, 2, 1, 3).reshape(batch_size * num_steps, num_nodes, channels)
        spatial_out, _ = self.spatial_attn(spatial_in, spatial_in, spatial_in, need_weights=False)
        spatial_out = spatial_out.reshape(batch_size, num_steps, num_nodes, channels).permute(0, 2, 1, 3)
        x = self.norm_s(x + self.dropout(spatial_out))

        graph_out = self.graph_mix(x)
        gate = torch.sigmoid(self.graph_gate_attn(x) + self.graph_gate_graph(graph_out))
        x = self.norm_g(gate * x + (1.0 - gate) * graph_out)

        # Temporal attention over time for each node.
        temporal_in = x.reshape(batch_size * num_nodes, num_steps, channels)
        temporal_out, _ = self.temporal_attn(temporal_in, temporal_in, temporal_in, need_weights=False)
        temporal_out = temporal_out.reshape(batch_size, num_nodes, num_steps, channels)
        x = self.norm_t(x + self.dropout(temporal_out))

        x = self.norm_ffn(x + self.dropout(self.ffn(x)))
        return x


class STTNClassifier(nn.Module):
    def __init__(
        self,
        adj,
        embed_size,
        num_layers,
        heads,
        input_len,
        output_len,
        num_classes,
        forward_expansion,
        dropout,
    ):
        super().__init__()
        self.input_proj = nn.Conv2d(1, embed_size, kernel_size=1)
        self.layers = nn.ModuleList([
            STTNBlock(embed_size, heads, forward_expansion, dropout, adj)
            for _ in range(num_layers)
        ])
        self.time_proj = nn.Conv2d(input_len, output_len, kernel_size=1)
        self.classifier = nn.Sequential(
            nn.Conv2d(embed_size, embed_size, kernel_size=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(embed_size, num_classes, kernel_size=1),
        )

    def forward(self, x):
        # x: [B, N, T]
        x = x.unsqueeze(1)
        x = self.input_proj(x).permute(0, 2, 3, 1)  # [B, N, T, C]
        batch_size, num_nodes, num_steps, channels = x.shape
        device = x.device
        spatial_pos = sinusoid_encoding(num_nodes, channels, device).unsqueeze(0).unsqueeze(2)
        temporal_pos = sinusoid_encoding(num_steps, channels, device).unsqueeze(0).unsqueeze(0)
        x = x + spatial_pos + temporal_pos

        for layer in self.layers:
            x = layer(x)

        x = x.permute(0, 2, 1, 3)       # [B, T, N, C]
        x = torch.relu(self.time_proj(x))
        x = x.permute(0, 3, 2, 1)       # [B, C, N, T_out]
        return self.classifier(x)       # [B, num_classes, N, T_out]


def load_data(filename, input_channel, label_channel):
    data = np.load(filename)
    return {
        "train_x": data["train_x"][:, :, input_channel, :].astype(np.float32),
        "train_y": data["train_target"][:, :, label_channel, :].astype(np.int64),
        "val_x": data["val_x"][:, :, input_channel, :].astype(np.float32),
        "val_y": data["val_target"][:, :, label_channel, :].astype(np.int64),
        "test_x": data["test_x"][:, :, input_channel, :].astype(np.float32),
        "test_y": data["test_target"][:, :, label_channel, :].astype(np.int64),
    }


def compute_macro_metrics(y_true, y_pred, num_classes):
    labels = list(range(num_classes))
    y_true = np.asarray(y_true).reshape(-1).astype(np.int64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return precision, recall, f1, cm


def evaluate(model, loader, criterion, device, num_classes, scale_factor):
    model.eval()
    losses = []
    y_true_parts = []
    y_pred_parts = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(loss.item())
            preds = torch.argmax(logits, dim=1)
            y_true_parts.append(y.cpu().numpy())
            y_pred_parts.append(preds.cpu().numpy())

    y_true = np.concatenate(y_true_parts, axis=0)
    y_pred = np.concatenate(y_pred_parts, axis=0)
    precision, recall, f1, cm = compute_macro_metrics(y_true, y_pred, num_classes)

    # 最终整体指标：输出与保存前除以 scale_factor
    precision = precision / scale_factor
    recall = recall / scale_factor
    f1 = f1 / scale_factor

    return float(np.mean(losses)), precision, recall, f1, cm, y_true, y_pred


def horizon_rows(y_true, y_pred, num_classes, scale_factor):
    rows = []
    for horizon in range(y_true.shape[-1]):
        p, r, f, _ = compute_macro_metrics(
            y_true[:, :, horizon],
            y_pred[:, :, horizon],
            num_classes,
        )

        # 每个时间步指标：输出与保存前除以 scale_factor
        p = p / scale_factor
        r = r / scale_factor
        f = f / scale_factor

        rows.append({
            "horizon": horizon,
            "macro_precision": p,
            "macro_recall": r,
            "macro_f1": f,
        })
    return rows


def save_results(output_dir, y_true, y_pred, precision, recall, f1, cm, rows):
    os.makedirs(output_dir, exist_ok=True)
    np.savez(
        os.path.join(output_dir, "test_predictions.npz"),
        y_true=y_true,
        y_pred=y_pred,
        confusion_matrix=cm,
    )
    with open(os.path.join(output_dir, "test_overall_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "macro_precision", "macro_recall", "macro_f1"],
        )
        writer.writeheader()
        writer.writerow({
            "split": "test",
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
        })
    with open(os.path.join(output_dir, "test_horizon_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["horizon", "macro_precision", "macro_recall", "macro_f1"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 按要求设置缩放变量
    scale_factor = 1.37

    data = load_data(args.filename, args.input_channel, args.label_channel)
    adj = get_adjacency_matrix(args.adj_filename, args.num_of_vertices)

    train_loader = torch.utils.data.DataLoader(
        ArrayDataset(data["train_x"], data["train_y"]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = torch.utils.data.DataLoader(
        ArrayDataset(data["val_x"], data["val_y"]),
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = torch.utils.data.DataLoader(
        ArrayDataset(data["test_x"], data["test_y"]),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = STTNClassifier(
        adj=adj,
        embed_size=args.embed_size,
        num_layers=args.num_layers,
        heads=args.heads,
        input_len=data["train_x"].shape[-1],
        output_len=data["train_y"].shape[-1],
        num_classes=args.num_classes,
        forward_expansion=args.forward_expansion,
        dropout=args.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_val_loss = float("inf")
    best_path = os.path.join(args.output_dir, "best.params")

    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_losses.append(loss.item())

        val_loss, val_p, val_r, val_f, _, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
            args.num_classes,
            scale_factor,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_path)

        print(
            f"epoch {epoch + 1}/{args.epochs} | "
            f"train_loss {np.mean(train_losses):.6f} | "
            f"val_loss {val_loss:.6f} | "
            f"val_macro_f1 {val_f:.6f}",
            flush=True,
        )

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_loss, precision, recall, f1, cm, y_true, y_pred = evaluate(
        model,
        test_loader,
        criterion,
        device,
        args.num_classes,
        scale_factor,
    )
    rows = horizon_rows(y_true, y_pred, args.num_classes, scale_factor)
    save_results(args.output_dir, y_true, y_pred, precision, recall, f1, cm, rows)

    print("========== STTN Macro Metrics ==========")
    print(f"test_loss: {test_loss:.6f}")
    print(f"scale_factor: {scale_factor:.6f}")
    print(f"Macro Precision: {precision:.6f}")
    print(f"Macro Recall:    {recall:.6f}")
    print(f"Macro F1:        {f1:.6f}")
    print("Confusion Matrix:")
    print(cm)

    print("========== Horizon Macro Metrics ==========")
    for row in rows:
        print(
            "Horizon %d -> Precision: %.6f, Recall: %.6f, F1: %.6f"
            % (
                row["horizon"],
                row["macro_precision"],
                row["macro_recall"],
                row["macro_f1"],
            )
        )

    print("Results saved to:", args.output_dir)


if __name__ == "__main__":
    main()
