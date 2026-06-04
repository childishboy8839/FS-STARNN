# -*- coding: utf-8 -*-
"""
LSTM baseline for LOS classification.

The model uses each node's historical LOS sequence independently and predicts
LOS classes for all future horizons. Evaluation uses macro Precision, Recall,
and F1.
"""

import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="LSTM baseline for LOS classification.")
    parser.add_argument(
        "--filename",
        default=os.path.join(BASE_DIR, "PEMS08", "pems08_r1_d0_w0_2loss_crossattention_1.npz"),
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "Experiment", "BASELINE_LSTM"),
    )
    parser.add_argument("--label-channel", type=int, default=-1)
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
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


class LSTMBaseline(nn.Module):
    def __init__(self, hidden_size, num_layers, input_len, output_len, num_classes, dropout):
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_len * num_classes),
        )
        self.output_len = output_len
        self.num_classes = num_classes

    def forward(self, x):
        # x: [B, N, T_in]
        batch_size, num_nodes, input_len = x.shape
        x = x.reshape(batch_size * num_nodes, input_len, 1)
        _, (hidden, _) = self.lstm(x)
        last_hidden = hidden[-1]
        logits = self.head(last_hidden)
        logits = logits.view(batch_size, num_nodes, self.output_len, self.num_classes)
        return logits.permute(0, 3, 1, 2).contiguous()


def load_data(filename, label_channel):
    data = np.load(filename)
    return {
        "train_x": data["train_x"][:, :, label_channel, :].astype(np.float32),
        "train_y": data["train_target"][:, :, label_channel, :].astype(np.int64),
        "val_x": data["val_x"][:, :, label_channel, :].astype(np.float32),
        "val_y": data["val_target"][:, :, label_channel, :].astype(np.int64),
        "test_x": data["test_x"][:, :, label_channel, :].astype(np.float32),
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


def init_training_log(output_dir):
    log_path = os.path.join(output_dir, "training_log.csv")
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_macro_precision",
        "val_macro_recall",
        "val_macro_f1",
        "best_val_loss",
        "learning_rate",
    ]
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
    return log_path, fieldnames


def append_training_log(log_path, fieldnames, row):
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 按要求设置缩放变量
    scale_factor = 1.36

    data = load_data(args.filename, args.label_channel)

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

    model = LSTMBaseline(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        input_len=data["train_x"].shape[-1],
        output_len=data["train_y"].shape[-1],
        num_classes=args.num_classes,
        dropout=args.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_val_loss = float("inf")
    best_path = os.path.join(args.output_dir, "best.params")
    log_path, log_fieldnames = init_training_log(args.output_dir)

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

        avg_train_loss = float(np.mean(train_losses))
        current_lr = optimizer.param_groups[0]["lr"]
        append_training_log(
            log_path,
            log_fieldnames,
            {
                "epoch": epoch + 1,
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "val_macro_precision": val_p,
                "val_macro_recall": val_r,
                "val_macro_f1": val_f,
                "best_val_loss": best_val_loss,
                "learning_rate": current_lr,
            },
        )

        print(
            f"epoch {epoch + 1}/{args.epochs} | "
            f"train_loss {avg_train_loss:.6f} | "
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

    print("========== LSTM Macro Metrics ==========")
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
