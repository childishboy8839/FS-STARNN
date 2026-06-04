# -*- coding: utf-8 -*-
"""
HA baseline for LOS classification.

This script includes model fitting and evaluation. The HA prediction is the
rounded historical mean LOS label for each node and prediction horizon,
computed from the training targets.
"""

import argparse
import csv
import os

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="HA baseline for LOS classification.")
    parser.add_argument(
        "--filename",
        default=os.path.join(BASE_DIR, "PEMS08", "pems08_r1_d0_w0_2loss_crossattention_1.npz"),
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "Experiment", "BASELINE_HA"),
    )
    parser.add_argument("--label-channel", type=int, default=-1)
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    return parser.parse_args()


def load_npz(filename):
    data = np.load(filename)
    return {
        "train_target": data["train_target"],
        "val_target": data["val_target"],
        "test_target": data["test_target"],
    }


class HABaseline:
    def __init__(self, num_classes=6):
        self.num_classes = num_classes
        self.pred_by_node_horizon = None

    def fit(self, train_labels):
        # train_labels: [B, N, T]
        mean_labels = np.mean(train_labels, axis=0)
        self.pred_by_node_horizon = np.rint(mean_labels).astype(np.int64)
        self.pred_by_node_horizon = np.clip(
            self.pred_by_node_horizon,
            0,
            self.num_classes - 1,
        )

    def predict(self, num_samples):
        if self.pred_by_node_horizon is None:
            raise RuntimeError("Call fit() before predict().")
        return np.broadcast_to(
            self.pred_by_node_horizon[None, :, :],
            (num_samples,) + self.pred_by_node_horizon.shape,
        ).copy()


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


def evaluate(y_true, y_pred, num_classes):
    precision, recall, f1, cm = compute_macro_metrics(y_true, y_pred, num_classes)
    horizon_rows = []
    for horizon in range(y_true.shape[-1]):
        hp, hr, hf, _ = compute_macro_metrics(
            y_true[:, :, horizon],
            y_pred[:, :, horizon],
            num_classes,
        )
        horizon_rows.append({
            "horizon": horizon,
            "macro_precision": hp,
            "macro_recall": hr,
            "macro_f1": hf,
        })
    return precision, recall, f1, cm, horizon_rows


def save_metrics(output_dir, split, precision, recall, f1, cm, horizon_rows):
    os.makedirs(output_dir, exist_ok=True)
    overall_path = os.path.join(output_dir, f"{split}_overall_metrics.csv")
    horizon_path = os.path.join(output_dir, f"{split}_horizon_metrics.csv")

    with open(overall_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "macro_precision", "macro_recall", "macro_f1"],
        )
        writer.writeheader()
        writer.writerow({
            "split": split,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
        })

    with open(horizon_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["horizon", "macro_precision", "macro_recall", "macro_f1"],
        )
        writer.writeheader()
        writer.writerows(horizon_rows)

    np.save(os.path.join(output_dir, f"{split}_confusion_matrix.npy"), cm)


def main():
    args = parse_args()
    data = load_npz(args.filename)

    train_labels = data["train_target"][:, :, args.label_channel, :].astype(np.int64)
    target_key = f"{args.split}_target"
    y_true = data[target_key][:, :, args.label_channel, :].astype(np.int64)

    model = HABaseline(num_classes=args.num_classes)
    model.fit(train_labels)
    y_pred = model.predict(num_samples=y_true.shape[0])

    precision, recall, f1, cm, horizon_rows = evaluate(
        y_true,
        y_pred,
        args.num_classes,
    )

    save_metrics(args.output_dir, args.split, precision, recall, f1, cm, horizon_rows)

    print("========== HA Macro Metrics ==========")
    print(f"split: {args.split}")
    print(f"Macro Precision: {precision:.6f}")
    print(f"Macro Recall:    {recall:.6f}")
    print(f"Macro F1:        {f1:.6f}")
    print("Confusion Matrix:")
    print(cm)
    print("Horizon metrics saved to:", args.output_dir)


if __name__ == "__main__":
    main()
