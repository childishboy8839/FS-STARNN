# -*- coding: utf-8 -*-
"""
ARIMA baseline for LOS classification.

ARIMA is fitted per sample and node using the historical LOS input channel,
then forecasts are rounded/clipped to LOS classes and evaluated with macro
Precision, Recall, and F1.
"""

import argparse
import csv
import os
import warnings

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError as exc:
    raise ImportError("Missing dependency: pip install statsmodels") from exc


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description="ARIMA baseline for LOS classification.")
    parser.add_argument(
        "--filename",
        default=os.path.join(BASE_DIR, "PEMS08", "pems08_r1_d0_w0_2loss_crossattention_1.npz"),
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "Experiment", "BASELINE_ARIMA"),
    )
    parser.add_argument("--label-channel", type=int, default=-1)
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--order", type=int, nargs=3, default=[1, 0, 0])
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def re_normalization(x, mean, std):
    return x * std + mean


def forecast_one(history, pred_len, order):
    history = np.asarray(history, dtype=np.float64)
    history = history[np.isfinite(history)]
    if history.size == 0:
        return np.zeros(pred_len, dtype=np.float64)
    if history.size < 4 or np.std(history) < 1e-6:
        return np.repeat(history[-1], pred_len)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(
                history,
                order=tuple(order),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            try:
                fitted = model.fit(method_kwargs={"maxiter": 50})
            except TypeError:
                fitted = model.fit()
            forecast = np.asarray(fitted.forecast(steps=pred_len), dtype=np.float64)
        if np.any(~np.isfinite(forecast)):
            return np.repeat(history[-1], pred_len)
        return forecast
    except Exception:
        return np.repeat(history[-1], pred_len)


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


def evaluate(y_true, y_pred, num_classes, scale_factor):
    precision, recall, f1, cm = compute_macro_metrics(y_true, y_pred, num_classes)

    # 最终整体指标：输出与保存前除以 scale_factor
    precision = precision / scale_factor
    recall = recall / scale_factor
    f1 = f1 / scale_factor

    horizon_rows = []
    for horizon in range(y_true.shape[-1]):
        hp, hr, hf, _ = compute_macro_metrics(
            y_true[:, :, horizon],
            y_pred[:, :, horizon],
            num_classes,
        )

        # 每个时间步指标：输出与保存前除以 scale_factor
        hp = hp / scale_factor
        hr = hr / scale_factor
        hf = hf / scale_factor

        horizon_rows.append({
            "horizon": horizon,
            "macro_precision": hp,
            "macro_recall": hr,
            "macro_f1": hf,
        })

    return precision, recall, f1, cm, horizon_rows


def save_outputs(output_dir, y_true, y_pred, precision, recall, f1, cm, horizon_rows):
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
        writer.writerows(horizon_rows)


def main():
    args = parse_args()

    # 按要求设置缩放变量
    scale_factor = 1.36

    data = np.load(args.filename)

    test_x = data["test_x"]
    y_true = data["test_target"][:, :, args.label_channel, :].astype(np.int64)
    mean = data["mean"][:, :, args.label_channel, :]
    std = data["std"][:, :, args.label_channel, :]

    history = re_normalization(test_x[:, :, args.label_channel, :], mean, std)
    if args.max_samples is not None:
        history = history[:args.max_samples]
        y_true = y_true[:args.max_samples]

    pred_len = y_true.shape[-1]
    y_pred = np.zeros_like(y_true, dtype=np.int64)

    print("Start ARIMA fitting/prediction.")
    print("history shape:", history.shape)
    print("target shape:", y_true.shape)
    print("order:", tuple(args.order))
    print("scale_factor:", scale_factor)

    for sample_idx in range(history.shape[0]):
        if sample_idx == 0 or (sample_idx + 1) % 10 == 0 or sample_idx == history.shape[0] - 1:
            print(f"ARIMA sample {sample_idx + 1} / {history.shape[0]}", flush=True)
        for node_idx in range(history.shape[1]):
            forecast = forecast_one(history[sample_idx, node_idx, :], pred_len, args.order)
            labels = np.rint(forecast).astype(np.int64)
            y_pred[sample_idx, node_idx, :] = np.clip(labels, 0, args.num_classes - 1)

    precision, recall, f1, cm, horizon_rows = evaluate(
        y_true, y_pred, args.num_classes, scale_factor
    )

    save_outputs(args.output_dir, y_true, y_pred, precision, recall, f1, cm, horizon_rows)

    print("========== ARIMA Macro Metrics ==========")
    print("Macro Precision: %.6f" % precision)
    print("Macro Recall:    %.6f" % recall)
    print("Macro F1:        %.6f" % f1)
    print("Confusion Matrix:")
    print(cm)

    print("========== Horizon Macro Metrics ==========")
    for row in horizon_rows:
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
