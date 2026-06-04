import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "result" / "result_regress"
PLOT_DIR = RESULT_DIR / "plots"


def get_font(preferred_families):
    available = {f.name for f in fm.fontManager.ttflist}
    for family in preferred_families:
        if family in available:
            return fm.FontProperties(family=family)
    return fm.FontProperties()


CN_FONT = get_font(["SimSun", "Songti SC", "STSong"])
EN_FONT = get_font(["Times New Roman", "Times", "DejaVu Serif"])

plt.rcParams["font.family"] = EN_FONT.get_name()
plt.rcParams["axes.unicode_minus"] = False


def resolve_latest_epoch(dtype_name):
    pattern = re.compile(rf"^los_step_metrics_epoch_(\d+)_{re.escape(dtype_name)}\.csv$")
    epochs = []
    for path in RESULT_DIR.glob("los_step_metrics_epoch_*_*.csv"):
        match = pattern.match(path.name)
        if match:
            epochs.append(int(match.group(1)))
    if not epochs:
        raise FileNotFoundError(f"No step metrics file found in {RESULT_DIR} for dtype={dtype_name}")
    return max(epochs)


def load_step_metrics(path):
    horizons, maes, rmses, mapes = [], [], [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            horizons.append(int(row["horizon"]))
            maes.append(float(row["MAE"]))
            rmses.append(float(row["RMSE"]))
            mapes.append(float(row["MAPE"]))
    return np.array(horizons), np.array(maes), np.array(rmses), np.array(mapes)


def load_curve_data(path):
    indices, pred_los, true_los = [], [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            indices.append(idx)
            pred_los.append(float(row["pred_los"]))
            true_los.append(float(row["true_los"]))
    if not indices:
        raise ValueError(f"No rows found in {path}")
    return np.array(indices), np.array(pred_los), np.array(true_los)


def downsample_curve(indices, pred_los, true_los, target_count=100):
    if target_count <= 0:
        raise ValueError("target_count must be positive.")
    total = len(indices)
    if total <= 1:
        return indices, pred_los, true_los

    if target_count >= total:
        return indices, pred_los, true_los

    rng = np.random.default_rng()
    pick = np.sort(rng.choice(total, size=target_count, replace=False))
    return indices[pick], pred_los[pick], true_los[pick]


def plot_metric_bars(horizons, maes, rmses, mapes, save_path):
    x = np.arange(len(horizons))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5), dpi=300)
    ax.bar(x - width, maes, width=width, label="MAE", color="#4C72B0")
    ax.bar(x, rmses, width=width, label="RMSE", color="#DD8452")
    ax.bar(x + width, mapes, width=width, label="MAPE", color="#55A868")

    ax.set_xlabel("预测步", fontproperties=CN_FONT, fontsize=13)
    ax.set_ylabel("指标值", fontproperties=CN_FONT, fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([str(h) for h in horizons], fontproperties=EN_FONT, fontsize=11)

    for label in ax.get_yticklabels():
        label.set_fontproperties(EN_FONT)
        label.set_fontsize(11)

    legend = ax.legend(frameon=False, prop=EN_FONT, loc="upper right")
    for text in legend.get_texts():
        text.set_fontproperties(EN_FONT)

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_los_curve(indices, pred_los, true_los, save_path):
    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    ax.plot(indices, true_los, color="#222222", linewidth=0.8, label="True LOS")
    ax.plot(indices, pred_los, color="#C44E52", linewidth=0.8, label="Predicted LOS")

    ax.set_xlabel("样本序号", fontproperties=CN_FONT, fontsize=13)
    ax.set_ylabel("LOS值", fontproperties=CN_FONT, fontsize=13)

    for label in ax.get_yticklabels():
        label.set_fontproperties(EN_FONT)
        label.set_fontsize(11)

    legend = ax.legend(frameon=False, prop=EN_FONT, loc="upper right")
    for text in legend.get_texts():
        text.set_fontproperties(EN_FONT)

    ax.grid(linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="test")
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--node", type=int, default=0)
    args = parser.parse_args()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    epoch = args.epoch if args.epoch is not None else resolve_latest_epoch(args.dtype)

    step_metrics_path = RESULT_DIR / f"los_step_metrics_epoch_{epoch}_{args.dtype}.csv"
    prediction_path = RESULT_DIR / f"regress_predictions_epoch_{epoch}_{args.dtype}.csv"

    horizons, maes, rmses, mapes = load_step_metrics(step_metrics_path)
    curve_indices, pred_los, true_los = load_curve_data(prediction_path)
    curve_indices, pred_los, true_los = downsample_curve(curve_indices, pred_los, true_los, target_count=100)

    metrics_plot_path = PLOT_DIR / f"metrics_bar_epoch_{epoch}_{args.dtype}.png"
    curve_plot_path = PLOT_DIR / f"los_curve_epoch_{epoch}_{args.dtype}_all.png"

    plot_metric_bars(horizons, maes, rmses, mapes, metrics_plot_path)
    plot_los_curve(curve_indices, pred_los, true_los, curve_plot_path)

    print(f"Saved: {metrics_plot_path}")
    print(f"Saved: {curve_plot_path}")


if __name__ == "__main__":
    main()
