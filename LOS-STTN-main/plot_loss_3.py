import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

# =========================
# 全局字体设置：英文用 Times New Roman
# =========================
rcParams['font.family'] = 'Times New Roman'
rcParams['axes.unicode_minus'] = False

# =========================
# 文件路径
# =========================
file_1 = r'LOS-STTN-main/Experiment/PEMS08_loss_0.1/result/epoch_results.csv'
file_2 = r'LOS-STTN-main/Experiment/PEMS08_loss_0.01/result/epoch_results.csv'

# =========================
# 读取数据
# =========================
df1 = pd.read_csv(file_1)[['epoch', 'train_loss']]
df2 = pd.read_csv(file_2)[['epoch', 'train_loss']]

# =========================
# 创建网格布局
# =========================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# =========================
# 左图：两条训练曲线对比
# =========================
axes[0].plot(df1['epoch'], df1['train_loss'], linewidth=2.2, label='loss=0.1')
axes[0].plot(df2['epoch'], df2['train_loss'], linewidth=2.2, label='loss=0.01')

axes[0].set_xlabel('Epoch', fontsize=14)
axes[0].set_ylabel('Train Loss', fontsize=14)
axes[0].legend(fontsize=12)
axes[0].grid(True, linestyle='--', alpha=0.5)

# 调整刻度字体
axes[0].tick_params(axis='both', labelsize=12)

# =========================
# 右图：单条训练曲线，y轴聚焦 1.6 附近
# =========================
axes[1].plot(df1['epoch'], df1['train_loss'], linewidth=2.2, label='loss=0.1')

axes[1].set_xlabel('Epoch', fontsize=14)
axes[1].set_ylabel('Train Loss', fontsize=14)
axes[1].legend(fontsize=12)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].set_ylim(1.55, 1.65)

# 调整刻度字体
axes[1].tick_params(axis='both', labelsize=12)

# =========================
# 自动调整布局
# =========================
plt.tight_layout()
plt.show()

# 如需保存高清图片，取消下面注释
# plt.savefig('training_loss_grid.png', dpi=600, bbox_inches='tight')
