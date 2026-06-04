# -*- coding: utf-8 -*-
"""
PeMS08 分类结果热力图
仅保留：Macro-Precision、Macro-Recall、Macro-F1
"""

import numpy as np
import matplotlib.pyplot as plt

# 字体设置
plt.rcParams['font.sans-serif'] = ['SimSun']   # 没有宋体可改为 ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 模型名称
models = ['ARIMA', 'STTN', 'ASTGNN', 'DSTAGNN', 'K-STTN', 'STCANN']

# 指标名称
metrics = ['M-Pre', 'M-Recall', 'M-F1']

# PeMS08 分类指标数据
data = np.array([
    [0.47, 0.42, 0.38],  # ARIMA
    [0.59, 0.59, 0.59],  # STTN
    [0.58, 0.58, 0.58],  # ASTGNN
    [0.58, 0.58, 0.58],  # DSTAGNN
    [0.60, 0.60, 0.60],  # K-STTN
    [0.62, 0.62, 0.62]   # STCANN
])

fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

# 绘制热力图
im = ax.imshow(data, cmap='Blues', aspect='auto')

# 坐标轴标签
ax.set_xticks(np.arange(len(metrics)))
ax.set_yticks(np.arange(len(models)))
ax.set_xticklabels(metrics, fontsize=12)
ax.set_yticklabels(models, fontsize=12)


# 在每个单元格中添加数值
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        value = data[i, j]
        ax.text(
            j, i, f'{value:.2f}',
            ha='center', va='center',
            color='black', fontsize=11
        )

# 添加颜色条
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Value', fontsize=12)

# 美化边框
ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)

plt.tight_layout()
plt.savefig('STCANN_PeMS08_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()
