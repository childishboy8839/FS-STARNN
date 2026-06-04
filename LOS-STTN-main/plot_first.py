import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

# =========================
# 字体设置
# =========================
font_cn = FontProperties(family='SimSun', size=14)              # 中文：宋体
font_en = FontProperties(family='Times New Roman', size=12)     # 英文：Times New Roman

plt.rcParams['axes.unicode_minus'] = False

# =========================
# 数据
# =========================
models = ['HA', 'ARIMA', 'LSTM', 'STTN', 'FS-STARNN']
m_pre = [0.374, 0.471, 0.521, 0.577, 0.602]
m_recall = [0.231, 0.470, 0.514, 0.572, 0.600]
m_f1 = [0.201, 0.470, 0.518, 0.576, 0.601]

x = np.arange(len(models))
width = 0.25

# =========================
# 绘图
# =========================
fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(x - width, m_pre, width, label='M-Pre')
ax.bar(x, m_recall, width, label='M-Recall')
ax.bar(x + width, m_f1, width, label='M-F1')

# =========================
# 坐标轴与标题
# =========================
ax.set_xlabel('模型', fontproperties=font_cn, fontsize=14)
ax.set_ylabel('指标值', fontproperties=font_cn, fontsize=14)


ax.set_xticks(x)
ax.set_xticklabels(models, fontproperties=font_en, fontsize=12)

# 设置y轴刻度字体为 Times New Roman
for label in ax.get_yticklabels():
    label.set_fontproperties(font_en)
    label.set_fontsize(12)

# 图例字体为 Times New Roman
legend = ax.legend(prop=font_en, fontsize=12)

# 网格线
ax.grid(axis='y', linestyle='--', alpha=0.5)

# y轴范围
ax.set_ylim(0, 0.7)

plt.tight_layout()
plt.show()
