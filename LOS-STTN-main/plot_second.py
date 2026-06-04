import matplotlib.pyplot as plt
import numpy as np
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties

# =========================
# 自动检测字体
# =========================
available_fonts = {f.name for f in fm.fontManager.ttflist}

# 中文优先：宋体
cn_font_name = None
for name in ['SimSun', 'Songti SC', 'STSong']:
    if name in available_fonts:
        cn_font_name = name
        break

# 英文字体：Times New Roman
en_font_name = 'Times New Roman' if 'Times New Roman' in available_fonts else 'DejaVu Serif'

if cn_font_name is None:
    raise RuntimeError(
        "未检测到宋体相关字体（SimSun / Songti SC / STSong）。"
        "请先在系统中安装宋体，或把代码中的中文字体改为你电脑已有的中文字体。"
    )

font_cn = FontProperties(family=cn_font_name, size=14)
font_en = FontProperties(family=en_font_name, size=12)

plt.rcParams['axes.unicode_minus'] = False

# =========================
# 数据
# =========================
labels = [
    '时间✓ 空间× 注意力残差✓',
    '时间× 空间✓ 注意力残差✓',
    '时间✓ 空间✓ 注意力残差×',
    '时间✓ 空间✓ 注意力残差✓'
]

m_pre = [0.577, 0.580, 0.593, 0.602]
m_recall = [0.571, 0.570, 0.591, 0.600]
m_f1 = [0.575, 0.575, 0.592, 0.601]

x = np.arange(len(labels))
width = 0.25

# =========================
# 绘图
# =========================
fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(x - width, m_pre, width, label='M-Pre')
ax.bar(x, m_recall, width, label='M-Recall')
ax.bar(x + width, m_f1, width, label='M-F1')

# 中文：宋体
ax.set_xlabel('消融组合', fontproperties=font_cn, fontsize=14)
ax.set_ylabel('指标值', fontproperties=font_cn, fontsize=14)

# 横坐标标签：中文用宋体
ax.set_xticks(x)
ax.set_xticklabels(labels, fontproperties=font_cn, fontsize=11)

# 纵坐标数字：Times New Roman
for label in ax.get_yticklabels():
    label.set_fontproperties(font_en)
    label.set_fontsize(12)

# 图例：Times New Roman
ax.legend(prop=font_en, fontsize=12)

ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_ylim(0.55, 0.61)

plt.tight_layout()
plt.show()

# 保存高清图
# plt.savefig('ablation_results.png', dpi=600, bbox_inches='tight')
