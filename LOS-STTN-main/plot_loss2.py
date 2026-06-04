import pandas as pd
import matplotlib.pyplot as plt

# 文件路径
file_path = r'LOS-STTN-main/Experiment/PEMS08_loss_0.1/result/epoch_results.csv'

# 读取数据
df = pd.read_csv(file_path)

# 只保留需要的列
df = df[['epoch', 'train_loss']]

# 绘图
plt.figure(figsize=(12, 7))
plt.plot(df['epoch'], df['train_loss'], linewidth=2.5, label='lr=0.1')

# 坐标轴与标题
plt.xlabel('Epoch', fontname='Times New Roman', fontsize=16)
plt.ylabel('Train Loss', fontname='Times New Roman', fontsize=16)
plt.title('Training Loss Curve', fontname='Times New Roman', fontsize=18)

# 让 y 轴集中在 1.6 附近，波动更明显
plt.ylim(1.55, 1.65)

# 刻度字体
ax = plt.gca()
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontname('Times New Roman')
    label.set_fontsize(13)

# 图例
plt.legend(prop={'family': 'Times New Roman', 'size': 13})

# 网格
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

# 如需保存图片，取消下面注释
# plt.savefig('training_loss_curve_single.png', dpi=600, bbox_inches='tight')
