import pandas as pd
import matplotlib.pyplot as plt

# 文件路径
file_1 = r'LOS-STTN-main/Experiment/PEMS08_loss_0.1/result/epoch_results.csv'
file_2 = r'LOS-STTN-main/Experiment/PEMS08_loss_0.01/result/epoch_results.csv'

# 读取数据
df1 = pd.read_csv(file_1)
df2 = pd.read_csv(file_2)

# 只保留需要的列
df1 = df1[['epoch', 'train_loss']]
df2 = df2[['epoch', 'train_loss']]

# 合并 loss，用于自动设置更紧凑的 y 轴范围
all_loss = pd.concat([df1['train_loss'], df2['train_loss']])
y_min = all_loss.min()
y_max = all_loss.max()
margin = (y_max - y_min) * 0.05  # 留 5% 边距

# 绘图
plt.figure(figsize=(16, 9))

plt.plot(df1['epoch'], df1['train_loss'], linewidth=2.5, label='lr=0.1')
plt.plot(df2['epoch'], df2['train_loss'], linewidth=2.5, label='lr=0.01')

# 坐标轴与标题
plt.xlabel('Epoch', fontname='Times New Roman', fontsize=16)
plt.ylabel('Train Loss', fontname='Times New Roman', fontsize=16)
plt.title('Training Loss Curve', fontname='Times New Roman', fontsize=18)

# 关键：缩小 y 轴范围，让波动更明显
plt.ylim(y_min - margin, y_max + margin)

# 刻度字体
ax = plt.gca()
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontname('Times New Roman')
    label.set_fontsize(15)

# 图例
plt.legend(prop={'family': 'Times New Roman', 'size': 15})

# 网格与布局
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

plt.show()

# 保存图片
# plt.savefig('training_loss_curve.png', dpi=600, bbox_inches='tight')
