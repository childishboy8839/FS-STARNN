import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置全局字体为宋体
# 在大部分系统中可以通过以下方式设置
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(14, 8), dpi=300)
ax.set_axis_off()

# --- 顶部四个主步骤 ---
step_boxes = [
    (0.05, 0.9, 0.2, 0.08, "1. 输入\n图结构与节点特征", "#dae8fc"),
    (0.3, 0.9, 0.2, 0.08, "2. 邻接矩阵\n(添加自环 + 归一化)", "#d5e8d4"),
    (0.55, 0.9, 0.2, 0.08, "3. 图聚合\n聚合与更新节点表示", "#fff2cc"),
    (0.8, 0.9, 0.15, 0.08, "4. 输出\n更新后的节点特征", "#f8cecc")
]

for x, y, w, h, text, color in step_boxes:
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", facecolor=color, edgecolor="gray")
    ax.add_patch(rect)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=11, fontweight='bold')

# --- 箭头绘制 (示意) ---
ax.annotate('', xy=(0.3, 0.94), xytext=(0.25, 0.94), arrowprops=dict(arrowstyle="->", color='black', lw=1.5))
ax.annotate('', xy=(0.55, 0.94), xytext=(0.5, 0.94), arrowprops=dict(arrowstyle="->", color='black', lw=1.5))
ax.annotate('', xy=(0.8, 0.94), xytext=(0.75, 0.94), arrowprops=dict(arrowstyle="->", color='black', lw=1.5))

# --- 区域 1: 输入部分 ---
input_area = patches.Rectangle((0.02, 0.2), 0.25, 0.65, linewidth=1, edgecolor='blue', facecolor='none', linestyle='--')
ax.add_patch(input_area)
ax.text(0.145, 0.82, "图结构: $V, E$", bbox=dict(facecolor='#dae8fc', edgecolor='none'), ha='center')
# 此处省略复杂的节点图绘制代码，直接标注
ax.text(0.145, 0.45, "节点特征矩阵 $X: R^{F_{in}}$", bbox=dict(facecolor='#dae8fc', edgecolor='none'), ha='center')

# --- 区域 2: 矩阵处理 ---
proc_area = patches.Rectangle((0.28, 0.2), 0.25, 0.65, linewidth=1, edgecolor='green', facecolor='none', linestyle='--')
ax.add_patch(proc_area)
ax.text(0.405, 0.82, "邻接矩阵 $A \in R^{N \times N}$", bbox=dict(facecolor='#d5e8d4', edgecolor='none'), ha='center')
ax.text(0.405, 0.55, "自环矩阵 $K = A + I$", bbox=dict(facecolor='#d5e8d4', edgecolor='none'), ha='center')
ax.text(0.405, 0.25, "度矩阵 $D_{ii} = \sum_{j} \tilde{A}_{ij}$", bbox=dict(facecolor='#d5e8d4', edgecolor='none'), ha='center')

# --- 区域 3: 聚合模块 ---
agg_area = patches.Rectangle((0.54, 0.2), 0.35, 0.65, linewidth=1, edgecolor='orange', facecolor='none', linestyle='--')
ax.add_patch(agg_area)
ax.text(0.715, 0.82, r"$H^{(l+1)} = \sigma(\tilde{A} H^{(l)} W^{(l)} + b^{(l)})$", bbox=dict(facecolor='#fff2cc', edgecolor='none'), ha='center', fontsize=12)

# 子模块标注
ax.text(0.6, 0.72, "(1) 特征变换", ha='center', fontsize=9)
ax.text(0.72, 0.72, "(2) 邻域聚合", ha='center', fontsize=9)
ax.text(0.84, 0.72, "(3) 激活层", ha='center', fontsize=9)

ax.text(0.715, 0.25, "堆叠 $L$ 层 GCN\n$H^{(L)} = GCN^{(L)}(X, A)$", bbox=dict(facecolor='#fff2cc', edgecolor='none'), ha='center')

# --- 区域 4: 应用场景 ---
out_area = patches.Rectangle((0.9, 0.2), 0.15, 0.65, linewidth=1, edgecolor='red', facecolor='none', linestyle='--')
ax.add_patch(out_area)
ax.text(0.975, 0.82, "$H^{(L)} \in R^{N \times F_{out}}$", ha='center')
ax.text(0.975, 0.5, "应用场景", bbox=dict(facecolor='#dae8fc', edgecolor='none'), ha='center')
ax.text(0.975, 0.45, "● 分类\n● 链路预测\n● 图聚类", ha='left', va='top', fontsize=9)

# --- 底部图例 ---
legend_items = [
    ("#7ac7e2", "图结构"), ("#dae8fc", "输入"), ("#d5e8d4", "矩阵处理"), 
    ("#fff2cc", "聚合模块"), ("#f8cecc", "输出")
]
for i, (col, lab) in enumerate(legend_items):
    ax.add_patch(patches.Rectangle((0.1+i*0.15, 0.1), 0.03, 0.03, facecolor=col))
    ax.text(0.14+i*0.15, 0.115, lab, va='center', fontsize=10)

plt.show()
