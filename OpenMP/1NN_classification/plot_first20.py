import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无显示器环境也能出图；有 GUI 可去掉这行
import matplotlib.pyplot as plt

# 读取导出的二进制数据
X = np.fromfile("X.bin", dtype=np.float32).reshape(-1, 28, 28)
Y = np.fromfile("Y.bin", dtype=np.float32).reshape(-1, 10)
labels = Y.argmax(axis=1)

# 画前 20 张，4 行 5 列
fig, axes = plt.subplots(4, 5, figsize=(10, 8))
for i, ax in enumerate(axes.flat):
    ax.imshow(X[i], cmap="gray")
    ax.set_title(f"#{i}  label={labels[i]}", fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.savefig("first20.png", dpi=120)
print("saved first20.png")