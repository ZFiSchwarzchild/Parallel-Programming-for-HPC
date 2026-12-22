# gen_data.py  (纯 numpy + tensorflow 2.x 即可)
import numpy as np
import array as ar
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# 1) 加载 MNIST
(Xtr, Ytr), (Xte, Yte) = mnist.load_data()

# 2) 展平 + 归一化 + one-hot
Xtr = Xtr.reshape(-1, 784).astype(np.float32) / 255.0
Xte = Xte.reshape(-1, 784).astype(np.float32) / 255.0
Ytr = to_categorical(Ytr, 10).astype(np.float32)
Yte = to_categorical(Yte, 10).astype(np.float32)

# 3) 拼接：前 55000 训练，后 10000 测试（和 C++ 的偏移量对应）
X = np.vstack((Xtr, Xte))   # (70000, 784)
Y = np.vstack((Ytr, Yte))   # (70000, 10)
print("X:", X.shape, "Y:", Y.shape)

# 4) 随机初始化权重（C++ 中 weights 形状是 [10, 784] 行优先）
rng = np.random.default_rng(42)
A = (rng.standard_normal((10, 784)) * 0.01).astype(np.float32)
b = np.zeros(10, dtype=np.float32)

# 5) 写出（小端 float32，与 C++ 一致）
def dump(path, arr):
    with open(path, "wb") as f:
        arr.astype(np.float32).tofile(f)

dump("X.bin", X)
dump("Y.bin", Y)
dump("A.bin", A)
dump("b.bin", b)

print("sizes:",
      len(open("X.bin","rb").read()),   # 70000*784*4 = 219520000
      len(open("Y.bin","rb").read()),   # 70000*10*4  = 2800000
      len(open("A.bin","rb").read()),   # 10*784*4    = 31360
      len(open("b.bin","rb").read()))   # 10*4        = 40