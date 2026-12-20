#####################################################################
# run __ONE__ of the following commands:
# pip install --user tensorflow (if you have no CUDA-enabled GPU)
# pip install --user tensorflow-gpu
#
# afterwards install tflearn
# pip install tflearn
# pip install --user tflearn
#
# Numpy should come bundled with tensorflow. Run this file et voila!
#####################################################################

# import tflearn

# Data loading and preprocessing
# import tflearn.datasets.mnist as mnist
# X, Y, testX, testY = mnist.load_data(one_hot=True)
import tensorflow as tf
(X_raw, Y_raw), (testX_raw, testY_raw) = tf.keras.datasets.mnist.load_data()
# 展平图像并归一化到 [0, 1]，与 tflearn 的默认行为对齐
X = X_raw.reshape(-1, 784).astype("float32") / 255.0
testX = testX_raw.reshape(-1, 784).astype("float32") / 255.0
# one-hot 编码标签
Y = tf.keras.utils.to_categorical(Y_raw, 10)
testY = tf.keras.utils.to_categorical(testY_raw, 10)

import array as ar
import numpy as np

with open("X.bin", "wb") as f:
    images = np.vstack((X, testX))
    print(images.shape)
    f.write(ar.array("f", images.flatten()))

with open("Y.bin", "wb") as f:
    labels = np.vstack((Y, testY))
    print(labels.shape)
    f.write(ar.array("f", labels.flatten()))


# 关键点说明：

# tf.keras.datasets.mnist.load_data() 返回的图像是 (N, 28, 28) 的 uint8 数组，需要展平为 784 维并归一化，
# 才能与 tflearn 的 one_hot=True 输出形状 (N, 784) 一致。

# 标签通过 to_categorical 做 one-hot 编码，得到 (N, 10) 的 float 数组，与 tflearn 的行为完全对齐。

# 替换后，你脚本中后续的所有二进制写入逻辑（np.vstack、ar.array("f", ...)、f.write）完全不需要改动。
# 这样就能彻底摆脱 tflearn 带来的版本地狱，并且未来升级 TensorFlow 时也不会再被这个库拖累。
