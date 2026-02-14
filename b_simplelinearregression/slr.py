import tensorflow as tf
import numpy as np

x = np.array([1,2,3,4], dtype=float)
y = np.array([2,4,6,8], dtype=float)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, input_shape=[1])
])

model.compile(optimizer='sgd', loss='mse')
model.fit(x, y, epochs=500, verbose=0)

print(model.predict(np.array([[5]], dtype=float)))
