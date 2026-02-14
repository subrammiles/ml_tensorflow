import tensorflow as tf
import numpy as np

x = np.array([[1],[2],[3],[4]], dtype=float)
y = np.array([1,4,9,16], dtype=float)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(10, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(x, y, epochs=1000, verbose=0)

print(model.predict(np.array([[5]], dtype=float)))
