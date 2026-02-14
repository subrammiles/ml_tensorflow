import tensorflow as tf
import numpy as np
x = np.array([[1],[2],[3],[4],[5],[6]], dtype=float)
y = np.array([0,0,0,1,1,1], dtype=float)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy')
model.fit(x, y, epochs=300, verbose=0)

print(model.predict(np.array([[4]], dtype=float)))

# Output → Probability (like 0.85 → likely pass)