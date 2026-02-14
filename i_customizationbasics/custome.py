import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------
# 1️⃣ Create simple training data
# -----------------------------------
X = tf.constant([1, 2, 3, 4], dtype=tf.float32)
Y = tf.constant([0, -1, -2, -3], dtype=tf.float32)

# -----------------------------------
# 2️⃣ Define Model
# -----------------------------------
class Model(tf.Module):
    def __init__(self):
        # Initialize variables
        self.w = tf.Variable(5.0)
        self.b = tf.Variable(0.0)

    def __call__(self, x):
        return self.w * x + self.b

# Create model instance
model = Model()

# -----------------------------------
# 3️⃣ Define Loss Function
# -----------------------------------
def loss(predicted_y, target_y):
    return tf.reduce_mean(tf.square(predicted_y - target_y))

# -----------------------------------
# 4️⃣ Define Training Step
# -----------------------------------
def train(model, x, y, learning_rate):
    with tf.GradientTape() as tape:
        current_loss = loss(model(x), y)

    # Compute gradients
    dw, db = tape.gradient(current_loss, [model.w, model.b])

    # Update variables
    model.w.assign_sub(learning_rate * dw)
    model.b.assign_sub(learning_rate * db)

    return current_loss

# -----------------------------------
# 5️⃣ Training Loop
# -----------------------------------
learning_rate = 0.01
epochs = 100

print("Starting training...")
for epoch in range(epochs):
    current_loss = train(model, X, Y, learning_rate)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {current_loss.numpy():.4f}, "
              f"w = {model.w.numpy():.4f}, b = {model.b.numpy():.4f}")

print("\nTraining complete!")
print(f"Final weight (w): {model.w.numpy():.4f}")
print(f"Final bias (b): {model.b.numpy():.4f}")

# -----------------------------------
# 6️⃣ Plot Results
# -----------------------------------
plt.scatter(X, Y, label="Original Data")
plt.plot(X, model(X), color='red', label="Model Prediction")
plt.legend()
plt.show()
