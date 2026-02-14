import tensorflow as tf

# ===============================
# 1️⃣ Create the Strategy
# ===============================
strategy = tf.distribute.MirroredStrategy()

print("Number of devices:", strategy.num_replicas_in_sync)

# ===============================
# 2️⃣ Prepare the Data
# ===============================
(train_images, train_labels), (test_images, test_labels) = \
    tf.keras.datasets.mnist.load_data()

train_images = train_images / 255.0
test_images = test_images / 255.0

train_dataset = tf.data.Dataset.from_tensor_slices(
    (train_images, train_labels)).shuffle(60000).batch(64)

test_dataset = tf.data.Dataset.from_tensor_slices(
    (test_images, test_labels)).batch(64)

# ===============================
# 3️⃣ Define the Model inside the Scope
# ===============================
with strategy.scope():
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10)
    ])

    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

# ===============================
# 4️⃣ Train the Model
# ===============================
model.fit(train_dataset, epochs=5)

# ===============================
# 5️⃣ Evaluate
# ===============================
test_loss, test_acc = model.evaluate(test_dataset)
print("\nTest accuracy:", test_acc)
