# load data
Load and Prepare the Data

Just like the beginner version:

Load MNIST dataset

Scale pixel values from 0–255 → 0–1

Add a channel dimension so Conv layers can process the image

x_train = x_train[..., tf.newaxis].astype("float32")


This makes each image shape:

(28, 28, 1)  // height, width, channel


So the model knows it’s an image

# Create Dataset Pipelines

Instead of feeding arrays directly to the model, it puts them into a tf.data.Dataset with:

✔ Shuffling — so training sees random examples
✔ Batching — training in chunks (e.g., 32 images at a time)

train_ds = tf.data.Dataset.from_tensor_slices(...)


This is more efficient and scalable.

# Define the Model (Subclassing API)

Rather than using a simple Sequential model, the tutorial shows building one with a class so you can control the forward pass:

class MyModel(Model):
    def __init__(self):
        ...
    def call(self, x):
        ...


This model includes:

Convolution layer to find patterns

Flatten to make data 1D

Dense layers to do classification


# Write Training and Test Functions

This is the key advanced part.

Instead of calling model.fit(), the tutorial creates:

@tf.function
def train_step(images, labels):
    ...
This lets you manually:

✅ Compute predictions
✅ Compute loss
✅ Compute gradients
✅ Apply optimizer updates

So you see how training works under the hood.


# Run the Training Loop

Instead of model.fit(), the code loops manually over epochs and batches:

for epoch in range(EPOCHS):
    ...
    for images, labels in train_ds:
        train_step(images, labels)


This gives more control and lets you print metrics yourself.

# Evaluate the Model

After training, it runs the same logic on test data:

for test_images, test_labels in test_ds:
    test_step(test_images, test_labels)


And prints loss & accuracy.