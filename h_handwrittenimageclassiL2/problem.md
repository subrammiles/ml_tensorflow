This tutorial trains a model to recognize handwritten digit images from the MNIST dataset — just like the beginner tutorial does. The difference here is that it uses:

✅ A more flexible API (Keras subclassing instead of Sequential)
✅ A custom training loop using tf.GradientTape
✅ More control over how training happens
📌 But the core task is still:

Classify images of handwritten digits (0–9) correctly.