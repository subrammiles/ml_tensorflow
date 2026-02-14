
# Load a dataset:

Load and prepare the MNIST dataset. 

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()


| Variable | Meaning                             |
| -------- | ----------------------------------- |
| x_train  | Images for learning                 |
| y_train  | Correct answers for training images |
| x_test   | Images for testing                  |
| y_test   | Correct answers for testing images  |


# x_train

x_train =>Training images (Images the model learns from)

Example:
If you do x_train.shape

(60000, 28, 28)

It means:
60000 images
Each image = 28 rows
Each row = 28 pixel values

So:
x_train[0] → First image
x_train[1] → Second image
...
x_train[59999] → Last image

Think of it like:

x_train =
[
   image1 (28x28),
   image2 (28x28),
   image3 (28x28),
   ...
   image60000 (28x28)
]


So it’s a 3D array.

# y_train
y_train has shape:

(60000,)

That means:

One label per image

If x_train[0] is an image of 5

Then y_train[0] = 5

They match by index.


# Why Divide by 255?
x_train = x_train / 255.0
x_test = x_test / 255.0

The pixel values of the images range from 0 through 255.

Original pixel values:0 to 255
Neural networks work better when numbers are small.

So we scale them to: 0 to 1

By dividing:
Scale these values to a range of 0 to 1 by dividing the values by 255.0. This also converts the sample data from integers to floating-point numbers:

Before:
0, 34, 200, 255
After:
0.0, 0.13, 0.78, 1.0
Neural networks need float values for math.

# model
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

Flatten:
It converts a 2D image into a 1D array.
Your MNIST image shape is: 28 × 28

But a Dense layer only accepts 1D input (a vector).

So we must convert:
28 × 28  →  784
Because:
28 × 28 = 784 pixels

🎯 Example

Before Flatten:
[[0, 0, 255, ...],
 [34, 12, 89, ...],
 ...
]
After Flatten:
[0, 0, 255, 34, 12, 89, ...]  ← 784 numbers in one line

# Dense
tf.keras.layers.Dense(128, activation='relu')

Dense means A fully connected layer.

Every input connects to every neuron.

What does `Dense(128)` mean?

It creates:

* 128 neurons
* Each neuron has its own weights and bias

Each neuron calculates:

Output = (Input × Weights) + Bias

Then applies activation function (`relu` here).

Dense layers:

* Learn patterns
* Extract features
* Make decisions

They are the "thinking" part of the network.



# Why 2 Dense Layers Here?

First Dense:
Dense(128, activation='relu')
* Learns features from image
* 128 neurons = 128 feature detectors

Second Dense:
Dense(10, activation='softmax')

* 10 neurons because MNIST has digits 0–9
* Each neuron represents probability of one digit
* `softmax` converts output to probabilities

Example output:
[0.01, 0.02, 0.90, 0.01, ...]

Meaning:
90% confident it's digit 2.


Why Flatten + Dense Together?

Because:

* Images are 2D (28×28)
* Dense needs 1D input
* Flatten prepares data
* Dense learns patterns


🧩 Simple Analogy

Imagine:

* Flatten → Unroll a paper into a long strip
* Dense → Many experts analyze that strip
* Final Dense → Voting system to decide the digit


# ✅ Summary

| Layer      | Purpose                         |
| ---------- | ------------------------------- |
| Flatten    | Convert 2D image to 1D vector   |
| Dense(128) | Learn image features            |
| Dense(10)  | Output probabilities for digits |

