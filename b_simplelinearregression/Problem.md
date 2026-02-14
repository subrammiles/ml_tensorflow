Learn relation: y = 2x

Problem:

If x = 1,2,3,4
y = 2,4,6,8

| x | y |
| - | - |
| 1 | 2 |
| 2 | 4 |
| 3 | 6 |
| 4 | 8 |

Clearly:

y = 2x


The model does NOT know this formula.
It will try to discover it.


Build the Model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, input_shape=[1])
])


Let’s break this carefully.

🔹 Sequential

Means:

Layers are stacked one after another.

🔹 Dense(1)

Dense layer = fully connected layer.

1 means:

One neuron (one output value).

Internally, this neuron does:

output = (input × weight) + bias


So mathematically, your model is:

y = wx + b


It starts with random values of:

weight (w)

bias (b)