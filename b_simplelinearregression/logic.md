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


Compile the Model
model.compile(optimizer='sgd', loss='mse')

🔹 optimizer='sgd'

SGD = Stochastic Gradient Descent

It updates:

weight

bias

to reduce error.

🔹 loss='mse'

MSE = Mean Squared Error

Formula:

MSE = average((actual - predicted)²)


If prediction is far → loss is big
If prediction is close → loss is small

Goal: minimize loss.

5️⃣ Train the Model
model.fit(x, y, epochs=500, verbose=0)


This is where learning happens.

Model predicts y

Calculates error

Adjusts weight and bias

Repeats 500 times

Each epoch:

Goes through all data once

After 500 epochs,
weight ≈ 2
bias ≈ 0