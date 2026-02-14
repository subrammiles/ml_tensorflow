Distributed training with Keras

Absolutely — let’s walk through the **TensorFlow Distributed Training with Keras** tutorial step-by-step in simple terms and also explain the **runnable code**.

📌 **Link you shared:**
[https://www.tensorflow.org/tutorials/distribute/keras](https://www.tensorflow.org/tutorials/distribute/keras)

---

## 🧠 **What Is the Problem This Tutorial Solves?**

When training deep learning models:

✔ On a **single machine**, training can be slow
✔ On **multiple GPUs or multiple machines**, training can be much faster

This tutorial shows how to **distribute training** — i.e., train your Keras model using:

🔹 Multiple GPUs on one machine
🔹 Multiple machines across a network

---

## 🤔 **What Is Distributed Training?**

Normally, training looks like:

```
Model + Data → GPU/CPU → Train → Update
```

In distributed training:

```
Model + Data → Multiple GPUs/TPUs/Machines
       ↓
Combine gradients → Update Model
```

So the model trains **faster** by splitting work across devices.

---

## 📌 **Two Main Strategies in TF**

### 🔹 `MirroredStrategy`

Used when you have **multiple GPUs on one machine**.

Each GPU:

* Gets a copy of the model
* Trains on a subset of the data
* Gradients are combined (synchronized)
* Model weights are updated

### 🔹 `MultiWorkerMirroredStrategy`

Used when you want to distribute training **across multiple machines** (cluster).

---

## 📍 In This Tutorial

They show how to use:

👉 **tf.distribute.MirroredStrategy**

to train a Keras model in parallel on multiple GPUs.

---

## 🧠 Step-by-Step Explanation

### ▶️ Step 1: Import TensorFlow

```python
import tensorflow as tf
```

Nothing special — normal import.

---

### ▶️ Step 2: Create a Strategy

```python
strategy = tf.distribute.MirroredStrategy()
```

This tells TensorFlow:

> “Use all available GPUs and keep them synchronized.”

---

### ▶️ Step 3: Put Model Building Inside Strategy Scope

This is the most important part:

```python
with strategy.scope():
    model = tf.keras.Sequential([...])
    model.compile(...)
```

🚫 You **must** define and compile the model inside the `strategy.scope()` block.

This ensures that:
✔ Variables are mirrored across devices
✔ Optimizer updates are applied correctly

---

### ▶️ Step 4: Train the Model as Usual

```python
model.fit(train_dataset, epochs=5)
```

The nice part:
You don’t have to change `fit()` — it works normally.

TensorFlow handles splitting data and syncing updates behind the scenes.

---

### ▶️ Step 5: Evaluation and Saving

```python
model.evaluate(test_dataset)
```

Works just like before.

---

## 🧠 Why Do We Need Strategy Scope?

Imagine:

You have:

```
GPU1
GPU2
GPU3
```

Without strategy:

* Only GPU1 trains
* Others sit idle

With strategy:

* Each GPU gets a copy of the model
* Each processes a batch in parallel
* Gradients are combined and averaged
* Model updates are synchronized




## 🧠 What Changed from Normal Code?

Comparison:

| Normal Training | Distributed Training        |
| --------------- | --------------------------- |
| `model.fit()`   | Still `model.fit()`         |
| No strategy     | Must use `strategy.scope()` |
| Only 1 GPU      | Multiple GPUs               |

---

## ⚠️ Important Notes

✔ You do *not* have to rewrite the training code
✔ You do *not* have to manually distribute data
✔ TensorFlow handles distribution once strategy is defined

---

## 🧠 How It Works Internally

Inside MirroredStrategy:

1. Each device gets a copy of the model
2. Data is split across devices
3. Each GPU computes gradients on its batch
4. Gradients are **averaged** across GPUs
5. Model weights are updated and synchronized

This is called **data parallelism**.

---

## 📌 When to Use Which Strategy

| Scenario                      | Strategy                      |
| ----------------------------- | ----------------------------- |
| Single machine, multiple GPUs | `MirroredStrategy`            |
| Multi-machine cluster         | `MultiWorkerMirroredStrategy` |
| TPU training                  | `TPUStrategy`                 |

---

## 🧠 Why This Is Useful

✔ Trains faster on large datasets
✔ Takes advantage of all hardware GPUs
✔ Easy to scale without changing training logic

---

## 🧠 Summary (Simple)

1. Create a strategy
2. Define and compile model inside strategy scope
3. Train normally
4. Evaluate normally
5. Everything runs distributed automatically

