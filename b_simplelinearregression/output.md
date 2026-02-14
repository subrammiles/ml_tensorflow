
sample output: 
[[9.973293]]
means:

👉 The model predicts ~9.97 when input is 5
👉 The correct answer should be 10
👉 The model learned something very close to y = 2x

It is not exactly 10 because training is numerical approximation.
print(model.predict(np.array([[5]], dtype=float)))
Input:

5
Model calculates:

y = w×5 + b
If:

w ≈ 1.994
b ≈ 0.003
Then:

y ≈ 9.97
That’s why you see:

[[9.973293]]