Embedding Layer
Embedding(input_dim=10000, output_dim=16)


This is VERY important.

What it means:

input_dim=10000
→ We assume vocabulary size is 10,000 words.

output_dim=16
→ Each word will be represented as a 16-number vector.

🔎 Example

Suppose:

Word	Index
good	45
bad	78
movie	120

Embedding converts:

45 → [0.12, -0.45, 0.67, ... 16 values]


So each word becomes a 16-dimensional vector.

This vector is learned during training.

👉 Similar words get similar vectors.

2️⃣ GlobalAveragePooling1D()

After embedding, a sentence becomes:

[number_of_words, 16]


Example:

Sentence has 5 words → shape:

(5, 16)


GlobalAveragePooling:

👉 Takes average across words

So:

(5,16) → (16,)


It converts whole sentence into one fixed-size vector.

This is like:

“Average meaning of the sentence”

3️⃣ Dense Layer (16 neurons)
Dense(16, activation='relu')


This layer:

Learns patterns

Combines word information

Adds non-linearity

It extracts higher-level features.

4️⃣ Final Dense Layer
Dense(1, activation='sigmoid')


This outputs:

Probability between 0 and 1


If output = 0.92
→ 92% positive

If output = 0.08
→ Negative

5️⃣ Compile
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


Adam → adjusts weights

Binary crossentropy → measures classification error

Accuracy → shows performance

🚨 Why Nothing Happens When You Run It

Because you did NOT:

Load data

Train model

Predict anything

You only defined architecture.

That’s why you only see TensorFlow system logs.




Sentence
↓
Convert words to numbers
↓
Embedding converts numbers to vectors
↓
Pooling combines word meanings
↓
Dense layer extracts sentiment pattern
↓
Sigmoid outputs probability



Simple Intuition

Imagine sentence:

"I love this movie"

Embedding learns:

"love" → positive vector

"movie" → neutral vector

Average → positive signal

Final output → close to 1