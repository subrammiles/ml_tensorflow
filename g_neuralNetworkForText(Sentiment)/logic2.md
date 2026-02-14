What Does the Data Look Like?

IMPORTANT:

This dataset does NOT load raw text.

Instead, it loads encoded reviews.

🔹 Example Review (Original Text)
"This movie was fantastic and amazing"

🔹 After Encoding (What You Actually Get)
[1, 14, 20, 43, 530, 973]


Each number represents a word.

TensorFlow replaces words with integers.

🔹 Why num_words=10000?
imdb.load_data(num_words=10000)


It keeps only the top 10,000 most frequent words.

Rare words are removed.

So:

Vocabulary size = 10,000

Each word is represented by an integer from 1 to 9999

✅ 3️⃣ Why pad_sequences()?

Reviews have different lengths:

Example:

Review 1 → 120 words
Review 2 → 350 words
Review 3 → 40 words


Neural networks need fixed length.

So:

pad_sequences(x_train, maxlen=200)


Means:

If review < 200 → add zeros

If review > 200 → cut it

After padding:

Each review becomes:

(200 numbers)

📦 Final Data Shape

After padding:

x_train.shape


Output:

(25000, 200)


Meaning:

25,000 reviews

Each review = 200 word indices

✅ 4️⃣ What Does the Model Do?

Let’s break the layers:

🔹 1️⃣ Embedding Layer
Embedding(input_dim=10000, output_dim=16)


Converts word numbers into 16-dimensional vectors

Each word becomes a 16-number representation

So:

(200 words) → (200 × 16 matrix)

🔹 2️⃣ GlobalAveragePooling1D()

It averages all 200 word vectors into one single vector.

So:

(200 × 16) → (16)


This creates a summary of the review.

🔹 3️⃣ Dense(16, relu)

Learns patterns from that summary.

🔹 4️⃣ Dense(1, sigmoid)

Outputs:

0 to 1


Close to 1 → Positive

Close to 0 → Negative

🎯 Example Prediction

If model outputs:

0.92


Means:

92% probability review is positive.

If:

0.08


Means:

Likely negative.