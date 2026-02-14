import tensorflow as tf
import numpy as np
import gymnasium as gym
from tensorflow.keras import layers

# ============================
# 1️⃣ Create Environment
# ============================
env = gym.make("CartPole-v1")

num_actions = env.action_space.n
num_states = env.observation_space.shape[0]

print("States:", num_states)
print("Actions:", num_actions)

# ============================
# 2️⃣ Hyperparameters
# ============================
gamma = 0.99
learning_rate = 0.001
max_episodes = 500

# ============================
# 3️⃣ Build Actor-Critic Model
# ============================
class ActorCritic(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.common = layers.Dense(128, activation="relu")
        self.actor = layers.Dense(num_actions)
        self.critic = layers.Dense(1)

    def call(self, inputs):
        x = self.common(inputs)
        return self.actor(x), self.critic(x)

model = ActorCritic()
optimizer = tf.keras.optimizers.Adam(learning_rate)

# ============================
# 4️⃣ Training Loop
# ============================
for episode in range(max_episodes):

    state, _ = env.reset()
    state = tf.convert_to_tensor(state, dtype=tf.float32)
    state = tf.expand_dims(state, 0)

    done = False
    episode_reward = 0

    action_probs_history = []
    critic_value_history = []
    rewards_history = []

    while not done:

        with tf.GradientTape() as tape:

            logits, value = model(state)
            action_probs = tf.nn.softmax(logits)

            action = np.random.choice(num_actions, p=action_probs.numpy()[0])
            action_probs_history.append(tf.math.log(action_probs[0, action]))
            critic_value_history.append(value[0, 0])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            rewards_history.append(reward)
            episode_reward += reward

            state = tf.convert_to_tensor(next_state, dtype=tf.float32)
            state = tf.expand_dims(state, 0)

        # If episode ended, update model
        if done:

            returns = []
            discounted_sum = 0
            for r in rewards_history[::-1]:
                discounted_sum = r + gamma * discounted_sum
                returns.insert(0, discounted_sum)

            returns = tf.convert_to_tensor(returns, dtype=tf.float32)
            returns = (returns - tf.reduce_mean(returns)) / (tf.math.reduce_std(returns) + 1e-8)

            actor_losses = []
            critic_losses = []

            for log_prob, value, ret in zip(action_probs_history,
                                             critic_value_history,
                                             returns):

                advantage = ret - value
                actor_losses.append(-log_prob * advantage)
                critic_losses.append(tf.square(advantage))

            loss_value = sum(actor_losses) + sum(critic_losses)

        grads = tape.gradient(loss_value, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        break

    print(f"Episode {episode + 1}: Reward = {episode_reward}")

    if episode_reward >= 475:
        print("Solved!")
        break

env.close()
