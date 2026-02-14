import tensorflow as tf

a = tf.constant(5.0)
b = tf.constant(6.0)
c = a * b

print(c.numpy())   # Convert tensor to numpy value
