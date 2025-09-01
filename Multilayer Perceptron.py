from tensorflow.keras.datasets import fashion_mnist
# Load dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
# Normalize data
X_train, X_test = X_train / 255.0, X_test / 255.0

import tensorflow as tf
model = tf.keras.Sequential([
tf.keras.layers.Flatten(input_shape=(28, 28)),
tf.keras.layers.Dense(128, activation='relu'),
tf.keras.layers.BatchNormalization(),
tf.keras.layers.Dropout(0.5),
tf.keras.layers.Dense(64, activation='relu'),
tf.keras.layers.Dense(10, activation='softmax')])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
metrics=['accuracy'])

lr_schedule = tf.keras.callbacks.LearningRateScheduler(lambda epoch: 1e-3
* 10 ** (epoch / 20))
history = model.fit(X_train, y_train, epochs=10, validation_data=(X_test,
y_test), callbacks=[lr_schedule])

import matplotlib.pyplot as plt
# Plot accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

#OUTPUT
Epoch 1/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 26s 10ms/step - accuracy: 0.7305 - loss: 0.7799 - val_accuracy: 0.8273 - val_loss: 0.4578 - learning_rate: 0.0010
Epoch 2/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 19s 10ms/step - accuracy: 0.8160 - loss: 0.5104 - val_accuracy: 0.8184 - val_loss: 0.4670 - learning_rate: 0.0011
Epoch 3/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 18s 9ms/step - accuracy: 0.8318 - loss: 0.4751 - val_accuracy: 0.8422 - val_loss: 0.4360 - learning_rate: 0.0013
Epoch 4/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 17s 9ms/step - accuracy: 0.8319 - loss: 0.4673 - val_accuracy: 0.8344 - val_loss: 0.4394 - learning_rate: 0.0014
Epoch 5/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 17s 9ms/step - accuracy: 0.8375 - loss: 0.4502 - val_accuracy: 0.8357 - val_loss: 0.4599 - learning_rate: 0.0016
Epoch 6/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 22s 10ms/step - accuracy: 0.8376 - loss: 0.4512 - val_accuracy: 0.8536 - val_loss: 0.4001 - learning_rate: 0.0018
Epoch 7/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 17s 9ms/step - accuracy: 0.8411 - loss: 0.4397 - val_accuracy: 0.8490 - val_loss: 0.4193 - learning_rate: 0.0020
Epoch 8/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 18s 9ms/step - accuracy: 0.8319 - loss: 0.4526 - val_accuracy: 0.8364 - val_loss: 0.4552 - learning_rate: 0.0022
Epoch 9/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 17s 9ms/step - accuracy: 0.8374 - loss: 0.4506 - val_accuracy: 0.8530 - val_loss: 0.3985 - learning_rate: 0.0025
Epoch 10/10
1875/1875 ━━━━━━━━━━━━━━━━━━━━ 17s 9ms/step - accuracy: 0.8380 - loss: 0.4478 - val_accuracy: 0.8582 - val_loss: 0.3885 - learning_rate: 0.0028
