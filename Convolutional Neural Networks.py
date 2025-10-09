import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Load CIFAR-10 dataset
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
# Normalize pixel values to be between 0 and 1
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
# Convert class vectors to binary class matrices (one-hot encoding)
y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
y_test = tf.keras.utils.to_categorical(y_test, num_classes=10)

# Define the CNN model
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', padding='same',
input_shape=(32, 32, 3)))
model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(10, activation='softmax'))

# Compile the model
model.compile(optimizer='adam',
loss='categorical_crossentropy',metrics=['accuracy'])
# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=64,
validation_data=(X_test, y_test))
# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print('Test accuracy:', accuracy)
# Make predictions on the test set
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)
# Calculate precision and recall
precision = precision_score(y_true, y_pred, average='macro')
recall = recall_score(y_true, y_pred, average='macro')
print('Precision:', precision)

#OUTPUT
# Downloading data from https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
# 170498071/170498071 ━━━━━━━━━━━━━━━━━━━━ 153s 1us/step
# Epoch 1/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 126s 152ms/step - accuracy: 0.3228 - loss: 1.8260 - val_accuracy: 0.5597 - val_loss: 1.2072
# Epoch 2/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 143s 154ms/step - accuracy: 0.6111 - loss: 1.0855 - val_accuracy: 0.6784 - val_loss: 0.9172
# Epoch 3/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 120s 153ms/step - accuracy: 0.7181 - loss: 0.8030 - val_accuracy: 0.7269 - val_loss: 0.7840
# Epoch 4/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 119s 153ms/step - accuracy: 0.7715 - loss: 0.6503 - val_accuracy: 0.7520 - val_loss: 0.7159
# Epoch 5/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 120s 153ms/step - accuracy: 0.8068 - loss: 0.5495 - val_accuracy: 0.7681 - val_loss: 0.6782
# Epoch 6/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 120s 154ms/step - accuracy: 0.8409 - loss: 0.4512 - val_accuracy: 0.7514 - val_loss: 0.7574
# Epoch 7/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 117s 149ms/step - accuracy: 0.8698 - loss: 0.3732 - val_accuracy: 0.7629 - val_loss: 0.7143
# Epoch 8/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 119s 152ms/step - accuracy: 0.8953 - loss: 0.3036 - val_accuracy: 0.7576 - val_loss: 0.7846
# Epoch 9/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 119s 152ms/step - accuracy: 0.9108 - loss: 0.2551 - val_accuracy: 0.7758 - val_loss: 0.7953
# Epoch 10/10
# 782/782 ━━━━━━━━━━━━━━━━━━━━ 118s 151ms/step - accuracy: 0.9239 - loss: 0.2132 - val_accuracy: 0.7652 - val_loss: 0.8997
# 313/313 ━━━━━━━━━━━━━━━━━━━━ 10s 31ms/step - accuracy: 0.7678 - loss: 0.8913
# Test accuracy: 0.7652000188827515
# 313/313 ━━━━━━━━━━━━━━━━━━━━ 10s 30ms/step
# Precision: 0.7664139513646651
# Recall: 0.7652
# print('Recall:', recall)
