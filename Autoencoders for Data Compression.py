from tensorflow.keras.datasets import cifar10
# Load dataset
(X_train, _), (X_test, _) = cifar10.load_data()
# Normalize the data
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

import numpy as np
noise_factor = 0.5
X_train_noisy = X_train + noise_factor * np.random.normal(loc=0.0,
scale=1.0, size=X_train.shape)
X_test_noisy = X_test + noise_factor * np.random.normal(loc=0.0,
scale=1.0, size=X_test.shape)
# Clip to keep pixel values between 0 and 1
X_train_noisy = np.clip(X_train_noisy, 0., 1.)
X_test_noisy = np.clip(X_test_noisy, 0., 1.)

model = tf.keras.Sequential([
# Encoder
tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same',
input_shape=(32, 32, 3)),
tf.keras.layers.MaxPooling2D((2, 2), padding='same'),
tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
tf.keras.layers.MaxPooling2D((2, 2), padding='same'),
# Decoder
tf.keras.layers.Conv2DTranspose(64, (3, 3), activation='relu',
padding='same'),
tf.keras.layers.UpSampling2D((2, 2)),
tf.keras.layers.Conv2DTranspose(32, (3, 3), activation='relu',
padding='same'),
tf.keras.layers.UpSampling2D((2, 2)),
tf.keras.layers.Conv2D(3, (3, 3), activation='sigmoid',
padding='same')])
model.compile(optimizer='adam', loss='mse')

history = model.fit(X_train_noisy, X_train, epochs=50, batch_size=128,
validation_data=(X_test_noisy, X_test))

import matplotlib.pyplot as plt
# Reconstruct images
decoded_imgs = model.predict(X_test_noisy)
# Display original, noisy, and reconstructed images
n = 10
plt.figure(figsize=(20, 6))
for i in range(n):
# Display original
    ax = plt.subplot(3, n, i + 1)
    plt.imshow(X_test[i])
    plt.title("Original")
    plt.axis('off')
    ax = plt.subplot(3, n, i + 1 + n)
    plt.imshow(X_test_noisy[i])
    plt.title("Noisy")
    plt.axis('off')
    ax = plt.subplot(3, n, i + 1 + 2*n)
    plt.imshow(decoded_imgs[i])
    plt.title("Reconstructed")plt.axis('off')
plt.show()

mse = np.mean(np.square(X_test - decoded_imgs))
print(f"Reconstruction MSE: {mse}")

# OUTPUT
# Epoch 1/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 41s 94ms/step - loss: 0.0252 - val_loss: 0.0130
# Epoch 2/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 101ms/step - loss: 0.0126 - val_loss: 0.0119
# Epoch 3/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 100ms/step - loss: 0.0118 - val_loss: 0.0114
# Epoch 4/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 99ms/step - loss: 0.0114 - val_loss: 0.0112
# Epoch 5/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 42s 108ms/step - loss: 0.0111 - val_loss: 0.0110
# Epoch 6/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 48s 122ms/step - loss: 0.0110 - val_loss: 0.0110
# Epoch 7/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 55s 140ms/step - loss: 0.0108 - val_loss: 0.0107
# Epoch 8/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 101ms/step - loss: 0.0107 - val_loss: 0.0106
# Epoch 9/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 38s 98ms/step - loss: 0.0106 - val_loss: 0.0106
# Epoch 10/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 100ms/step - loss: 0.0105 - val_loss: 0.0106
# Epoch 11/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 38s 98ms/step - loss: 0.0105 - val_loss: 0.0106
# Epoch 12/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 101ms/step - loss: 0.0105 - val_loss: 0.0105
# Epoch 13/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0104 - val_loss: 0.0103
# Epoch 14/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 99ms/step - loss: 0.0103 - val_loss: 0.0103
# Epoch 15/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 98ms/step - loss: 0.0103 - val_loss: 0.0102
# Epoch 16/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 99ms/step - loss: 0.0102 - val_loss: 0.0102
# Epoch 17/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 99ms/step - loss: 0.0102 - val_loss: 0.0102
# Epoch 18/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 101ms/step - loss: 0.0101 - val_loss: 0.0101
# Epoch 19/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0101 - val_loss: 0.0103
# Epoch 20/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 99ms/step - loss: 0.0101 - val_loss: 0.0101
# Epoch 21/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 43s 110ms/step - loss: 0.0101 - val_loss: 0.0100
# Epoch 22/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0101 - val_loss: 0.0101
# Epoch 23/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 39s 99ms/step - loss: 0.0101 - val_loss: 0.0100
# Epoch 24/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0100 - val_loss: 0.0100
# Epoch 25/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 45s 116ms/step - loss: 0.0100 - val_loss: 0.0101
# Epoch 26/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 41s 105ms/step - loss: 0.0100 - val_loss: 0.0100
# Epoch 27/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 43s 111ms/step - loss: 0.0100 - val_loss: 0.0100
# Epoch 28/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 45s 114ms/step - loss: 0.0099 - val_loss: 0.0099
# Epoch 29/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 41s 104ms/step - loss: 0.0099 - val_loss: 0.0099
# Epoch 30/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 101ms/step - loss: 0.0099 - val_loss: 0.0099
# Epoch 31/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 41s 106ms/step - loss: 0.0099 - val_loss: 0.0100
# Epoch 32/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0099 - val_loss: 0.0100
# Epoch 33/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 101ms/step - loss: 0.0099 - val_loss: 0.0099
# Epoch 34/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0098 - val_loss: 0.0099
# Epoch 35/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0098 - val_loss: 0.0099
# Epoch 36/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0098 - val_loss: 0.0099
# Epoch 37/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 38/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0098 - val_loss: 0.0099
# Epoch 39/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 40/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0098 - val_loss: 0.0099
# Epoch 41/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 42/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 43/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 41s 104ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 44/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 45/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 41s 105ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 46/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 42s 107ms/step - loss: 0.0098 - val_loss: 0.0098
# Epoch 47/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0097 - val_loss: 0.0098
# Epoch 48/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0097 - val_loss: 0.0098
# Epoch 49/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 102ms/step - loss: 0.0097 - val_loss: 0.0098
# Epoch 50/50
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 40s 103ms/step - loss: 0.0097 - val_loss: 0.0099
# 313/313 ━━━━━━━━━━━━━━━━━━━━ 4s 13ms/step

# Reconstruction MSE: 0.00985709112137556
