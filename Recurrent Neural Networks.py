import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
# Load dataset
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=10000)

# Pad sequences to ensure equal length inputs
X_train = pad_sequences(X_train, maxlen=200)
X_test = pad_sequences(X_test, maxlen=200)

# Build the model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim=10000, output_dim=128, input_length=200),
    tf.keras.layers.LSTM(128, return_sequences=False),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
y_pred = (model.predict(X_test) > 0.5).astype("int32")

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Precision: {precision:.2f}, Recall: {recall:.2f}, F1 Score: {f1:.2f}")
max_features = 10000
maxlen = 200

def preprocess_input(text):
    tokenizer = Tokenizer(num_words=max_features)
    tokenizer.fit_on_texts([text])
    sequence = tokenizer.texts_to_sequences([text])
    padded_sequence = pad_sequences(sequence, maxlen=maxlen)
    return padded_sequence

user_input = input("Enter a movie review: ")
processed_input = preprocess_input(user_input)
prediction = model.predict(processed_input)
sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"

# OUTPUT
# Epoch 1/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 239s 591ms/step - accuracy: 0.7474 - loss: 0.4923 - val_accuracy: 0.8572 - val_loss: 0.3506
# Epoch 2/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 226s 577ms/step - accuracy: 0.8968 - loss: 0.2632 - val_accuracy: 0.8699 - val_loss: 0.3124
# Epoch 3/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 223s 570ms/step - accuracy: 0.9287 - loss: 0.1878 - val_accuracy: 0.8566 - val_loss: 0.3838
# Epoch 4/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 219s 559ms/step - accuracy: 0.9433 - loss: 0.1536 - val_accuracy: 0.8627 - val_loss: 0.3856
# Epoch 5/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 221s 565ms/step - accuracy: 0.9664 - loss: 0.1009 - val_accuracy: 0.8156 - val_loss: 0.4365
# Epoch 6/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 220s 562ms/step - accuracy: 0.9508 - loss: 0.1376 - val_accuracy: 0.8508 - val_loss: 0.4987
# Epoch 7/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 215s 550ms/step - accuracy: 0.9728 - loss: 0.0786 - val_accuracy: 0.8570 - val_loss: 0.4867
# Epoch 8/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 216s 552ms/step - accuracy: 0.9833 - loss: 0.0501 - val_accuracy: 0.8536 - val_loss: 0.5613
# Epoch 9/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 213s 545ms/step - accuracy: 0.9898 - loss: 0.0369 - val_accuracy: 0.8298 - val_loss: 0.5608
# Epoch 10/10
# 391/391 ━━━━━━━━━━━━━━━━━━━━ 219s 559ms/step - accuracy: 0.9646 - loss: 0.1031 - val_accuracy: 0.8558 - val_loss: 0.6110

# 782/782 ━━━━━━━━━━━━━━━━━━━━ 68s 86ms/step 
# Precision: 0.84, Recall: 0.88, F1 Score: 0.86
# Enter a movie review:  The movie was fantastic and emotional!
# 1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 138ms/step
Predicted Sentiment: Positive (Probability: 0.54)


print(f"Predicted Sentiment: {sentiment} (Probability: {prediction[0][0]:.2f})")
