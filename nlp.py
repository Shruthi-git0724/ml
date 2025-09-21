import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, Dropout

# Sample dataset (X: input texts, y: labels)
texts = [
    "I love deep learning", 
    "This course is amazing", 
    "Deep learning is powerful",
    "I hate this.", 
    "This is hard", 
    "I don't like this task"
]
labels = [1, 1, 1, 0, 0, 0]  # 1 for positive, 0 for negative sentiment
# Tokenize the texts
max_words = 1000  # Maximum number of words to consider
tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
# Pad the sequences
max_len = 10  # Maximum length of input sequences
X = pad_sequences(sequences, maxlen=max_len)
# Convert labels to a NumPy array
y = np.array(labels)

# Define the model
model = Sequential()
model.add(Embedding(input_dim=max_words, output_dim=32, input_length=max_len))  
# Embedding layer
model.add(GRU(32))  # GRU layer with 32 units
model.add(Dropout(0.5))  # Dropout for regularization
model.add(Dense(1, activation='sigmoid'))  # Output layer for binary classification
# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# Train the model
model.fit(X, y, epochs=50, batch_size=2, verbose=1)  # Train for 20 epochs
# Predict on new texts
new_texts = ["I love this course", "I hate this task"]
new_sequences = tokenizer.texts_to_sequences(new_texts)
new_X = pad_sequences(new_sequences, maxlen=max_len)
predictions = model.predict(new_X)
# Output the predictions
for i, text in enumerate(new_texts):
    print(f"Text: {text}, Predicted Sentiment: {'Positive' if predictions[i] > 0.5 else 'Negative'}")
