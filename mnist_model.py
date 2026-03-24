# Import libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# 2. Preprocessing

# Flatten 28x28 images → 784 vector
x_train = x_train.reshape(-1, 28 * 28)
x_test = x_test.reshape(-1, 28 * 28)

# Convert to float32
x_train = x_train.astype("float32")
x_test = x_test.astype("float32")

# Normalize (0 → 255) to (0 → 1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. Build the model
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),  # hidden layer
    layers.Dense(10, activation='softmax')  # output layer (10 classes)
])

# 4. Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Train the model
model.fit(x_train, y_train, epochs=5, batch_size=32)

# 6. Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test)

print("Test accuracy:", test_acc)