import numpy as np
from tensorflow.keras.datasets import mnist

# Ayarlar
np.random.seed(42)
TRAIN_SAMPLES = 10000
TEST_SAMPLES = 1000
NUM_EPOCHS = 50
LEARNING_RATE = 0.01
BATCH_SIZE = 128

# Veri yükle
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, y_train = x_train[:TRAIN_SAMPLES], y_train[:TRAIN_SAMPLES]
x_test, y_test = x_test[:TEST_SAMPLES], y_test[:TEST_SAMPLES]
X_train = x_train.reshape(x_train.shape[0], -1) / 255.0
X_test = x_test.reshape(x_test.shape[0], -1) / 255.0
Y_train = y_train
Y_test = y_test

# Aktivasyonlar
def relu(Z):
    return np.maximum(0, Z)

def relu_deriv(Z):
    return (Z > 0).astype(np.float32)

def softmax(Z):
    A = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return A / np.sum(A, axis=1, keepdims=True)

def cross_entropy_loss(Y_pred, Y_true):
    m = Y_true.shape[0]
    eps = 1e-9
    log_probs = -np.log(Y_pred[range(m), Y_true] + eps)
    return np.sum(log_probs) / m

# Parametre başlat
def initialize_parameters(input_size, hidden1_size, hidden2_size, output_size):
    W1 = np.random.randn(input_size, hidden1_size) * np.sqrt(2. / input_size)
    b1 = np.zeros((1, hidden1_size))
    W2 = np.random.randn(hidden1_size, hidden2_size) * np.sqrt(2. / hidden1_size)
    b2 = np.zeros((1, hidden2_size))
    W3 = np.random.randn(hidden2_size, output_size) * np.sqrt(2. / hidden2_size)
    b3 = np.zeros((1, output_size))
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}

INPUT_SIZE = X_train.shape[1]
HIDDEN1_SIZE = 128
HIDDEN2_SIZE = 64
OUTPUT_SIZE = 10
parameters = initialize_parameters(INPUT_SIZE, HIDDEN1_SIZE, HIDDEN2_SIZE, OUTPUT_SIZE)

# İleri geçiş
def forward_propagation(X, parameters):
    W1, b1 = parameters["W1"], parameters["b1"]
    W2, b2 = parameters["W2"], parameters["b2"]
    W3, b3 = parameters["W3"], parameters["b3"]
    Z1 = X @ W1 + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2
    A2 = relu(Z2)
    Z3 = A2 @ W3 + b3
    A3 = softmax(Z3)
    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "Z3": Z3, "A3": A3}
    return A3, cache

# Geri geçiş
def backward_propagation(X, Y, parameters, cache):
    m = X.shape[0]
    A1, Z1 = cache["A1"], cache["Z1"]
    A2, Z2 = cache["A2"], cache["Z2"]
    A3 = cache["A3"]
    W2, W3 = parameters["W2"], parameters["W3"]

    dZ3 = A3.copy()
    dZ3[range(m), Y] -= 1
    dZ3 /= m
    dW3 = A2.T @ dZ3
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    dA2 = dZ3 @ W3.T
    dZ2 = dA2 * relu_deriv(Z2)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_deriv(Z1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2, "dW3": dW3, "db3": db3}

# Parametre güncelle
def update_parameters(parameters, grads, lr):
    parameters["W1"] -= lr * grads["dW1"]
    parameters["b1"] -= lr * grads["db1"]
    parameters["W2"] -= lr * grads["dW2"]
    parameters["b2"] -= lr * grads["db2"]
    parameters["W3"] -= lr * grads["dW3"]
    parameters["b3"] -= lr * grads["db3"]
    return parameters

# Eğitim (mini-batch)
def train_network(X, Y, parameters, num_epochs, learning_rate, batch_size=128):
    n_samples = X.shape[0]
    for epoch in range(1, num_epochs + 1):
        perm = np.random.permutation(n_samples)
        X_shuf = X[perm]
        Y_shuf = Y[perm]
        epoch_loss = 0.0

        for i in range(0, n_samples, batch_size):
            X_batch = X_shuf[i:i+batch_size]
            Y_batch = Y_shuf[i:i+batch_size]
            A3, cache = forward_propagation(X_batch, parameters)
            loss = cross_entropy_loss(A3, Y_batch)
            grads = backward_propagation(X_batch, Y_batch, parameters, cache)
            parameters = update_parameters(parameters, grads, learning_rate)
            epoch_loss += loss * X_batch.shape[0]

        epoch_loss /= n_samples
        A3_full, _ = forward_propagation(X, parameters)
        preds = np.argmax(A3_full, axis=1)
        acc = np.mean(preds == Y) * 100
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{num_epochs} - Loss: {epoch_loss:.4f} - Acc: {acc:.2f}%")

    return parameters

# Eğit ve test et
parameters = train_network(X_train, Y_train, parameters, NUM_EPOCHS, LEARNING_RATE, BATCH_SIZE)

def predict(X, parameters):
    A3, _ = forward_propagation(X, parameters)
    return np.argmax(A3, axis=1)

test_preds = predict(X_test, parameters)
test_acc = np.mean(test_preds == Y_test) * 100
print(f"Test Accuracy: {test_acc:.2f}%")
