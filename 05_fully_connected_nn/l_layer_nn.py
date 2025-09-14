import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def sigmoid_backward(dA, Z):
    s = sigmoid(Z)
    return dA * s * (1 - s)


def relu(Z):
    return np.maximum(0, Z)


def relu_backward(dA, Z):
    dZ = dA.copy()
    dZ[Z <= 0] = 0
    return dZ


def initialize_parameters_deep(layer_dims):
    """
    layer_dims: list of dims e.g. [n_x, n_h1, n_h2, ..., n_y]
    returns: dict of parameters W1..WL, b1..bL
    """
    np.random.seed(3)
    parameters = {}
    L = len(layer_dims) - 1
    for l in range(1, L + 1):
        parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l - 1]) * np.sqrt(2. / layer_dims[l - 1])
        parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))
    return parameters


def linear_forward(A_prev, W, b):
    Z = np.dot(W, A_prev) + b
    cache = (A_prev, W, b)
    return Z, cache


def linear_activation_forward(A_prev, W, b, activation):
    Z, linear_cache = linear_forward(A_prev, W, b)
    if activation == 'relu':
        A = relu(Z)
    elif activation == 'sigmoid':
        A = sigmoid(Z)
    else:
        raise ValueError("Unknown activation")
    cache = (linear_cache, Z)
    return A, cache


def L_model_forward(X, parameters):
    caches = []
    A = X
    L = len([k for k in parameters.keys() if k.startswith("W")])
    for l in range(1, L):
        A_prev = A
        A, cache = linear_activation_forward(A_prev, parameters[f"W{l}"], parameters[f"b{l}"], activation='relu')
        caches.append(cache)
    # final layer
    AL, cache = linear_activation_forward(A, parameters[f"W{L}"], parameters[f"b{L}"], activation='sigmoid')
    caches.append(cache)
    return AL, caches


def compute_cost(AL, Y):
    m = Y.shape[1]
    cost = - (1.0 / m) * np.sum(Y * np.log(AL + 1e-8) + (1 - Y) * np.log(1 - AL + 1e-8))
    return np.squeeze(cost)


def linear_backward(dZ, cache):
    A_prev, W, b = cache
    m = A_prev.shape[1]
    dW = (1.0 / m) * np.dot(dZ, A_prev.T)
    db = (1.0 / m) * np.sum(dZ, axis=1, keepdims=True)
    dA_prev = np.dot(W.T, dZ)
    return dA_prev, dW, db


def linear_activation_backward(dA, cache, activation):
    linear_cache, Z = cache
    if activation == 'relu':
        dZ = relu_backward(dA, Z)
    elif activation == 'sigmoid':
        dZ = sigmoid_backward(dA, Z)
    else:
        raise ValueError("Unknown activation")
    dA_prev, dW, db = linear_backward(dZ, linear_cache)
    return dA_prev, dW, db


def L_model_backward(AL, Y, caches):
    grads = {}
    L = len(caches)
    m = AL.shape[1]
    Y = Y.reshape(AL.shape)

    # initial dAL
    dAL = - (np.divide(Y, AL + 1e-8) - np.divide(1 - Y, 1 - AL + 1e-8))

    # last layer gradients
    current_cache = caches[L - 1]
    grads[f"dA{L - 1}"], grads[f"dW{L}"], grads[f"db{L}"] = linear_activation_backward(dAL, current_cache, activation='sigmoid')

    for l in reversed(range(L - 1)):
        current_cache = caches[l]
        dA_prev, dW, db = linear_activation_backward(grads[f"dA{l + 1}"], current_cache, activation='relu')
        grads[f"dA{l}"] = dA_prev
        grads[f"dW{l + 1}"] = dW
        grads[f"db{l + 1}"] = db

    return grads


def update_parameters(parameters, grads, learning_rate):
    L = len([k for k in parameters.keys() if k.startswith("W")])
    for l in range(1, L + 1):
        parameters[f"W{l}"] -= learning_rate * grads[f"dW{l}"]
        parameters[f"b{l}"] -= learning_rate * grads[f"db{l}"]
    return parameters


if __name__ == "__main__":
    # Small test using sklearn digits (binary: digit 0 vs not 0)
    digits = load_digits()
    X = digits.data.T / 16.0  # (n_features, m)
    y_raw = (digits.target == 0).astype(int).reshape(1, -1)

    X_train, X_test, y_train, y_test = train_test_split(X.T, y_raw.T, test_size=0.2, random_state=42)
    X_train, X_test = X_train.T, X_test.T
    y_train, y_test = y_train.T, y_test.T

    layer_dims = [X_train.shape[0], 64, 32, 1]  # example
    parameters = initialize_parameters_deep(layer_dims)

    epochs = 500
    lr = 0.1
    for i in range(epochs):
        AL, caches = L_model_forward(X_train, parameters)
        cost = compute_cost(AL, y_train)
        grads = L_model_backward(AL, y_train, caches)
        parameters = update_parameters(parameters, grads, lr)
        if i % 100 == 0:
            print(f"Epoch {i}: cost = {cost:.6f}")

    # Predict
    AL_train, _ = L_model_forward(X_train, parameters)
    AL_test, _ = L_model_forward(X_test, parameters)
    pred_train = (AL_train > 0.5).astype(int)
    pred_test = (AL_test > 0.5).astype(int)
    print("Train acc:", 100 - np.mean(np.abs(pred_train - y_train)) * 100)
    print("Test acc:", 100 - np.mean(np.abs(pred_test - y_test)) * 100)
