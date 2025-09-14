import numpy as np


def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def sigmoid_derivative(Z):
    s = sigmoid(Z)
    return s * (1 - s)


def relu(Z):
    return np.maximum(0, Z)


def relu_derivative(Z):
    dZ = np.zeros_like(Z)
    dZ[Z > 0] = 1
    return dZ


def tanh(Z):
    return np.tanh(Z)


def tanh_derivative(Z):
    return 1 - np.tanh(Z) ** 2


def leaky_relu(Z, alpha=0.01):
    return np.where(Z > 0, Z, alpha * Z)


def leaky_relu_derivative(Z, alpha=0.01):
    dZ = np.ones_like(Z)
    dZ[Z < 0] = alpha
    return dZ


if __name__ == "__main__":
    Z = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]])

    print("Z:", Z)
    print("sigmoid(Z):", sigmoid(Z))
    print("sigmoid_derivative(Z):", sigmoid_derivative(Z))
    print("relu(Z):", relu(Z))
    print("relu_derivative(Z):", relu_derivative(Z))
    print("tanh(Z):", tanh(Z))
    print("tanh_derivative(Z):", tanh_derivative(Z))
    print("leaky_relu(Z):", leaky_relu(Z))
    print("leaky_relu_derivative(Z):", leaky_relu_derivative(Z))
