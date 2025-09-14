"""
Logistic Regression from Scratch using NumPy
Author: Abdul Rafay
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def initialize(dim):
    w = np.zeros((dim, 1))
    b = 0.0
    return w, b


def propagate(w, b, X, Y):
    """
    Forward and backward propagation for logistic regression
    X: (n_features, m)
    Y: (1, m)
    """
    m = X.shape[1]

  
    Z = np.dot(w.T, X) + b          
    A = sigmoid(Z)                   
    cost = -(1.0 / m) * np.sum(Y * np.log(A + 1e-8) + (1 - Y) * np.log(1 - A + 1e-8))

    
    dZ = A - Y                       
    dw = (1.0 / m) * np.dot(X, dZ.T) 
    db = (1.0 / m) * np.sum(dZ)      

    grads = {"dw": dw, "db": db}
    return grads, cost


def optimize(w, b, X, Y, num_iterations=1000, learning_rate=0.01, print_cost=True):
    costs = []
    for i in range(num_iterations):
        grads, cost = propagate(w, b, X, Y)

    
        w = w - learning_rate * grads["dw"]
        b = b - learning_rate * grads["db"]

        if i % 100 == 0:
            costs.append(cost)
            if print_cost:
                print(f"Iteration {i}: cost = {cost:.6f}")

    return w, b, costs


def predict(w, b, X):
    A = sigmoid(np.dot(w.T, X) + b)
    Y_pred = (A > 0.5).astype(int)
    return Y_pred


def model(X_train, Y_train, X_test, Y_test, num_iterations=1000, learning_rate=0.01):
    w, b = initialize(X_train.shape[0])
    w, b, costs = optimize(w, b, X_train, Y_train, num_iterations, learning_rate)

    Y_pred_train = predict(w, b, X_train)
    Y_pred_test = predict(w, b, X_test)

    train_acc = 100 - np.mean(np.abs(Y_pred_train - Y_train)) * 100
    test_acc = 100 - np.mean(np.abs(Y_pred_test - Y_test)) * 100

    print(f"Train accuracy: {train_acc:.2f}%")
    print(f"Test accuracy: {test_acc:.2f}%")

    return {"w": w, "b": b, "costs": costs, "Y_pred_test": Y_pred_test}


if __name__ == "__main__":
    # Example dataset
    X, Y = make_classification(n_samples=1000, n_features=5, n_informative=3, n_redundant=0, random_state=1)
    X = X.T
    Y = Y.reshape(1, -1)

    #
    from sklearn.model_selection import train_test_split
    X_train, X_test, Y_train, Y_test = train_test_split(X.T, Y.T, test_size=0.2, random_state=42)
    X_train, X_test = X_train.T, X_test.T
    Y_train, Y_test = Y_train.T, Y_test.T

    model(X_train, Y_train, X_test, Y_test, num_iterations=1000, learning_rate=0.05)
