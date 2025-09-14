import numpy as np


def compute_cost(X, y, w, b):
    """
    MSE cost for linear regression
    X: (n_features, m)
    y: (1, m)
    w: (n_features, 1)
    b: scalar
    """
    m = X.shape[1]
    preds = np.dot(w.T, X) + b
    cost = (1.0 / (2 * m)) * np.sum((preds - y) ** 2)
    return cost


def gradient_descent(X, y, w, b, lr=0.01, num_iters=1000, print_every=100):
    m = X.shape[1]
    costs = []
    for i in range(num_iters):
        preds = np.dot(w.T, X) + b                 # (1, m)
        dW = (1.0 / m) * np.dot(X, (preds - y).T) # (n_features, 1)
        dB = (1.0 / m) * np.sum(preds - y)        # scalar

        w = w - lr * dW
        b = b - lr * dB

        if i % print_every == 0:
            cost = compute_cost(X, y, w, b)
            costs.append(cost)
            print(f"Iter {i}, cost = {cost:.6f}")
    return w, b, costs


if __name__ == "__main__":
    # Create simple synthetic linear data y = 3*x1 + 2*x2 + noise
    np.random.seed(0)
    m = 200
    X = np.random.randn(2, m)
    true_w = np.array([[3.0], [2.0]])
    true_b = 1.0
    y = (np.dot(true_w.T, X) + true_b + 0.5 * np.random.randn(1, m))

    # init params
    w = np.zeros((2, 1))
    b = 0.0

    w_trained, b_trained, costs = gradient_descent(X, y, w, b, lr=0.05, num_iters=2000, print_every=200)
    print("Trained w:", w_trained.ravel())
    print("Trained b:", b_trained)
