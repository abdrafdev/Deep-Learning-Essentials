
import numpy as np


def mse(y_true, y_pred):
    """
    Mean Squared Error
    y_true, y_pred: shape (m,)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean((y_true - y_pred) ** 2)


def binary_cross_entropy(y_true, y_pred):
    """
    Binary cross-entropy (log loss)
    y_true: {0,1}, y_pred: prob in (0,1)
    """
    eps = 1e-8
    y_true = np.array(y_true)
    y_pred = np.clip(np.array(y_pred), eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def categorical_cross_entropy(y_true_onehot, y_pred):
    """
    y_true_onehot: shape (m, n_classes) one-hot
    y_pred: predicted prob shape (m, n_classes)
    Returns average categorical cross-entropy
    """
    eps = 1e-8
    y_pred = np.clip(np.array(y_pred), eps, 1 - eps)
    return -np.mean(np.sum(y_true_onehot * np.log(y_pred), axis=1))


if __name__ == "__main__":
  
    y_true_reg = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred_reg = np.array([2.5, 0.0, 2.1, 7.8])
    print("MSE:", mse(y_true_reg, y_pred_reg))

  
    y_true_cls = np.array([1, 0, 1, 0])
    y_pred_cls = np.array([0.9, 0.1, 0.8, 0.3])
    print("Binary cross-entropy:", binary_cross_entropy(y_true_cls, y_pred_cls))

    
    y_true_cat = np.array([[0, 1, 0], [1, 0, 0]])
    y_pred_cat = np.array([[0.1, 0.7, 0.2], [0.8, 0.1, 0.1]])
    print("Categorical cross-entropy:", categorical_cross_entropy(y_true_cat, y_pred_cat))
