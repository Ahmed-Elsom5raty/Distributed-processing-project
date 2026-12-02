import numpy as np


def generate_data(n, dim=2, k=5, seed=42):
    # n points around k random centers
    rng = np.random.default_rng(seed)
    true_centers = rng.uniform(-10, 10, size=(k, dim))
    labels = rng.integers(0, k, size=n)
    return true_centers[labels] + rng.normal(size=(n, dim))


def load_data(path):
    # numeric CSV with one header row
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def init_centers(X, k, seed=42):
    # pick k different points as starting centers
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), size=k, replace=False)].copy()