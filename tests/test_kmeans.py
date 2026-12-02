import numpy as np
from sklearn.cluster import KMeans

from kmeans.data import generate_data, init_centers
from kmeans.sequential import run_sequential


def test_matches_sklearn():
    X = generate_data(10_000)
    init = init_centers(X, 5)
    ours = run_sequential(X, init, 999, tol=0, max_iter=300)
    ref = KMeans(5, init=init, n_init=1, tol=0, max_iter=300,
                 algorithm="lloyd").fit(X)
    assert np.allclose(ours["centers"], ref.cluster_centers_)