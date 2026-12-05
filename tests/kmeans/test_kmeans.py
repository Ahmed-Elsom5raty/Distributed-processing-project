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
    


def test_task_log():
    X = generate_data(1_000)
    init = init_centers(X, 5)
    result = run_sequential(X, init, 300)
    # 1000 rows in chunks of 300 = 4 tasks per iteration
    assert len(result["tasks"]) == 4 * result["iterations"]
    assert all(t["end"] >= t["start"] for t in result["tasks"])    
    


def test_chunk_size_does_not_change_result():
    X = generate_data(1_000)
    init = init_centers(X, 5)
    # whole data, uneven split, chunk bigger than data, very small chunk
    base = run_sequential(X, init, 1_000)["centers"]
    for chunk_size in (333, 5_000, 7):
        centers = run_sequential(X, init, chunk_size)["centers"]
        assert np.allclose(centers, base)


def test_stop():
    X = generate_data(1_000)
    init = init_centers(X, 5)
    result = run_sequential(X, init, 100, should_stop=lambda: True)
    assert result["iterations"] == 0
    assert np.allclose(result["centers"], init)    