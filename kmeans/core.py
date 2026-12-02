import numpy as np


def make_chunks(n, chunk_size):
    # split n rows into (start, end) ranges
    return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]


def assign_chunk(X, centers):
    # squared distance from every point to every center
    d = (X**2).sum(1)[:, None] - 2 * X @ centers.T + (centers**2).sum(1)
    labels = d.argmin(1)
    k = len(centers)
    counts = np.bincount(labels, minlength=k)
    sums = np.stack([np.bincount(labels, weights=X[:, j], minlength=k)
                     for j in range(X.shape[1])], axis=1)
    sse = np.maximum(d[np.arange(len(X)), labels], 0).sum()
    return sums, counts, sse


def combine(parts, old_centers):
    # merge chunk results into new centers
    sums = sum(p[0] for p in parts)
    counts = sum(p[1] for p in parts)
    sse = sum(p[2] for p in parts)
    new = old_centers.copy()  # empty cluster keeps its old center
    mask = counts > 0
    new[mask] = sums[mask] / counts[mask][:, None]
    return new, sse


def run_kmeans(X, init, chunk_size, map_fn, max_iter=100, tol=1e-6,
               on_progress=None, should_stop=None):
    centers = init.copy()
    chunks = make_chunks(len(X), chunk_size)
    it = 0
    for it in range(1, max_iter + 1):
        if should_stop and should_stop():
            it -= 1
            break
        parts = map_fn(X, chunks, centers)
        new, sse = combine(parts, centers)
        shift = np.linalg.norm(new - centers)
        centers = new
        if on_progress:
            on_progress(it, shift, sse)
        if shift <= tol:
            break
    final_sse = sum(p[2] for p in map_fn(X, chunks, centers))
    return {"centers": centers, "iterations": it, "sse": final_sse}