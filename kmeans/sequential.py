from .core import run_kmeans, run_task


def sequential_map(X, chunks, centers):
    # process chunks one after another
    return [run_task(i, X[s:e], centers)
            for i, (s, e) in enumerate(chunks)]


def run_sequential(X, init, chunk_size, **kw):
    return run_kmeans(X, init, chunk_size, sequential_map, **kw)