from .core import assign_chunk, run_kmeans


def sequential_map(X, chunks, centers):
    # process chunks one after another
    return [assign_chunk(X[s:e], centers) for s, e in chunks]


def run_sequential(X, init, chunk_size, **kw):
    return run_kmeans(X, init, chunk_size, sequential_map, **kw)