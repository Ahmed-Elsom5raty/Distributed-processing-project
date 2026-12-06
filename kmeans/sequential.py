from .core import run_kmeans, run_task


def sequential_map(X, chunks, centers, emit, should_stop, log=True):
    # process chunks one after another, reporting each one immediately
    for i, (s, e) in enumerate(chunks):
        part = run_task(i, X[s:e], centers)
        if emit:
            emit(i, part)
        if should_stop and should_stop():
            return True
    return False


def run_sequential(X, init, chunk_size, **kw):
    result = run_kmeans(X, init, chunk_size, sequential_map, **kw)
    result.update(setup_time=0.0, workers=1, scheduling="sequential")
    return result
