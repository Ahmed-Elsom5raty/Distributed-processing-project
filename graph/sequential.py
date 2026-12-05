from .core import run_algorithm, run_task


def sequential_map(kind, graph, chunks, payload, emit, should_stop):
    # process chunks one after another, reporting each one immediately
    for i, (s, e) in enumerate(chunks):
        emit(i, run_task(i, kind, graph, s, e, payload))
        if should_stop and should_stop():
            return True
    return False


def run_sequential(graph, algorithm, chunk_size, **kw):
    result = run_algorithm(algorithm, graph, chunk_size, sequential_map, **kw)
    result.update(setup_time=0.0, workers=1, scheduling="sequential")
    return result
