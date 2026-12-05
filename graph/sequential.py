from .core import run_algorithm, run_task


def sequential_map(kind, graph, chunks, payload):
    # process chunks one after another
    return [run_task(i, kind, graph, s, e, payload)
            for i, (s, e) in enumerate(chunks)]


def run_sequential(graph, algorithm, chunk_size, **kw):
    return run_algorithm(algorithm, graph, chunk_size, sequential_map, **kw)
