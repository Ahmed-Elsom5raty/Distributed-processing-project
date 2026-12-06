"""Problem definitions, runner lookup and feature detection.

The GUI must keep working while the computation engine is upgraded in
parallel, so every optional keyword is detected with ``inspect.signature``
instead of being assumed.
"""
import copy
import inspect
import math
import os

PROBLEMS = ("kmeans", "graph")
MODES = ("sequential", "multicore", "distributed")
GRAPH_ALGORITHMS = ("bfs", "pagerank", "degree")
CHUNK_PRESETS = (100, 1_000, 10_000, 50_000)
BFS_CHUNK_PRESETS = (1, 5, 10, 25)


def default_config(problem="kmeans", mode="multicore"):
    return {
        "problem": problem,
        "mode": mode,
        "fake": False,
        "dataset": {
            "source": "generate",
            "path": "",
            "n": 10_000,
            "dim": 2,
            "true_k": 5,
            "avg_degree": 5,
            "kind": "random",
            "seed": 42,
        },
        "kmeans": {"k": 5, "max_iter": 100, "tol": 1e-6},
        "graph": {
            "algorithm": "pagerank",
            "sources": 50,
            "damping": 0.85,
            "max_iter": 100,
            "tol": 1e-10,
        },
        "execution": {
            "workers": max(1, min(4, os.cpu_count() or 1)),
            "chunk_size": 10_000,
            "scheduling": "dynamic",
            "balance": False,
            "repeats": 3,
            "seed": 42,
            "kill_after": None,
        },
        "study": "",
    }


def clone(config):
    return copy.deepcopy(config)


def _mode_module(problem, mode):
    if problem == "kmeans":
        return {
            "sequential": "kmeans.sequential",
            "multicore": "kmeans.multicore",
            "distributed": "kmeans.distributed",
        }[mode]
    return {
        "sequential": "graph.sequential",
        "multicore": "graph.multicore",
        "distributed": "graph.distributed",
    }[mode]


def runner(problem, mode):
    """Return the run_* callable for a problem and mode."""
    import importlib

    module = importlib.import_module(_mode_module(problem, mode))
    if mode == "sequential":
        return module.run_sequential
    if mode == "multicore":
        return module.run_multicore
    return getattr(module, "run_distributed", None) or module.run_dask


def signature_info(func):
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return set(), False
    names = set(sig.parameters)
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD
                 for p in sig.parameters.values())
    return names, var_kw


def accepts(func, name):
    names, var_kw = signature_info(func)
    return name in names or var_kw


def supports(problem, mode, feature, algorithm=None):
    """Feature detection that respects the engine's **kwargs forwarding."""
    if feature in ("client", "controller", "kill_after"):
        # Only the Dask runners manage a client / controller explicitly.
        if mode != "distributed":
            return False
        return accepts(runner(problem, mode), feature)
    if feature == "balance":
        if problem != "graph" or algorithm == "bfs":
            return False
        try:
            from graph.core import ALGORITHMS
        except ImportError:
            return False
        return accepts(ALGORITHMS[algorithm], "balance")
    if feature == "sources":
        return problem == "graph" and algorithm == "bfs"
    if feature in ("damping", "max_iter", "tol"):
        if problem == "kmeans":
            return True
        if algorithm != "pagerank":
            return False
    return accepts(runner(problem, mode), feature)


def chunk_presets(problem, algorithm=None):
    if problem == "graph" and algorithm == "bfs":
        return list(BFS_CHUNK_PRESETS)
    return list(CHUNK_PRESETS)


def dataset_key(config):
    ds = config["dataset"]
    problem = config["problem"]
    if problem == "kmeans":
        return ("kmeans", ds["source"], ds.get("path"), ds["n"], ds["dim"],
                ds["true_k"], ds["seed"],
                config["kmeans"]["k"], config["execution"].get("seed"))
    return ("graph", ds["source"], ds.get("path"), ds["n"], ds["avg_degree"],
            ds["kind"], ds["seed"],
            config["graph"]["algorithm"], config["graph"].get("sources"),
            config["execution"].get("seed"))


def build_dataset(config):
    """Generate (or load) the data and the shared K-Means initial centres."""
    ds = config["dataset"]
    problem = config["problem"]
    if problem == "kmeans":
        from kmeans.data import generate_data, init_centers, load_data
        if ds["source"] == "load" and ds.get("path"):
            X = load_data(ds["path"])
        else:
            X = generate_data(int(ds["n"]), int(ds["dim"]),
                              int(ds["true_k"]), int(ds["seed"]))
        k = int(config["kmeans"]["k"])
        if k < 1 or k > len(X):
            raise ValueError("K must be between 1 and the number of points")
        init = init_centers(X, k, seed=int(config["execution"].get("seed", 42)))
        return {"X": X, "init": init}
    from graph.data import generate_graph, load_graph, pick_sources
    if ds["source"] == "load" and ds.get("path"):
        g = load_graph(ds["path"])
    else:
        g = generate_graph(int(ds["n"]), float(ds["avg_degree"]),
                           kind=ds["kind"], seed=int(ds["seed"]))
    sources = None
    if config["graph"]["algorithm"] == "bfs":
        sources = pick_sources(g, int(config["graph"]["sources"]),
                               seed=int(config["execution"].get("seed", 42)))
    return {"graph": g, "sources": sources}


def run_once(config, data, callbacks, should_stop, controller=None,
             client=None):
    """Call the real engine runner with only the keywords it supports."""
    problem = config["problem"]
    mode = config["mode"]
    ex = config["execution"]
    algorithm = config["graph"]["algorithm"] if problem == "graph" else None
    func = runner(problem, mode)

    kwargs = {}
    for name in ("on_task", "on_progress", "on_event"):
        if supports(problem, mode, name, algorithm):
            kwargs[name] = getattr(callbacks, name)
    if supports(problem, mode, "should_stop", algorithm):
        kwargs["should_stop"] = should_stop

    if problem == "kmeans":
        args = (data["X"], data["init"], int(ex["chunk_size"]))
        if mode != "sequential":
            kwargs["workers"] = int(ex["workers"])
        if mode in ("multicore", "distributed"):
            kwargs["scheduling"] = ex["scheduling"]
        kwargs["max_iter"] = int(config["kmeans"]["max_iter"])
        kwargs["tol"] = float(config["kmeans"]["tol"])
    else:
        args = (data["graph"], algorithm, int(ex["chunk_size"]))
        if algorithm == "bfs":
            kwargs["sources"] = data["sources"]
        else:
            if ex.get("balance") and supports(problem, mode, "balance",
                                              algorithm):
                kwargs["balance"] = True
        if algorithm == "pagerank":
            kwargs["damping"] = float(config["graph"]["damping"])
            kwargs["max_iter"] = int(config["graph"]["max_iter"])
            kwargs["tol"] = float(config["graph"]["tol"])
        if mode != "sequential":
            kwargs["workers"] = int(ex["workers"])
        if mode in ("multicore", "distributed"):
            kwargs["scheduling"] = ex["scheduling"]

    if mode == "distributed":
        if client is not None and supports(problem, mode, "client", algorithm):
            kwargs["client"] = client
        if controller is not None and supports(problem, mode, "controller",
                                               algorithm):
            kwargs["controller"] = controller
        kill_after = ex.get("kill_after")
        if kill_after and supports(problem, mode, "kill_after", algorithm):
            kwargs["kill_after"] = float(kill_after)
    return func(*args, **kwargs)


def total_tasks(config):
    """Best-effort task count for the progress bar (non-iterative modes)."""
    ds = config["dataset"]
    chunk = max(1, int(config["execution"]["chunk_size"]))
    if config["problem"] == "graph" and config["graph"]["algorithm"] == "bfs":
        return max(1, math.ceil(int(config["graph"]["sources"]) / chunk))
    if ds["source"] == "load":
        return 0
    return max(1, math.ceil(int(ds["n"]) / chunk))


def describe(config):
    """Short human label used in the monitor and history."""
    problem = config["problem"]
    if problem == "kmeans":
        return (f"K-Means K={config['kmeans']['k']} "
                f"n={config['dataset']['n']:,}")
    return (f"{config['graph']['algorithm']} "
            f"n={config['dataset']['n']:,} "
            f"deg={config['dataset']['avg_degree']}")
