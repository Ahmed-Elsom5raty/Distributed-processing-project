# Distributed Processing Project: K-Means

## Setup (Windows)
```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run tests
```
.venv\Scripts\python -m pytest
```

## Structure
- `kmeans/data.py`: generate or load data, pick initial centers
- `kmeans/core.py`: shared K-Means math and main loop
- `kmeans/sequential.py`: sequential mode
- `kmeans/multicore.py`: multiprocessing mode using shared memory
- `kmeans/distributed.py`: Dask mode (`run_distributed`, alias `run_dask`)
- `kmeans/monitor.py`: CPU and memory sampling plus task counters
- `common/control.py`: cluster helpers and `RunController` (kill a worker)
- `common/events.py`: event helpers shared by every mode
- `benchmark.py`: CSV benchmark runner
- `charts.py`: task timelines and benchmark charts

## Adding a new mode
Write a `map_fn(X, chunks, centers, emit, should_stop, log=True)` that calls
`run_task(i, X[s:e], centers)` for each chunk and calls `emit(i, part)` in
chunk order; return `True` if it stopped early. Then pass it to `run_kmeans`.
`log=False` marks the final, non-logged SSE pass.

## Multi-core usage

```python
from kmeans.data import generate_data, init_centers
from kmeans.multicore import run_multicore

X = generate_data(100_000, k=5)
initial = init_centers(X, 5)
result = run_multicore(X, initial, chunk_size=10_000,
                       workers=4, scheduling="dynamic")
print(result["centers"], result["iterations"], result["sse"])
```

`scheduling` accepts `dynamic` (one chunk per pool task) or `static`
(contiguous blocks sized for the worker count). Both return chunk results in
input order, preserving the sequential reduction order. `run_multicore` also
returns `setup_time`, `workers`, and `scheduling` alongside the sequential
result fields. Put multiprocessing entry points behind `if __name__ ==
"__main__":` when running a script on Windows.

## Distributed usage (Dask)

```python
from kmeans.data import generate_data, init_centers
from kmeans.distributed import run_distributed

X = generate_data(100_000, k=5)
initial = init_centers(X, 5)
result = run_distributed(X, initial, chunk_size=10_000, workers=4,
                         scheduling="dynamic", max_iter=100, tol=1e-6)
print(result["centers"], result["iterations"], result["sse"],
      result["converged"])
```

`run_distributed` (also available as `run_dask`) starts a `LocalCluster` and
stops it again, or reuses one you pass as `client=` (it is then left open).
`scheduling` is `dynamic` or `static`; static tasks are pinned to their planned
worker (`allow_other_workers=False`). The dataset is scattered once per run
(`broadcast=True`). The result has the sequential fields plus `setup_time`,
`workers`, `alive_workers`, `scheduling`, `sse_time`, `converged`, `stopped`
and `events`.

## Live hooks (GUI)

Every mode (sequential, multicore, distributed) accepts the same hooks:

- `on_progress(iteration, shift, sse)` after each K-Means iteration (graph:
  `on_progress(iteration, delta)`).
- `on_task(record)` as soon as a task finishes, before the run returns. The
  record is `{"task_id", "worker_id", "start", "end", "status", "iteration"}`
  (`status` is `"done"` or `"failed"`). In Dask, a task killed with its worker
  is reported as `failed`, then again as `done` on the worker that reruns it.
- `should_stop()` is polled between tasks/iterations; returning `True` stops
  the run and sets `result["stopped"]` (partial results are discarded).
- `on_event(event)` receives the live event timeline (also in `result["events"]`).

Events are plain dicts with `time` and `event`: `stopped`,
`worker_killed` (`worker`, `pid`, `running_tasks`), `failure_detected`
(`worker`, `alive`) and `task_rescheduled` (`task_id`, `iteration`,
`new_worker`).

### Killing a worker on demand

```python
from common.control import RunController

ctrl = RunController()
result = run_distributed(X, initial, 10_000, workers=4,
                         controller=ctrl, on_event=print)
# from another thread / GUI button:
ctrl.kill_worker(timeout=10)
```

`controller` is the thread-safe handle for a GUI button; `kill_after=seconds`
does the same on a timer. `common.control` also exports `start_cluster`,
`stop_cluster` and `worker_info` if you want to manage the cluster yourself.

## Benchmark and charts

Run the full experiment matrix (three timing repeats by default):

```sh
python benchmark.py --workers 4 --repeats 3 --out results.csv
python charts.py
```

For a small one-repeat run suitable for a quick check:

```sh
python benchmark.py --quick
```

The benchmark appends and flushes each case as it completes. It times full
calls including multiprocessing startup, records startup separately in
`setup_sec`, and measures peak memory in a separate `Monitor` run that includes
child processes. `charts.py` creates sequential and four-worker task timelines;
when `results.csv` exists, it also creates execution-time, speedup/efficiency,
and chunk-size plots. The full benchmark can take substantial time, especially
for large datasets and many workers.

# Problem 2: Large-scale graph processing

BFS (shortest paths), PageRank and degree centrality, written from scratch
with NumPy. NetworkX is used only to check the results in the tests, never to
compute them. Three modes: sequential, multi-core
(`multiprocessing`) and distributed (Dask `LocalCluster`).

## Structure

- `graph/data.py`: `Graph` (CSR, out-edges and in-edges), `generate_graph`
  (`random` or `powerlaw` hubs), `load_graph` (edge list CSV), `pick_sources`
- `graph/core.py`: the three algorithms, chunking, `balanced_chunks`, task log
- `graph/sequential.py`, `graph/multicore.py`, `graph/distributed.py`: the modes
- `graph/monitor.py`: the same `Monitor` as K-Means
- `graph_benchmark.py`: CSV benchmark runner (sizes, density, chunk size)
- `graph_charts.py`: timelines, execution time, speedup/efficiency, chunk size,
  density and overhead charts
- `graph_load_balance.py`: per-worker busy time, before and after balancing
- `graph_fault_tolerance.py`: kill a Dask worker while it runs

## Usage

```
from graph.data import generate_graph, pick_sources
from graph.sequential import run_sequential
from graph.multicore import run_multicore
from graph.distributed import run_distributed

g = generate_graph(100_000, avg_degree=5)
run_sequential(g, "pagerank", chunk_size=10_000)
run_multicore(g, "pagerank", 10_000, workers=4, scheduling="dynamic")
run_distributed(g, "pagerank", 10_000, workers=4, scheduling="static")
run_multicore(g, "bfs", 5, workers=4, sources=pick_sources(g, 50))
```

`algorithm` is `"bfs"`, `"pagerank"` or `"degree"`. Chunk size is nodes per
task, except for BFS where it is sources per task. Every result is a dict with
`tasks` (task log: `task_id`, `worker_id`, `start`, `end`, `status`,
`iteration`) and `iterations`, plus `ranks` (PageRank), `summary` (BFS: nodes
reached, sum of distances, farthest distance per source; `keep_distances=True`
also returns the full distance rows) or `degree`/`centrality`. Every result also
has `converged`, `stopped` and `events`. The parallel modes add `setup_time`,
`workers` and `scheduling`; Dask also adds `alive_workers`. The hooks are the
same as K-Means: `on_progress`, `should_stop`, `on_task`, `on_event`.
`run_distributed` additionally accepts `client=` (reuse a cluster),
`controller=` (a `RunController`) and `kill_after=seconds`.
`balance=True` (PageRank, degree) cuts chunks with equal work instead of
equal node count.

## Design

- **BFS**: the source nodes are split into chunks; each task runs complete BFS
  searches. The levels of one search are not split (level k+1 needs level k).
- **PageRank**: each task computes the new rank of its chunk of nodes from the
  in-edges of those nodes and returns only that slice; the main process joins
  the slices in order, handles the rank of nodes without out-edges and checks
  convergence. The next iteration needs the whole new vector. Multi-core: the
  main process writes it into shared memory. Dask: it is scattered with
  `broadcast=True` to every worker at every iteration. The graph itself is sent
  once (shared memory or `scatter(broadcast=True)`).
- **Degree centrality**: in + out degree per chunk of nodes, divided by n - 1
  (the NetworkX definition for directed graphs).
- Tasks are joined in chunk order, so all modes give identical results.
- **Scheduling**: static = tasks are assigned before the run (contiguous blocks;
  one pinned worker each in Dask). Dynamic = a free worker takes the next task.
- **Load balancing**: dynamic scheduling with small chunks, and
  `balanced_chunks` (equal in-edges per chunk). Hubs have low node ids in the
  `powerlaw` graphs, so equal-node chunks are very uneven there.
- **Fault tolerance**: `run_distributed(..., kill_after=seconds)` kills the
  busiest worker process. Its running tasks are logged as `failed`, the failure
  is detected through the scheduler, the tasks are run again on the remaining
  workers, and the worker is not restarted. `result["events"]` has the time line
  (`worker_killed`, `failure_detected`, `task_rescheduled`) for the Live Monitor.
  Use dynamic scheduling for this: static tasks are pinned to their worker.

## Run

```
python graph_benchmark.py --quick                  # small check
python graph_benchmark.py --workers 4 --repeats 3  # full matrix, takes long
python graph_charts.py
python graph_load_balance.py
python graph_fault_tolerance.py
```

The benchmark writes `results_graph.csv` (studies `size`, `density`, `chunk`).
`time_sec` is the average time of the run without pool or cluster startup
(`setup_sec`, which also includes sending the graph). `compute_sec` is the
sum of the task times and `overhead_sec` = `time_sec` - `compute_sec` / workers
is the estimate of communication and scheduling overhead. `max_diff` compares
the result with the sequential one (0.0 means identical). Peak memory is
measured in a separate `Monitor` run, as for K-Means. A Dask cluster is started
for every distributed case, so the full benchmark is slow.

Dask on Windows needs the `if __name__ == "__main__":` guard in your script,
like multiprocessing.
