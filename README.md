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
- `kmeans/monitor.py`: CPU and memory sampling plus task counters
- `benchmark.py`: CSV benchmark runner
- `charts.py`: task timelines and benchmark charts

## Adding a new mode
Write a `map_fn(X, chunks, centers)` that calls
`run_task(i, X[s:e], centers)` for each chunk and returns
the results in chunk order, then pass it to `run_kmeans`.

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
