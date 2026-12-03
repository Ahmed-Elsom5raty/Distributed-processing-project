import csv
import time
import tracemalloc

from kmeans.data import generate_data, init_centers
from kmeans.sequential import run_sequential

REPEATS = 3


def measure(n, k, chunk_size):
    X = generate_data(n, k=k)
    init = init_centers(X, k)

    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = run_sequential(X, init, chunk_size)
        times.append(time.perf_counter() - start)

    # memory is measured in a separate run, because tracing slows the code
    tracemalloc.start()
    run_sequential(X, init, chunk_size)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    return {"mode": "sequential", "n": n, "k": k, "chunk_size": chunk_size,
            "time_sec": round(sum(times) / REPEATS, 4),
            "iterations": result["iterations"],
            "sse": round(float(result["sse"]), 2),
            "peak_mem_mb": round((X.nbytes + peak) / 1024**2, 1)}


def main():
    # data sizes and K values
    cases = [(n, k, 10_000)
             for n in (10_000, 100_000, 1_000_000)
             for k in (3, 5, 10)]
    # chunk size experiment
    cases += [(100_000, 5, c) for c in (100, 1_000, 10_000, 50_000)]

    rows = []
    for case in cases:
        row = measure(*case)
        rows.append(row)
        print(row, flush=True)

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("saved results.csv")


if __name__ == "__main__":
    main()