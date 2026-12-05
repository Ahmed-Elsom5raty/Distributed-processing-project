import numpy as np

from kmeans.data import generate_data, init_centers
from kmeans.sequential import run_sequential
from kmeans.multicore import run_multicore
from kmeans.distributed import run_dask


def print_result(name, result):
    print(f"\n{name}")
    print("-" * 40)
    print("SSE:", result["sse"])
    print("Iterations:", result["iterations"])
    print("Final Centers:")
    print(result["centers"])


if __name__ == "__main__":

    # 1. Generate dataset
    print("=" * 50)
    print("DISTRIBUTED K-MEANS CORRECTNESS TEST")
    print("=" * 50)

    X = generate_data(1000, k=3)
    initial = init_centers(X, 3)

    print("\nDataset Size:", len(X))
    print("Number of Clusters:", len(initial))
    print("Chunk Size: 200")
    print("Workers: 2")

    # 2. Sequential execution
    seq = run_sequential(
        X,
        initial,
        chunk_size=200
    )

    # 3. Multi-core execution
    multi = run_multicore(
        X,
        initial,
        chunk_size=200,
        workers=2
    )

    # 4. Dask Static Scheduling
    static = run_dask(
        X,
        initial,
        chunk_size=200,
        workers=2,
        scheduling="static"
    )

    # 5. Dask Dynamic Scheduling
    dynamic = run_dask(
        X,
        initial,
        chunk_size=200,
        workers=2,
        scheduling="dynamic"
    )

    # 6. Print results
    print_result("SEQUENTIAL", seq)
    print_result("MULTI-CORE", multi)
    print_result("DASK STATIC", static)
    print_result("DASK DYNAMIC", dynamic)

    # 7. Compare SSE
    print("\n" + "=" * 50)
    print("SSE COMPARISON")
    print("=" * 50)

    print("Sequential == Multi-core:",
          np.isclose(seq["sse"], multi["sse"]))

    print("Sequential == Dask Static:",
          np.isclose(seq["sse"], static["sse"]))

    print("Sequential == Dask Dynamic:",
          np.isclose(seq["sse"], dynamic["sse"]))

    # 8. Compare iterations
    print("\n" + "=" * 50)
    print("ITERATIONS COMPARISON")
    print("=" * 50)

    print("Sequential == Multi-core:",
          seq["iterations"] == multi["iterations"])

    print("Sequential == Dask Static:",
          seq["iterations"] == static["iterations"])

    print("Sequential == Dask Dynamic:",
          seq["iterations"] == dynamic["iterations"])

    # 9. Compare final centers
    print("\n" + "=" * 50)
    print("FINAL CENTERS COMPARISON")
    print("=" * 50)

    print("Sequential == Multi-core:",
          np.allclose(seq["centers"], multi["centers"]))

    print("Sequential == Dask Static:",
          np.allclose(seq["centers"], static["centers"]))

    print("Sequential == Dask Dynamic:",
          np.allclose(seq["centers"], dynamic["centers"]))

    # 10. Task information
    print("\n" + "=" * 50)
    print("TASK INFORMATION")
    print("=" * 50)

    print("Static Tasks:", len(static["tasks"]))
    print("Dynamic Tasks:", len(dynamic["tasks"]))

    print("Static Workers:", static["workers"])
    print("Dynamic Workers:", dynamic["workers"])

    # 11. Final correctness status
    checks = [
        np.isclose(seq["sse"], multi["sse"]),
        np.isclose(seq["sse"], static["sse"]),
        np.isclose(seq["sse"], dynamic["sse"]),

        seq["iterations"] == multi["iterations"],
        seq["iterations"] == static["iterations"],
        seq["iterations"] == dynamic["iterations"],

        np.allclose(seq["centers"], multi["centers"]),
        np.allclose(seq["centers"], static["centers"]),
        np.allclose(seq["centers"], dynamic["centers"]),
    ]

    print("\n" + "=" * 50)

    if all(checks):
        print("ALL CORRECTNESS TESTS PASSED!")
    else:
        print("SOME CORRECTNESS TESTS FAILED!")

    print("=" * 50)
