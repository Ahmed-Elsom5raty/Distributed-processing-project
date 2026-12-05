import os
import time

from distributed import Client, LocalCluster

from .core import run_kmeans, run_task


def run_dask(
    X,
    init,
    chunk_size,
    workers=None,
    scheduling="dynamic",
    max_iter=100,
    tol=1e-6,
    on_progress=None,
    should_stop=None,
    on_task=None,
):
    """
    Run K-Means using Dask Distributed.

    scheduling:
        - "static": assign chunks to workers using round-robin.
        - "dynamic": let Dask Scheduler distribute tasks automatically.
    """

    # Validate scheduling mode
    if scheduling not in ("static", "dynamic"):
        raise ValueError(
            "scheduling must be 'static' or 'dynamic'"
        )

    # Validate number of workers
    if workers is None:
        workers = os.cpu_count() or 1

    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    # Create Dask cluster
    setup_start = time.perf_counter()

    cluster = LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=None,
    )

    client = Client(cluster)

    try:
        # Wait until all workers are available
        client.wait_for_workers(workers)

        setup_time = time.perf_counter() - setup_start

        # Get available worker addresses
        worker_addresses = sorted(
            client.scheduler_info()["workers"].keys()
        )

        if not worker_addresses:
            raise RuntimeError("No Dask workers are available")

        # Map function called by run_kmeans in every iteration
        def map_fn(X, chunks, centers):

            futures = []

            for task_id, (start, end) in enumerate(chunks):

                submit_options = {
                    "pure": False,
                    "retries": 2,
                }

                if scheduling == "static":
                    # Assign tasks to workers in round-robin order
                    preferred_worker = worker_addresses[
                        task_id % len(worker_addresses)
                    ]

                    submit_options.update({
                        "workers": [preferred_worker],
                        "allow_other_workers": True,
                    })

                # Dynamic mode: no worker restriction.
                # Dask Scheduler chooses an available worker.

                future = client.submit(
                    run_task,
                    task_id,
                    X[start:end],
                    centers,
                    **submit_options,
                )

                futures.append(future)

            # Wait for all tasks and collect their results
            results = client.gather(futures)

            return results

        # Execute K-Means
        result = run_kmeans(
            X,
            init,
            chunk_size,
            map_fn,
            max_iter=max_iter,
            tol=tol,
            on_progress=on_progress,
            should_stop=should_stop,
            on_task=on_task,
        )

        # Add Distributed execution information
        result.update({
            "setup_time": setup_time,
            "workers": workers,
            "scheduling": scheduling,
        })

        return result

    finally:
        client.close()
        cluster.close()
