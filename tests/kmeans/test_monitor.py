from kmeans.data import generate_data, init_centers
from kmeans.monitor import Monitor
from kmeans.sequential import run_sequential


def test_monitor():
    X = generate_data(1_000)
    monitor = Monitor()
    monitor.start()
    result = run_sequential(X, init_centers(X, 5), 300,
                            on_task=monitor.add_task)
    monitor.stop()
    stats = monitor.snapshot()
    assert stats["completed_tasks"] == len(result["tasks"])
    assert stats["failed_tasks"] == 0
    assert stats["active_workers"] == 1
    assert stats["peak_ram_mb"] > 0