import numpy as np
import pytest

from graph.core import balanced_chunks, make_chunks
from graph.data import (build_graph, generate_graph, load_graph, pick_sources,
                        to_networkx)
from graph.monitor import Monitor
from graph.sequential import run_sequential


def nx_distances(g, source):
    import networkx as nx
    ref = nx.single_source_shortest_path_length(to_networkx(g), int(source))
    out = np.full(g.n, -1)
    for node, d in ref.items():
        out[node] = d
    return out


def test_generate_graph_is_clean():
    for kind in ("random", "powerlaw"):
        g = generate_graph(2_000, 5, kind=kind)
        src = np.repeat(np.arange(g.n), g.out_deg)
        assert not np.any(src == g.indices)  # no self loops
        assert len(np.unique(src.astype(np.int64) * g.n + g.indices)) == g.edges
        assert g.rindptr[-1] == g.edges == len(g.rindices)
    with pytest.raises(ValueError):
        generate_graph(100, kind="star")


def test_load_graph(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("src,dst\n0,1\n1,2\n2,0\n")
    g = load_graph(path)
    assert g.n == 3 and g.edges == 3


def test_bfs_known_distances():
    # 0 -> 1 -> 2 -> 3, and node 4 cannot be reached
    g = build_graph(5, [0, 1, 2], [1, 2, 3])
    r = run_sequential(g, "bfs", 1, sources=[0, 2], keep_distances=True)
    assert r["distances"].tolist() == [[0, 1, 2, 3, -1], [-1, -1, 0, 1, -1]]
    assert r["summary"].tolist() == [[4, 6, 3], [2, 1, 1]]


def test_bfs_matches_networkx():
    g = generate_graph(3_000, 4)
    sources = pick_sources(g, 10)
    r = run_sequential(g, "bfs", 3, sources=sources, keep_distances=True)
    for source, dist in zip(sources, r["distances"]):
        assert np.array_equal(dist, nx_distances(g, source))


def test_degree_matches_networkx():
    import networkx as nx
    g = generate_graph(3_000, 4)
    ref = nx.degree_centrality(to_networkx(g))
    r = run_sequential(g, "degree", 700)
    assert np.allclose(r["centrality"], [ref[i] for i in range(g.n)])


def test_pagerank_matches_networkx():
    import networkx as nx
    g = generate_graph(3_000, 4)  # many nodes have no out-edges
    assert (g.out_deg == 0).any()
    ref = nx.pagerank(to_networkx(g), alpha=0.85, tol=1e-12, max_iter=1_000)
    r = run_sequential(g, "pagerank", 700, max_iter=1_000)
    assert np.abs(r["ranks"] - [ref[i] for i in range(g.n)]).max() < 1e-6
    assert abs(r["ranks"].sum() - 1) < 1e-9


@pytest.mark.parametrize("algorithm", ["bfs", "degree", "pagerank"])
def test_chunk_size_does_not_change_result(algorithm):
    g = generate_graph(1_000, 4)
    kw = {"sources": pick_sources(g, 9)} if algorithm == "bfs" else {}
    key = {"bfs": "summary", "degree": "degree", "pagerank": "ranks"}[algorithm]
    base = run_sequential(g, algorithm, 1_000, **kw)[key]
    # uneven split, chunk bigger than the data, very small chunk
    for chunk_size in (333, 5_000, 7, 1):
        assert np.array_equal(run_sequential(g, algorithm, chunk_size, **kw)[key],
                              base)


def test_chunks_lose_and_repeat_nothing():
    g = generate_graph(1_003, 4, kind="powerlaw")
    for chunks in (make_chunks(g.n, 100), balanced_chunks(g, 100)):
        assert chunks[0][0] == 0 and chunks[-1][1] == g.n
        assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
        assert all(s < e for s, e in chunks)


def test_balanced_chunks_have_similar_work():
    g = generate_graph(20_000, 10, kind="powerlaw")
    cost = np.diff(g.rindptr) + 1
    equal = [cost[s:e].sum() for s, e in make_chunks(g.n, 2_500)]
    balanced = [cost[s:e].sum() for s, e in balanced_chunks(g, 2_500)]
    assert max(balanced) / np.mean(balanced) < max(equal) / np.mean(equal)


def test_balance_does_not_change_ranks():
    g = generate_graph(2_000, 5, kind="powerlaw")
    plain = run_sequential(g, "pagerank", 250)
    balanced = run_sequential(g, "pagerank", 250, balance=True)
    assert np.array_equal(plain["ranks"], balanced["ranks"])
    assert plain["iterations"] == balanced["iterations"]


def test_tiny_graphs():
    one = build_graph(1, [], [])
    assert run_sequential(one, "degree", 5)["centrality"].tolist() == [1.0]
    assert run_sequential(one, "pagerank", 5)["ranks"].tolist() == [1.0]
    assert run_sequential(one, "bfs", 5, sources=[0])["summary"].tolist() == [[1, 0, 0]]
    two = build_graph(2, [], [])  # no edges at all
    r = run_sequential(two, "pagerank", 1)
    assert np.allclose(r["ranks"], [0.5, 0.5])
    with pytest.raises(ValueError):
        run_sequential(two, "bfs", 1, sources=[5])
    with pytest.raises(ValueError):
        run_sequential(two, "colouring", 1)


def test_task_log():
    g = generate_graph(1_000, 4)
    r = run_sequential(g, "pagerank", 300)
    # 1000 nodes in chunks of 300 = 4 tasks per iteration
    assert len(r["tasks"]) == 4 * r["iterations"]
    assert all(t["end"] >= t["start"] for t in r["tasks"])
    r = run_sequential(g, "bfs", 3, sources=pick_sources(g, 10))
    assert len(r["tasks"]) == 4  # 10 sources in chunks of 3


def test_stop():
    g = generate_graph(1_000, 4)
    for algorithm in ("bfs", "degree", "pagerank"):
        kw = {"sources": [0, 1]} if algorithm == "bfs" else {}
        r = run_sequential(g, algorithm, 100, should_stop=lambda: True, **kw)
        assert r["iterations"] == 0 and r["tasks"] == []


def test_monitor():
    g = generate_graph(1_000, 4)
    monitor = Monitor()
    monitor.start()
    r = run_sequential(g, "pagerank", 300, on_task=monitor.add_task)
    monitor.stop()
    stats = monitor.snapshot()
    assert stats["completed_tasks"] == len(r["tasks"])
    assert stats["failed_tasks"] == 0
    assert stats["active_workers"] == 1
    assert stats["peak_ram_mb"] > 0
