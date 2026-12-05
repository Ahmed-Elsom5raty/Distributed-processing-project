from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Graph:
    # directed graph in CSR form: out-edges (BFS) and in-edges (PageRank)
    n: int
    indptr: np.ndarray
    indices: np.ndarray
    rindptr: np.ndarray
    rindices: np.ndarray

    @property
    def edges(self):
        return len(self.indices)

    @property
    def out_deg(self):
        return np.diff(self.indptr)


def build_graph(n, src, dst):
    # drop self loops and repeated edges, then build both CSR forms
    if n < 1:
        raise ValueError("a graph needs at least one node")
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    keep = src != dst
    key = np.unique(src[keep] * n + dst[keep])  # sorted by (src, dst)
    src, dst = key // n, key % n
    indptr = np.concatenate(([0], np.cumsum(np.bincount(src, minlength=n))))
    order = np.argsort(dst, kind="stable")
    rindptr = np.concatenate(([0], np.cumsum(np.bincount(dst, minlength=n))))
    return Graph(n, indptr.astype(np.int64), dst.astype(np.int32),
                 rindptr.astype(np.int64), src[order].astype(np.int32))


def generate_graph(n, avg_degree=5, kind="random", seed=42, skew=0.8):
    # random: every node is equally likely to be a target
    # powerlaw: low node ids are hubs, so chunks of equal size cost unequal work
    rng = np.random.default_rng(seed)
    m = int(n * avg_degree)
    src = rng.integers(0, n, size=m)
    if kind == "random":
        dst = rng.integers(0, n, size=m)
    elif kind == "powerlaw":
        w = (np.arange(n) + 1.0) ** -skew
        dst = rng.choice(n, size=m, p=w / w.sum())
    else:
        raise ValueError("kind must be 'random' or 'powerlaw'")
    return build_graph(n, src, dst)


def load_graph(path, n=None):
    # edge list CSV "src,dst" with one header row, nodes numbered from 0
    edges = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64,
                       ndmin=2)
    if n is None:
        n = int(edges.max()) + 1 if edges.size else 1
    if edges.size == 0:
        return build_graph(n, [], [])
    return build_graph(n, edges[:, 0], edges[:, 1])


def pick_sources(graph, count, seed=42):
    # BFS start nodes, all different
    rng = np.random.default_rng(seed)
    return rng.choice(graph.n, size=min(count, graph.n), replace=False)


def to_networkx(graph):
    # only for checking results, never to compute them
    import networkx as nx
    g = nx.DiGraph()
    g.add_nodes_from(range(graph.n))
    src = np.repeat(np.arange(graph.n), graph.out_deg)
    g.add_edges_from(zip(src.tolist(), graph.indices.tolist()))
    return g
