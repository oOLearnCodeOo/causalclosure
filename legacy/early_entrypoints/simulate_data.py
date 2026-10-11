import random
from typing import List, Optional, Tuple

import igraph as ig
import networkx as nx
import numpy as np
import torch

DEVICE = torch.device("cpu")
rng_np = np.random.default_rng(0)


def _random_permutation(M: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly permute the rows and columns of the matrix."""
    P = rng.permutation(np.eye(M.shape[0]))
    return P.T @ M @ P


def simulate_dag(
    d: int,
    s0: int,
    graph_type: str = "ER",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate the adjacency matrix (d, d) of a random DAG, with values in {0,1}.
    graph_type ∈ {'ER', 'SF', 'BP'}
    """
    if rng is None:
        rng = rng_np

    def _graph_to_adj(G) -> np.ndarray:
        return np.asarray(G.get_adjacency().data, dtype=int)

    # Try to tie igraph / python random's randomness to the same seed as well
    seed = int(rng.integers(0, 2**31 - 1))
    random.seed(seed)
    np.random.seed(seed)

    if graph_type == "ER":
        G_und = ig.Graph.Erdos_Renyi(n=d, m=s0)
        B_und = _graph_to_adj(G_und)
        B = np.tril(_random_permutation(B_und, rng), k=-1)
    elif graph_type == "SF":
        G = ig.Graph.Barabasi(n=d, m=max(1, int(round(s0 / d))), directed=True)
        B = _graph_to_adj(G)
    elif graph_type == "BP":
        top = int(0.2 * d)
        G = ig.Graph.Random_Bipartite(
            top,
            d - top,
            m=s0,
            directed=True,
            neimode=ig.OUT,
        )
        B = _graph_to_adj(G)
    else:
        raise ValueError(f"unknown graph type: {graph_type}")

    B = _random_permutation(B, rng)
    assert ig.Graph.Adjacency(B.tolist()).is_dag(), "simulate_dag produced cyclic graph!"
    return B


def simulate_parameter(
    B: np.ndarray,
    w_ranges: Tuple[Tuple[float, float], ...] = ((-2.0, -0.5), (0.5, 2.0)),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Given a 0/1 adjacency matrix B, randomly generate a weight matrix W."""
    if rng is None:
        rng = rng_np

    W = np.zeros_like(B, dtype=float)
    S = rng.integers(len(w_ranges), size=B.shape)
    for idx, (low, high) in enumerate(w_ranges):
        W += B * (S == idx) * rng.uniform(low, high, size=B.shape)
    return W


def _sample_noise(
    scale: float,
    n: int,
    sem_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if sem_type == "gauss":
        return rng.normal(0.0, scale, n)
    if sem_type == "exp":
        return rng.exponential(scale, n)
    if sem_type == "gumbel":
        return rng.gumbel(0.0, scale, n)
    if sem_type == "uniform":
        return rng.uniform(-scale, scale, n)
    if sem_type == "logistic":
        return rng.logistic(0.0, scale, n)
    if sem_type == "poisson":
        return rng.poisson(scale, n)
    raise ValueError(f"Unknown sem_type: {sem_type}")


def _topological_sort(W: np.ndarray) -> Tuple[List[int], List[List[int]]]:
    """Return (topological order, each node's parent list)."""
    d = W.shape[0]
    adj = (W != 0).astype(int)
    indeg = adj.sum(0)
    parents = [list(np.where(adj[:, j])[0]) for j in range(d)]

    order, stack = [], [i for i in range(d) if indeg[i] == 0]
    while stack:
        v = stack.pop()
        order.append(v)
        for u in np.where(adj[v])[0]:
            indeg[u] -= 1
            if indeg[u] == 0:
                stack.append(u)

    if len(order) != d:
        raise ValueError("Graph contains cycle, topological sort failed.")
    return order, parents


def simulate_linear_sem(
    W: np.ndarray,
    n: int,
    sem_type: str = "gauss",
    noise_scale: float = 1e-3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate an n x d data matrix X satisfying x = Wx + noise."""
    if rng is None:
        rng = rng_np

    d = W.shape[0]
    X = np.zeros((n, d), dtype=float)
    topo_order, parents = _topological_sort(W)
    scale_vec = noise_scale * np.ones(d)

    for j in topo_order:
        if parents[j]:
            X[:, j] = X[:, parents[j]] @ W[parents[j], j]
        X[:, j] += _sample_noise(scale_vec[j], n, sem_type, rng)
    return X


def compute_reachability(G: nx.DiGraph):
    """Return dict: u -> set(nodes reachable from u)."""
    R = {u: set() for u in G.nodes()}
    for u in G.nodes():
        stack = [u]
        while stack:
            x = stack.pop()
            for y in G.successors(x):
                if y not in R[u]:
                    R[u].add(y)
                    stack.append(y)
    return R


def sample_subDAG_v2(
    full_DAG: nx.DiGraph,
    sample_num: int,
    p_parent: float = 0.8,
    p_reach: float = 0.7,
    p_reverse: float = 0.05,
    p_other: float = 0.005,
    rng: Optional[np.random.Generator] = None,
) -> List[nx.DiGraph]:
    if not nx.is_directed_acyclic_graph(full_DAG):
        raise ValueError("full_DAG must be acyclic")

    rng = rng or rng_np
    V = list(full_DAG.nodes())
    E = set(full_DAG.edges())
    R = compute_reachability(full_DAG)

    def edge_prob(u, v):
        if (u, v) in E:
            return p_parent
        if v in R[u]:
            return p_reach
        if u in R[v]:
            return p_reverse
        return p_other

    samples = []
    for _ in range(sample_num):
        pairs = [(u, v) for u in V for v in V if u != v]
        rng.shuffle(pairs)
        G = nx.DiGraph()
        G.add_nodes_from(V)
        for u, v in pairs:
            if rng.random() < edge_prob(u, v):
                G.add_edge(u, v)
                if not nx.is_directed_acyclic_graph(G):
                    G.remove_edge(u, v)
        samples.append(G)
    return samples


def _graph2mat(g: nx.DiGraph, nodes: Optional[List[int]] = None) -> np.ndarray:
    nodes = nodes or list(g.nodes())
    return nx.to_numpy_array(g, nodelist=nodes, dtype=int)


def build_dataset_pairwise(
    full_DAG: nx.DiGraph,
    sample_num: int,
    device: torch.device = DEVICE,
    rng: Optional[np.random.Generator] = None,
):
    """
    Returns:
      G_obs (K,d,d): 0/1 adjacency matrix
      M     (K,d,d): 0/1 mask (set to 1 if i->j or j->i ever occurs)
    """
    rng = rng or rng_np
    sub_dags = sample_subDAG_v2(full_DAG, sample_num, rng=rng)
    d, K = full_DAG.number_of_nodes(), len(sub_dags)

    G_obs = torch.zeros((K, d, d), device=device)
    M = torch.zeros_like(G_obs)
    node_order = list(full_DAG.nodes())

    for k, g in enumerate(sub_dags):
        A = torch.tensor(_graph2mat(g, nodes=node_order), dtype=torch.float32, device=device)
        G_obs[k] = A
        pair_mask = (A + A.t()) > 0
        M[k][pair_mask] = 1.0

    eye = torch.eye(d, device=device)
    G_obs *= (1 - eye)
    M *= (1 - eye)
    return G_obs, M


def simulate_nonlinear_sem(
    B: np.ndarray,
    n: int,
    sem_type: str = "mlp",
    noise_type: str = "gauss",
    noise_scale: float | np.ndarray = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Nonlinear SEM data simulation: x_j = f_j(x_pa(j)) + noise_j
    sem_type ∈ {'mlp', 'mim', 'gp', 'gp-add'}
    noise_type ∈ {'gauss', 'exp', 'gumbel', 'uniform', 'logistic', 'poisson'}
    """
    if rng is None:
        rng = rng_np

    d = B.shape[0]
    X = np.zeros((n, d), dtype=float)

    if np.isscalar(noise_scale):
        scale_vec = float(noise_scale) * np.ones(d, dtype=float)
    else:
        noise_scale = np.asarray(noise_scale, dtype=float)
        if noise_scale.shape != (d,):
            raise ValueError(
                f"noise_scale shape must be ({d},), got {noise_scale.shape}"
            )
        scale_vec = noise_scale

    topo_order, parents = _topological_sort(B)

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def _simulate_single_equation(X_pa: np.ndarray, scale: float) -> np.ndarray:
        z = _sample_noise(scale=scale, n=n, sem_type=noise_type, rng=rng)
        pa_size = X_pa.shape[1]

        if pa_size == 0:
            return z

        if sem_type == "mlp":
            hidden = 100
            W1 = rng.uniform(low=0.5, high=2.0, size=(pa_size, hidden))
            W1[rng.random(size=W1.shape) < 0.5] *= -1.0
            W2 = rng.uniform(low=0.5, high=2.0, size=hidden)
            W2[rng.random(size=W2.shape) < 0.5] *= -1.0
            h = _sigmoid(X_pa @ W1)
            x = h @ W2 + z
        elif sem_type == "mim":
            w1 = rng.uniform(low=0.5, high=2.0, size=pa_size)
            w1[rng.random(pa_size) < 0.5] *= -1.0
            w2 = rng.uniform(low=0.5, high=2.0, size=pa_size)
            w2[rng.random(pa_size) < 0.5] *= -1.0
            w3 = rng.uniform(low=0.5, high=2.0, size=pa_size)
            w3[rng.random(pa_size) < 0.5] *= -1.0
            x = np.tanh(X_pa @ w1) + np.cos(X_pa @ w2) + np.sin(X_pa @ w3) + z
        elif sem_type == "gp":
            from sklearn.gaussian_process import GaussianProcessRegressor

            gp = GaussianProcessRegressor()
            x_gp = gp.sample_y(X_pa, random_state=int(rng.integers(2**32)))
            x = x_gp.reshape(-1) + z
        elif sem_type == "gp-add":
            from sklearn.gaussian_process import GaussianProcessRegressor

            x_gp = np.zeros(n, dtype=float)
            for i in range(pa_size):
                gp = GaussianProcessRegressor()
                Xi = X_pa[:, [i]]
                x_gp += gp.sample_y(
                    Xi,
                    random_state=int(rng.integers(2**32)),
                ).reshape(-1)
            x = x_gp + z
        else:
            raise ValueError(f"Unknown nonlinear sem_type: {sem_type}")

        return x

    for j in topo_order:
        pa = parents[j]
        X_pa = X[:, pa] if pa else np.zeros((n, 0), dtype=float)
        X[:, j] = _simulate_single_equation(X_pa, scale_vec[j])

    return X
