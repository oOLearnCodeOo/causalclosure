from __future__ import annotations

from typing import Dict, List, Tuple, Union

import networkx as nx
import numpy as np
import torch
from numpy.typing import ArrayLike


# =========================================================
# Graph / DAG utilities
# =========================================================
def _topological_order_from_adj(adj: np.ndarray) -> np.ndarray:
    """
    Get a topological order from a 0/1 DAG adjacency matrix.
    adj[u, v] = 1 means u -> v
    Returns an np.int64 ndarray of shape (d,).
    """
    adj = (np.asarray(adj) != 0).astype(np.uint8)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"adj must be a square matrix, got shape={adj.shape}")

    d = adj.shape[0]
    indeg = adj.sum(axis=0).astype(np.int64)
    stack = np.flatnonzero(indeg == 0).tolist()
    order: list[int] = []

    while stack:
        v = stack.pop()
        order.append(v)

        children = np.flatnonzero(adj[v])
        for u in children:
            indeg[u] -= 1
            if indeg[u] == 0:
                stack.append(int(u))

    if len(order) != d:
        raise ValueError("Graph contains cycle, topological sort failed.")

    return np.asarray(order, dtype=np.int64)


def _reachability_matrix_from_adj(adj: np.ndarray) -> np.ndarray:
    """
    Compute the reachability matrix from a DAG adjacency matrix.
    reach[i, j] = True iff i can reach j by a directed path of length >= 1.

    The complexity is closer to O(s0 * d), where s0 is the number of edges.
    """
    adj = (np.asarray(adj) != 0).astype(np.uint8)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"adj must be a square matrix, got shape={adj.shape}")

    d = adj.shape[0]
    topo = _topological_order_from_adj(adj)
    reach = np.zeros((d, d), dtype=bool)

    for u in topo[::-1]:
        children = np.flatnonzero(adj[u])
        for v in children:
            reach[u, v] = True
            reach[u] |= reach[v]

    np.fill_diagonal(reach, False)
    return reach


def _reachability_matrix_from_adj(adj: np.ndarray) -> np.ndarray:
    """
    Compute the exact transitive closure from a 0/1 DAG adjacency matrix.
    Returns reach, where:
        reach[i, j] = True  <=>  i can reach j
    The diagonal defaults to False (a length-0 path does not count as reachability).
    """
    adj = (adj != 0).astype(np.uint8)
    d = adj.shape[0]

    topo = _topological_order_from_adj(adj)
    reach = np.zeros((d, d), dtype=bool)

    # process in reverse topological order: first know who the children can reach, then propagate back to the parents
    for u in reversed(topo):
        children = np.flatnonzero(adj[u])
        for v in children:
            reach[u, v] = True
            reach[u] |= reach[v]

    np.fill_diagonal(reach, False)
    return reach


def _bin_adj(A: torch.Tensor, thresh: float = 0.0, use_abs: bool = True) -> torch.Tensor:
    """Return bool adjacency on CPU."""
    X = A.abs() if use_abs else A
    return (X > thresh).to(torch.bool).detach().cpu()


def _kahn_remove(B: torch.Tensor) -> Tuple[List[int], torch.Tensor]:
    """
    Kahn removal on bool adjacency B (CPU).
    Returns topo (popped order) and removed mask (bool, shape [d]).
    """
    d = B.shape[0]
    indeg = B.sum(dim=0).to(torch.int64)
    queue = [i for i in range(d) if indeg[i].item() == 0]
    topo: List[int] = []
    removed = torch.zeros(d, dtype=torch.bool)

    while queue:
        u = queue.pop()
        if removed[u]:
            continue
        removed[u] = True
        topo.append(u)

        out = B[u]
        if out.any():
            vs = torch.nonzero(out, as_tuple=False).flatten().tolist()
            for v in vs:
                indeg[v] -= 1
                if indeg[v].item() == 0:
                    queue.append(v)

    return topo, removed


def is_dag_from_adj(A: torch.Tensor, thresh: float = 0.0) -> Tuple[bool, List[int]]:
    """
    Edge i->j present if |A[i,j]| > thresh.
    Returns (is_dag, topo_order). If not DAG, topo_order is partial order.
    """
    B = _bin_adj(A, thresh=thresh, use_abs=True)
    topo, removed = _kahn_remove(B)
    return removed.all().item(), topo


def find_cycle_nodes_from_adj(A: torch.Tensor, thresh: float = 0.0) -> List[int]:
    """
    If graph has cycles, return nodes not removed by Kahn (cycle-related / blocked nodes).
    """
    B = _bin_adj(A, thresh=thresh, use_abs=True)
    _, removed = _kahn_remove(B)
    return torch.nonzero(~removed, as_tuple=False).flatten().tolist()


# =========================================================
# Transitive closure / reachability
# =========================================================
def transitive_closure_bool(A: torch.Tensor, keep_diag: bool = False) -> torch.Tensor:
    """
    A: (d,d) bool or 0/1 adjacency (direct edges)
    R: (d,d) bool reachability (path length >= 1)
    If keep_diag=True, diag may become True iff there is a cycle.
    """
    d = A.shape[0]
    R = (A != 0).to(torch.bool).clone()
    if not keep_diag:
        R.fill_diagonal_(False)

    for k in range(d):
        R = R | (R[:, k].unsqueeze(1) & R[k, :].unsqueeze(0))
        if not keep_diag:
            R.fill_diagonal_(False)
    return R


def redundant_edge_mask_for_dag_bool(A: torch.Tensor) -> torch.Tensor:
    """
    A: (d,d) bool/0-1 adjacency, assume DAG.
    Return mask of redundant edges: i->j is redundant if there exists
    an alternate path i => j of length >= 2.
    """
    A = (A != 0).to(torch.bool).clone()
    A.fill_diagonal_(False)
    d = A.shape[0]

    R = transitive_closure_bool(A, keep_diag=False)

    red = torch.zeros_like(A, dtype=torch.bool)
    for i in range(d):
        ks = torch.nonzero(A[i], as_tuple=False).squeeze(1)
        if ks.numel() == 0:
            continue
        path_exists = R[ks].any(dim=0)
        red[i] = A[i] & path_exists
        red[i, i] = False
    return red


def _reachability_matrix_bool(adj: np.ndarray) -> np.ndarray:
    """
    Exact binary transitive closure for any directed graph (DAG or not).
    reach[i, j] = True iff i can reach j by a path of length >= 1.
    """
    A = np.asarray(adj) != 0
    d = A.shape[0]
    reach = A.copy()
    np.fill_diagonal(reach, False)

    for k in range(d):
        reach |= (reach[:, [k]] & reach[[k], :])

    np.fill_diagonal(reach, False)
    return reach


# =========================================================
# Metrics
# =========================================================
def eval_dag_metrics_whole(
    G_true: Union[nx.DiGraph, ArrayLike],
    G: Union[nx.DiGraph, ArrayLike],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Outputs BOTH:
      (A) Pair-space / unordered-pair metrics (NOTEARS-style, upper triangle pairs i<j)
          - tp/fp/fn/precision/recall/f1: on skeleton pairs
          - reversed: unordered pairs where direction is flipped (counts each pair at most once)
          - shd_structural: fp + fn + reversed   (reverse counts as 1)
      (B) Directed edge-space metrics (all off-diagonal i!=j)
          - tp_dir/fp_dir/fn_dir/tn_dir
          - prec_dir/rec_dir/f1_dir
          - fdr_dir/tpr_dir/fpr_dir
      (C) shd_directed_edgewise = sum_{i!=j} |B_true - B_pred|  (reverse counts as 2)
    """

    def _to_bool_adj(Gin, thr):
        if isinstance(Gin, np.ndarray):
            A = np.array(Gin, dtype=float)
        elif isinstance(Gin, nx.DiGraph):
            A = nx.to_numpy_array(Gin, dtype=float)
        else:
            A = np.array(Gin, dtype=float)
        B = A > thr
        np.fill_diagonal(B, False)
        return B

    B_true = _to_bool_adj(G_true, threshold)
    B_pred = _to_bool_adj(G, threshold)

    d = B_true.shape[0]
    assert B_true.shape == (d, d) and B_pred.shape == (d, d)

    # =========================
    # (A) Pair-space (i<j)
    # =========================
    iu = np.triu_indices(d, k=1)

    true_ij = B_true[iu]
    true_ji = B_true.T[iu]
    pred_ij = B_pred[iu]
    pred_ji = B_pred.T[iu]

    S_true = true_ij | true_ji
    S_pred = pred_ij | pred_ji

    tp = int(np.sum(S_true & S_pred))
    fp = int(np.sum((~S_true) & S_pred))
    fn = int(np.sum(S_true & (~S_pred)))
    pred_size_und = int(np.sum(S_pred))

    reversed_pairs = int(np.sum((true_ij & pred_ji) | (true_ji & pred_ij)))
    shd_structural = fp + fn + reversed_pairs

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)

    # =========================
    # (B) Directed edge-space (i!=j)
    # =========================
    offdiag = ~np.eye(d, dtype=bool)
    T = B_true & offdiag
    P = B_pred & offdiag

    tp_dir = int(np.sum(P & T))
    fp_dir = int(np.sum(P & (~T)))
    fn_dir = int(np.sum((~P) & T))
    tn_dir = int(np.sum((~P) & (~T)))
    pred_size_dir = int(np.sum(P))

    prec_dir = tp_dir / (tp_dir + fp_dir + 1e-12)
    rec_dir = tp_dir / (tp_dir + fn_dir + 1e-12)
    f1_dir = 2.0 * prec_dir * rec_dir / (prec_dir + rec_dir + 1e-12)

    fdr_dir = fp_dir / max(pred_size_dir, 1)
    tpr_dir = tp_dir / max(tp_dir + fn_dir, 1)
    fpr_dir = fp_dir / max(fp_dir + tn_dir, 1)

    # =========================
    # (C) Edge-wise directed SHD
    # =========================
    shd_directed_edgewise = int(np.sum(np.abs(T.astype(int) - P.astype(int))))

    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        pred_size_und=pred_size_und,
        reversed=reversed_pairs,
        shd_structural=shd_structural,
        precision=precision,
        recall=recall,
        f1=f1,

        tp_dir=tp_dir,
        fp_dir=fp_dir,
        fn_dir=fn_dir,
        tn_dir=tn_dir,
        pred_size_dir=pred_size_dir,
        prec_dir=prec_dir,
        rec_dir=rec_dir,
        f1_dir=f1_dir,
        fdr_dir=fdr_dir,
        tpr_dir=tpr_dir,
        fpr_dir=fpr_dir,

        shd_directed_edgewise=shd_directed_edgewise,
    )


def prf_binary(R_hat: torch.Tensor, R_true: torch.Tensor, mask: torch.Tensor = None):
    """
    R_hat, R_true: bool (d,d)
    mask: optional bool (d,d). If None, evaluate all off-diagonal entries.
    """
    Rh = R_hat.to(torch.bool)
    Rt = R_true.to(torch.bool)

    if mask is None:
        mask = torch.ones_like(Rh, dtype=torch.bool)
    else:
        mask = mask.to(torch.bool)

    eye = torch.eye(Rh.shape[0], dtype=torch.bool, device=Rh.device)
    mask = mask & (~eye)

    tp = int(((Rh & Rt) & mask).sum().item())
    fp = int(((Rh & (~Rt)) & mask).sum().item())
    fn = int((((~Rh) & Rt) & mask).sum().item())

    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return tp, fp, fn, prec, rec, f1


def hard_adj_topk_global(A: torch.Tensor, k: int) -> torch.Tensor:
    """Keep top-k edges by |A_ij| (off-diagonal)."""
    d = A.shape[0]
    device = A.device
    offdiag = ~torch.eye(d, dtype=torch.bool, device=device)

    scores = A.abs().masked_fill(~offdiag, 0.0)
    flat = scores.view(-1)

    nnz = int((flat > 0).sum().item())
    if nnz == 0 or k <= 0:
        return torch.zeros_like(A)

    k_eff = min(int(k), nnz)
    _, idx = torch.topk(flat, k=k_eff, largest=True)

    keep = torch.zeros_like(flat, dtype=torch.bool)
    keep[idx] = True

    A_topk = torch.zeros_like(A)
    A_topk.view(-1)[keep] = A.view(-1)[keep]
    A_topk = A_topk.masked_fill(~offdiag, 0.0)
    return A_topk


# =========================================================
# Order supervision utilities
# =========================================================
def aggregate_order_prob(order_O: torch.Tensor, order_M: torch.Tensor):
    """
    order_O: (K,d,d) or (d,d), entries in {0,1} or probabilities
    order_M: (K,d,d) or (d,d), mask in {0,1}
    Returns:
      p_obs: (d,d) in [0,1]
      n_ij: (d,d) counts
    """
    O = order_O.float()
    M = (order_M > 0).float()
    if O.dim() == 2:
        O = O.unsqueeze(0)
    if M.dim() == 2:
        M = M.unsqueeze(0)

    n_ij = M.sum(dim=0)
    p_obs = (O * M).sum(dim=0) / (n_ij + 1e-12)
    p_obs.fill_diagonal_(0.0)
    return p_obs, n_ij


def order_satisfaction(
    R_prior: torch.Tensor,
    p_obs: torch.Tensor,
    n_ij: torch.Tensor,
    pos_thr: float = 0.8,
    neg_thr: float = 0.2,
) -> Dict[str, object]:
    """
    R_prior: bool reachability (d,d)
    p_obs: (d,d) observed probability
    n_ij: (d,d) count
    """
    R = R_prior.to(torch.bool)
    valid = n_ij > 0

    pos_mask = valid & (p_obs >= pos_thr)
    neg_mask = valid & (p_obs <= neg_thr)

    pos_sat = float(R[pos_mask].float().mean().item()) if pos_mask.any() else float("nan")
    neg_sat = float((~R[neg_mask]).float().mean().item()) if neg_mask.any() else float("nan")

    label = (p_obs >= 0.5) & valid
    acc = float((R[valid] == label[valid]).float().mean().item()) if valid.any() else float("nan")

    return {
        "pos_sat@thr": pos_sat,
        "neg_sat@thr": neg_sat,
        "acc@0.5": acc,
        "num_valid": int(valid.sum().item()),
        "num_pos_strong": int(pos_mask.sum().item()),
        "num_neg_strong": int(neg_mask.sum().item()),
        "pos_mask": pos_mask,
        "neg_mask": neg_mask,
    }


def list_top_violations(
    R_prior: torch.Tensor,
    p_obs: torch.Tensor,
    n_ij: torch.Tensor,
    pos_thr: float = 0.8,
    neg_thr: float = 0.2,
    topk: int = 20,
):
    """
    Return:
      viol_pos: strong-positive but NOT reachable
      viol_neg: strong-negative but reachable
    Each item: (i, j, p_obs[i,j], n_ij[i,j])
    """
    R = R_prior.to(torch.bool)
    valid = n_ij > 0
    pos_mask = valid & (p_obs >= pos_thr)
    neg_mask = valid & (p_obs <= neg_thr)

    viol_pos = pos_mask & (~R)
    viol_neg = neg_mask & R

    def _top(mask):
        idx = torch.nonzero(mask, as_tuple=False)
        if idx.numel() == 0:
            return []
        scores = n_ij[idx[:, 0], idx[:, 1]]
        order = torch.argsort(scores, descending=True)
        idx = idx[order][:topk]
        return [(i, j, float(p_obs[i, j].item()), int(n_ij[i, j].item())) for i, j in idx.tolist()]

    return _top(viol_pos), _top(viol_neg)


def sample_node_subset_orderinfo(
    W_true: np.ndarray,
    p_node: float = 0.8,
    include_incomparable: bool = True,
    rng: np.random.Generator | None = None,
    exact_k: bool = False,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """
    Generate order-supervision information for a node subset.

    Rules:
    1) First sample a subset of nodes
    2) For a sampled node pair (i, j):
       - if i ->* j:
           back:
               order_back[j, i] = 0
               back_mask[j, i] = 1
           reach:
               order_reach[i, j] = 1, reach_mask[i, j] = 1
               order_reach[j, i] = 0, reach_mask[j, i] = 1

       - if j ->* i:
           back:
               order_back[i, j] = 0
               back_mask[i, j] = 1
           reach:
               order_reach[j, i] = 1, reach_mask[j, i] = 1
               order_reach[i, j] = 0, reach_mask[i, j] = 1

       - if i and j are mutually unreachable:
           * include_incomparable=True:
               back:
                   order_back[i, j] = 0
                   order_back[j, i] = 0
                   back_mask[i, j] = 1
                   back_mask[j, i] = 1
               reach:
                   nothing written
           * include_incomparable=False:
               nothing written at all

    Returns:
      order_back:   (d, d) torch tensor
      back_mask:    (d, d) torch tensor
      order_reach:  (d, d) torch tensor
      reach_mask:   (d, d) torch tensor
      selected_nodes: (d,) bool ndarray
      selected_idx:   (k,) int ndarray
      reach_true:     (d, d) bool ndarray
      stats:          dict
    """
    if rng is None:
        rng = np.random.default_rng()

    B = (np.asarray(W_true) != 0).astype(np.uint8)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"W_true must be a square matrix, got shape={B.shape}")

    d = B.shape[0]
    reach_true = _reachability_matrix_from_adj(B)

    # sample nodes
    if exact_k:
        k = int(round(float(p_node) * d))
        k = max(0, min(d, k))
        selected_nodes = np.zeros(d, dtype=bool)
        if k > 0:
            selected_idx = np.sort(rng.choice(d, size=k, replace=False)).astype(np.int64)
            selected_nodes[selected_idx] = True
        else:
            selected_idx = np.array([], dtype=np.int64)
    else:
        selected_nodes = (rng.random(d) < float(p_node))
        selected_idx = np.flatnonzero(selected_nodes).astype(np.int64)

    # allocate
    order_back = np.zeros((d, d), dtype=np.float32)
    back_mask = np.zeros((d, d), dtype=np.float32)

    order_reach = np.zeros((d, d), dtype=np.float32)
    reach_mask = np.zeros((d, d), dtype=np.float32)

    num_selected = int(selected_idx.size)

    comparable_pairs = 0
    incomparable_pairs = 0

    if num_selected >= 2:
        # only compute relations within the selected subset
        sub_reach = reach_true[np.ix_(selected_idx, selected_idx)].copy()  # (k, k)

        # comp_ij[a,b] = True means selected_idx[a] ->* selected_idx[b]
        comp_ij = sub_reach.copy()
        comp_ji = sub_reach.T.copy()

        incomparable = ~(comp_ij | comp_ji)

        np.fill_diagonal(comp_ij, False)
        np.fill_diagonal(comp_ji, False)
        np.fill_diagonal(incomparable, False)

        # ---------- back ----------
        # if i ->* j, then j -> i is forbidden
        # so for positions where comp_ij=True, write the back mask at the reversed position
        back_mask_sub = comp_ji.copy()

        if include_incomparable:
            back_mask_sub |= incomparable

        # ---------- reach ----------
        # if i ->* j, then
        #   order_reach[i,j] = 1
        #   order_reach[j,i] = 0
        #   reach_mask is 1 at both positions
        reach_pos_sub = comp_ij.copy()
        reach_mask_sub = (comp_ij | comp_ji)

        # write back into the full matrix
        ridx, cidx = np.ix_(selected_idx, selected_idx)

        back_mask[ridx, cidx] = back_mask_sub.astype(np.float32)

        order_reach_sub = np.zeros((num_selected, num_selected), dtype=np.float32)
        order_reach_sub[reach_pos_sub] = 1.0

        order_reach[ridx, cidx] = order_reach_sub
        reach_mask[ridx, cidx] = reach_mask_sub.astype(np.float32)

        comparable_pairs = int(np.count_nonzero(np.triu(comp_ij | comp_ji, k=1)))
        incomparable_pairs = int(np.count_nonzero(np.triu(incomparable, k=1)))

    np.fill_diagonal(order_back, 0.0)
    np.fill_diagonal(back_mask, 0.0)
    np.fill_diagonal(order_reach, 0.0)
    np.fill_diagonal(reach_mask, 0.0)

    stats = {
        "num_selected": int(selected_nodes.sum()),
        "selected_idx": selected_idx.tolist(),
        "back_supervised_entries": int(back_mask.sum()),
        "reach_supervised_entries": int(reach_mask.sum()),
        "reach_positive_entries": int(order_reach.sum()),
        "comparable_pairs": int(comparable_pairs),
        "incomparable_pairs": int(incomparable_pairs),
        "include_incomparable": bool(include_incomparable),
        "exact_k": bool(exact_k),
        "p_node": float(p_node),
    }

    order_back = torch.as_tensor(order_back, dtype=dtype, device=device)
    back_mask = torch.as_tensor(back_mask, dtype=dtype, device=device)
    order_reach = torch.as_tensor(order_reach, dtype=dtype, device=device)
    reach_mask = torch.as_tensor(reach_mask, dtype=dtype, device=device)

    return (
        order_back,
        back_mask,
        order_reach,
        reach_mask,
        selected_nodes,
        selected_idx,
        reach_true,
        stats,
    )


def predicted_reach_violation_rate(A_abs: np.ndarray, order_M: torch.Tensor, threshold: float) -> float:
    """
    Fraction of supervised forbidden pairs that are still reachable
    in the hard predicted graph.
    """
    mask = order_M.detach().cpu().numpy().astype(bool)
    if mask.sum() == 0:
        return float("nan")

    B_pred = (np.asarray(A_abs) > float(threshold)).astype(np.uint8)
    np.fill_diagonal(B_pred, 0)
    R_pred = _reachability_matrix_bool(B_pred)

    return float(R_pred[mask].mean())


def forbidden_direct_edge_rate(A_abs: np.ndarray, order_M: torch.Tensor, threshold: float) -> float:
    """
    Fraction of supervised forbidden pairs that are still predicted as direct edges.
    """
    mask = order_M.detach().cpu().numpy().astype(bool)
    if mask.sum() == 0:
        return float("nan")

    B_pred = np.asarray(A_abs) > float(threshold)
    np.fill_diagonal(B_pred, False)
    return float(B_pred[mask].mean())

