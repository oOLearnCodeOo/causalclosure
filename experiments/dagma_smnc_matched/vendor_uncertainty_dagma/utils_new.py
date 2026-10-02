import numpy as np
from typing import Dict, Union
import networkx as nx
from numpy.typing import ArrayLike

# Metrics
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
        B = (A > thr)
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

    # skeleton existence for unordered pair {i,j}
    S_true = true_ij | true_ji
    S_pred = pred_ij | pred_ji

    tp = int(np.sum(S_true & S_pred))
    fp = int(np.sum((~S_true) & S_pred))
    fn = int(np.sum(S_true & (~S_pred)))
    pred_size_und = int(np.sum(S_pred))

    # unordered-pair reversal: true i->j but pred j->i, OR true j->i but pred i->j
    reversed_pairs = int(np.sum((true_ij & pred_ji) | (true_ji & pred_ij)))

    shd_structural = fp + fn + reversed_pairs

    precision = tp / (tp + fp + 1e-12)
    recall    = tp / (tp + fn + 1e-12)
    f1        = 2.0 * precision * recall / (precision + recall + 1e-12)

    # =========================
    # (B) Directed edge-space (i!=j)
    # =========================
    offdiag = ~np.eye(d, dtype=bool)
    T = B_true & offdiag
    P = B_pred & offdiag

    tp_dir = int(np.sum(P & T))
    fp_dir = int(np.sum(P & (~T)))
    fn_dir = int(np.sum((~P) & T))
    tn_dir = int(np.sum((~P) & (~T)))  # only offdiag counted
    pred_size_dir = int(np.sum(P))

    prec_dir = tp_dir / (tp_dir + fp_dir + 1e-12)
    rec_dir  = tp_dir / (tp_dir + fn_dir + 1e-12)
    f1_dir   = 2.0 * prec_dir * rec_dir / (prec_dir + rec_dir + 1e-12)

    # FDR/TPR/FPR on directed edge-space
    fdr_dir = fp_dir / max(pred_size_dir, 1)
    tpr_dir = tp_dir / max(tp_dir + fn_dir, 1)
    fpr_dir = fp_dir / max(fp_dir + tn_dir, 1)

    # =========================
    # (C) Edge-wise directed SHD (reverse counts as 2)
    # =========================
    shd_directed_edgewise = int(np.sum(np.abs(T.astype(int) - P.astype(int))))

    return dict(
        # pair-space (unordered pairs)
        tp=tp,
        fp=fp,
        fn=fn,
        pred_size_und=pred_size_und,
        reversed=reversed_pairs,
        shd_structural=shd_structural,
        precision=precision,
        recall=recall,
        f1=f1,

        # directed edge-space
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

        # reference
        shd_directed_edgewise=shd_directed_edgewise,
    )


### Other utils
import torch
from typing import Tuple, List, Dict


# -----------------------------
# Graph / DAG utilities
# -----------------------------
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
    indeg = B.sum(dim=0).to(torch.int64)  # indegree per node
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
    return (removed.all().item()), topo


def find_cycle_nodes_from_adj(A: torch.Tensor, thresh: float = 0.0) -> List[int]:
    """
    If graph has cycles, return nodes not removed by Kahn (cycle-related / blocked nodes).
    """
    B = _bin_adj(A, thresh=thresh, use_abs=True)
    _, removed = _kahn_remove(B)
    return torch.nonzero(~removed, as_tuple=False).flatten().tolist()


# -----------------------------
# Transitive closure / reachability
# -----------------------------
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

    # Floyd-Warshall boolean closure
    for k in range(d):
        R = R | (R[:, k].unsqueeze(1) & R[k, :].unsqueeze(0))
        if not keep_diag:
            R.fill_diagonal_(False)
    return R


def redundant_edge_mask_for_dag_bool(A: torch.Tensor) -> torch.Tensor:
    """
    A: (d,d) bool/0-1 adjacency, assume DAG.
    Return mask of redundant edges: i->j is redundant if there exists an alternate path i => j of length >= 2.
    """
    A = (A != 0).to(torch.bool).clone()
    A.fill_diagonal_(False)
    d = A.shape[0]

    R = transitive_closure_bool(A, keep_diag=False)  # reachability

    red = torch.zeros_like(A, dtype=torch.bool)
    for i in range(d):
        ks = torch.nonzero(A[i], as_tuple=False).squeeze(1)  # out-neighbors of i
        if ks.numel() == 0:
            continue
        path_exists = R[ks].any(dim=0)  # j reachable from some k
        red[i] = A[i] & path_exists
        red[i, i] = False
    return red


# -----------------------------
# Metrics utilities
# -----------------------------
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
    rec  = tp / (tp + fn + 1e-12)
    f1   = 2 * prec * rec / (prec + rec + 1e-12)
    return tp, fp, fn, prec, rec, f1


# -----------------------------
# Order supervision utilities
# -----------------------------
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

    # hard-label acc: label=1 if p_obs>=0.5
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
    vals, idx = torch.topk(flat, k=k_eff, largest=True)

    keep = torch.zeros_like(flat, dtype=torch.bool)
    keep[idx] = True

    A_topk = torch.zeros_like(A)
    A_topk.view(-1)[keep] = A.view(-1)[keep]
    A_topk = A_topk.masked_fill(~offdiag, 0.0)
    return A_topk

def hard_adj_topk_global_t(A: torch.Tensor, k: int) -> torch.Tensor:
    d = A.shape[0]
    device = A.device
    offdiag = ~torch.eye(d, dtype=torch.bool, device=device)

    scores = A.abs().masked_fill(~offdiag, 0.0)
    flat = scores.reshape(-1)

    nnz = int((flat > 0).sum().item())
    if nnz == 0 or k <= 0:
        return torch.zeros_like(A)

    k_eff = min(int(k), nnz)
    _, idx = torch.topk(flat, k=k_eff, largest=True)

    out = torch.zeros_like(A).reshape(-1)
    A_flat = A.reshape(-1)
    out[idx] = A_flat[idx]
    out = out.reshape_as(A)
    out = out.masked_fill(~offdiag, 0.0)
    return out