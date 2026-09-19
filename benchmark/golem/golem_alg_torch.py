
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch

TensorLike = Union[np.ndarray, torch.Tensor]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_numpy(x: TensorLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def to_tensor(
    x: TensorLike,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[GOLEM] CUDA is not available. Falling back from {device} to cpu.", flush=True)
        return "cpu"
    return device


def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


class GolemTorch(torch.nn.Module):
    """PyTorch implementation of the uploaded TensorFlow GOLEM objective.

    This mirrors the important math in the original files:
    - X is centered before optimization
    - diagonal(B) = 0
    - likelihood uses linear Gaussian EV / NV forms
    - DAG penalty is trace(expm(B * B)) - d
    - by default the sparsity term follows the uploaded repo literally:
      tf.norm(B, ord=1), i.e. the matrix 1-norm
    """

    def __init__(
        self,
        d: int,
        equal_variances: bool = True,
        B_init: Optional[TensorLike] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.equal_variances = bool(equal_variances)

        if B_init is None:
            B0 = torch.zeros(self.d, self.d, dtype=dtype)
        else:
            B0 = torch.as_tensor(B_init, dtype=dtype).clone().detach()
            if B0.shape != (self.d, self.d):
                raise ValueError(f"B_init shape mismatch: expected {(self.d, self.d)}, got {tuple(B0.shape)}")

        self.B = torch.nn.Parameter(B0)

    def masked_B(self) -> torch.Tensor:
        B = self.B
        return B - torch.diag(torch.diag(B))

    @staticmethod
    def _matrix_one_norm(B: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.abs(B), dim=0).max()

    def objective(
        self,
        X: torch.Tensor,
        lambda_1: float,
        lambda_2: float,
        faithful_repo_l1: bool = True,
        eps: float = 1e-16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.masked_B()
        d = X.shape[1]
        eye = torch.eye(d, device=X.device, dtype=X.dtype)
        residual = X - X @ B
        sign, logabsdet = torch.linalg.slogdet(eye - B)

        if self.equal_variances:
            rss = torch.sum(residual * residual).clamp_min(eps)
            likelihood = 0.5 * d * torch.log(rss) - logabsdet
        else:
            rss_per_node = torch.sum(residual * residual, dim=0).clamp_min(eps)
            likelihood = 0.5 * torch.sum(torch.log(rss_per_node)) - logabsdet

        if faithful_repo_l1:
            l1_penalty = self._matrix_one_norm(B)
        else:
            l1_penalty = torch.sum(torch.abs(B))

        h = torch.trace(torch.matrix_exp(B * B)) - d
        score = likelihood + float(lambda_1) * l1_penalty + float(lambda_2) * h
        return score, likelihood, l1_penalty, h, sign


def golem(
    X: TensorLike,
    lambda_1: float,
    lambda_2: float,
    equal_variances: bool = True,
    num_iter: int = 100000,
    learning_rate: float = 1e-3,
    seed: int = 1,
    checkpoint_iter: Optional[int] = None,
    output_dir: Optional[Union[str, Path]] = None,
    B_init: Optional[TensorLike] = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    faithful_repo_l1: bool = True,
    eps: float = 1e-16,
    verbose: bool = True,
    log_fn: Optional[Callable[[str], None]] = None,
) -> np.ndarray:
    """Train GOLEM and return the un-thresholded weighted adjacency matrix."""
    set_seed(int(seed))
    device = resolve_device(device)

    X_t = to_tensor(X, device=device, dtype=dtype)
    if X_t.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {tuple(X_t.shape)}")
    X_t = X_t - X_t.mean(dim=0, keepdim=True)

    _, d = X_t.shape
    model = GolemTorch(d=d, equal_variances=equal_variances, B_init=B_init, dtype=dtype).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))

    ckpt_dir: Optional[Path] = None
    if output_dir is not None:
        ckpt_dir = ensure_dir(Path(output_dir) / "checkpoints")

    if log_fn is None:
        def log_fn(msg: str) -> None:
            if verbose:
                print(msg, flush=True)

    last_B_est: Optional[np.ndarray] = None

    for i in range(int(num_iter) + 1):
        optimizer.zero_grad(set_to_none=True)
        score, likelihood, l1_penalty, h, sign = model.objective(
            X_t,
            lambda_1=float(lambda_1),
            lambda_2=float(lambda_2),
            faithful_repo_l1=faithful_repo_l1,
            eps=eps,
        )

        if i > 0:
            score.backward()
            optimizer.step()
            with torch.no_grad():
                model.B.fill_diagonal_(0.0)

        last_B_est = model.masked_B().detach().cpu().numpy()

        if checkpoint_iter is not None and i % int(checkpoint_iter) == 0:
            log_fn(
                f"[Iter {i}] score {score.item():.3E}, "
                f"likelihood {likelihood.item():.3E}, "
                f"h {h.item():.3E}, sign {sign.item():.1f}"
            )
            if ckpt_dir is not None:
                np.save(ckpt_dir / f"B_iteration_{i}.npy", last_B_est)

    if last_B_est is None:
        last_B_est = model.masked_B().detach().cpu().numpy()

    return last_B_est


def is_dag(B: np.ndarray) -> bool:
    """Check DAGness from a weighted or binary adjacency matrix."""
    A = (np.asarray(B) != 0).astype(np.int64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Adjacency matrix must be square, got shape {A.shape}")

    A = A.copy()
    np.fill_diagonal(A, 0)
    d = A.shape[0]
    indeg = A.sum(axis=0).astype(np.int64)
    queue = [i for i in range(d) if indeg[i] == 0]
    seen = 0
    head = 0

    while head < len(queue):
        u = queue[head]
        head += 1
        seen += 1
        children = np.nonzero(A[u])[0]
        for v in children:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(int(v))

    return seen == d


def threshold_till_dag(B: np.ndarray) -> Tuple[np.ndarray, float]:
    """Remove smallest-magnitude edges until a DAG is obtained."""
    B = np.asarray(B, dtype=np.float32).copy()
    np.fill_diagonal(B, 0.0)
    if is_dag(B):
        return B, 0.0

    nonzero_indices = np.where(B != 0)
    weight_indices = list(zip(B[nonzero_indices], nonzero_indices[0], nonzero_indices[1]))
    sorted_weight_indices = sorted(weight_indices, key=lambda tup: abs(float(tup[0])))

    dag_thres = 0.0
    for weight, i, j in sorted_weight_indices:
        if is_dag(B):
            break
        B[i, j] = 0.0
        dag_thres = abs(float(weight))

    return B, dag_thres


def postprocess(B: np.ndarray, graph_thres: float = 0.3) -> np.ndarray:
    """Threshold and then remove the smallest edges until DAG."""
    B = np.asarray(B, dtype=np.float32).copy()
    np.fill_diagonal(B, 0.0)
    B[np.abs(B) <= float(graph_thres)] = 0.0
    B, _ = threshold_till_dag(B)
    return B


def count_accuracy(B_bin_true: np.ndarray, B_bin_est: np.ndarray, check_input: bool = False) -> Dict[str, float]:
    """Compute FDR, TPR, FPR, SHD, and predicted edge count.

    This follows the common NOTEARS / GOLEM graph metric implementation.
    """
    B_bin_true = np.asarray(B_bin_true)
    B_bin_est = np.asarray(B_bin_est)

    if check_input:
        if (B_bin_est == -1).any():
            valid = ((B_bin_est == 0) | (B_bin_est == 1) | (B_bin_est == -1)).all()
            if not valid:
                raise ValueError("B_bin_est should take value in {0, 1, -1}.")
            if ((B_bin_est == -1) & (B_bin_est.T == -1)).any():
                raise ValueError("Undirected edge should only appear once.")
        else:
            valid = ((B_bin_est == 0) | (B_bin_est == 1)).all()
            if not valid:
                raise ValueError("B_bin_est should take value in {0, 1}.")
            if not is_dag(B_bin_est):
                raise ValueError("B_bin_est should be a DAG.")

    d = B_bin_true.shape[0]
    pred_und = np.flatnonzero(B_bin_est == -1)
    pred = np.flatnonzero(B_bin_est == 1)
    cond = np.flatnonzero(B_bin_true)
    cond_reversed = np.flatnonzero(B_bin_true.T)
    cond_skeleton = np.concatenate([cond, cond_reversed])

    true_pos = np.intersect1d(pred, cond, assume_unique=True)
    true_pos_und = np.intersect1d(pred_und, cond_skeleton, assume_unique=True)
    true_pos = np.concatenate([true_pos, true_pos_und])

    false_pos = np.setdiff1d(pred, cond_skeleton, assume_unique=True)
    false_pos_und = np.setdiff1d(pred_und, cond_skeleton, assume_unique=True)
    false_pos = np.concatenate([false_pos, false_pos_und])

    extra = np.setdiff1d(pred, cond, assume_unique=True)
    reverse = np.intersect1d(extra, cond_reversed, assume_unique=True)

    pred_size = len(pred) + len(pred_und)
    cond_neg_size = 0.5 * d * (d - 1) - len(cond)
    fdr = float(len(reverse) + len(false_pos)) / max(pred_size, 1)
    tpr = float(len(true_pos)) / max(len(cond), 1)
    fpr = float(len(reverse) + len(false_pos)) / max(cond_neg_size, 1)

    pred_lower = np.flatnonzero(np.tril(B_bin_est + B_bin_est.T))
    cond_lower = np.flatnonzero(np.tril(B_bin_true + B_bin_true.T))
    extra_lower = np.setdiff1d(pred_lower, cond_lower, assume_unique=True)
    missing_lower = np.setdiff1d(cond_lower, pred_lower, assume_unique=True)
    shd = len(extra_lower) + len(missing_lower) + len(reverse)

    return {
        "fdr": float(fdr),
        "tpr": float(tpr),
        "fpr": float(fpr),
        "shd": int(shd),
        "pred_size": int(pred_size),
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def save_json(path: Union[str, Path], payload: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_ready(payload), f, indent=2, ensure_ascii=False)


def save_result_bundle(
    output_dir: Union[str, Path],
    *,
    tag: str,
    dataset_path: Union[str, Path],
    B_est: np.ndarray,
    B_processed: np.ndarray,
    W_true: np.ndarray,
    metrics: Dict[str, Any],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    output_dir = ensure_dir(output_dir)
    np.save(output_dir / f"B_est_{tag}.npy", np.asarray(B_est))
    np.save(output_dir / f"B_processed_{tag}.npy", np.asarray(B_processed))
    np.save(output_dir / "W_true.npy", np.asarray(W_true))
    save_json(
        output_dir / f"metrics_{tag}.json",
        {
            "dataset_path": str(dataset_path),
            "mode": tag,
            **metrics,
        },
    )
    if extra_meta is not None:
        save_json(output_dir / f"run_meta_{tag}.json", extra_meta)


__all__ = [
    "GolemTorch",
    "count_accuracy",
    "ensure_dir",
    "golem",
    "is_dag",
    "postprocess",
    "resolve_device",
    "save_json",
    "save_result_bundle",
    "set_seed",
    "threshold_till_dag",
    "to_numpy",
    "to_tensor",
]
