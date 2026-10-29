from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional, Union

import networkx as nx
import numpy as np
import torch
from torch.utils.data import TensorDataset


def _ensure_wandb_stub() -> None:
    """Provide a no-op wandb module when wandb is not installed.

    The official SDCD code imports wandb at module import time even when
    log_wandb=False. For benchmark runs that do not use wandb, a tiny stub is
    enough and avoids installing the package.
    """
    if "wandb" in sys.modules:
        return
    try:
        import wandb  # noqa: F401
        return
    except Exception:
        pass

    stub = types.ModuleType("wandb")
    stub.run = None

    def _noop(*args, **kwargs):
        return None

    stub.init = _noop
    stub.log = _noop
    stub.finish = _noop
    sys.modules["wandb"] = stub


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _minimal_gumbel_adjacency_module(module_name: str):
    """Create a tiny dag_optim module exposing only GumbelAdjacency.

    This is the only symbol imported by sdcd/models/modules.py. Keeping this
    local avoids dragging in numba/tqdm and other unused code paths.
    """
    if module_name in sys.modules:
        return sys.modules[module_name]

    mod = types.ModuleType(module_name)

    class GumbelAdjacency(torch.nn.Module):
        def __init__(self, num_rows, num_cols=None):
            super().__init__()
            if num_cols is None:
                self.num_vars = (num_rows, num_rows)
            else:
                self.num_vars = (num_rows, num_cols)
            self.log_alpha = torch.nn.Parameter(torch.zeros(self.num_vars))
            self.tau = 1.0
            self.reset_parameters()

        def forward(self, bs):
            shape = tuple([bs] + list(self.log_alpha.size()))
            uniform = torch.distributions.Uniform(0, 1).sample(shape).type_as(self.log_alpha)
            logistic_noise = torch.log(uniform) - torch.log(1 - uniform)
            y_soft = torch.sigmoid((self.log_alpha + logistic_noise) / self.tau)
            y_hard = (y_soft > 0.5).type_as(y_soft)
            return y_hard.detach() - y_soft.detach() + y_soft

        def get_proba(self):
            return torch.sigmoid(self.log_alpha / self.tau)

        def reset_parameters(self):
            torch.nn.init.constant_(self.log_alpha, 5.0)

    mod.GumbelAdjacency = GumbelAdjacency
    sys.modules[module_name] = mod
    return mod


def _load_sdcd_minimal(repo_root: Optional[Union[str, os.PathLike[str]]] = None):
    """Load only the SDCD files needed for running _sdcd.py.

    We intentionally avoid importing the top-level `sdcd` package because its
    __init__ chain imports other models (DAGMA, DCDI, etc.), which in turn pull
    in extra optional dependencies. Here we only wire up the modules required by
    sdcd/models/_sdcd.py.
    """
    alias = "sdcd_min"
    if alias in sys.modules:
        return sys.modules[alias]

    if repo_root is None:
        repo_root = Path(__file__).resolve().parent
    root = Path(repo_root).expanduser().resolve()
    pkg_root = root / "sdcd"
    if not pkg_root.exists():
        raise ImportError(
            f"Could not find the official SDCD source tree under {root}. "
            f"Expected: {pkg_root}"
        )

    _ensure_wandb_stub()

    # Package skeleton.
    package_paths = {
        alias: pkg_root,
        f"{alias}.models": pkg_root / "models",
        f"{alias}.models.base": pkg_root / "models" / "base",
        f"{alias}.utils": pkg_root / "utils",
        f"{alias}.third_party": pkg_root / "third_party",
        f"{alias}.third_party.utils": pkg_root / "third_party" / "utils",
    }
    for name, path in package_paths.items():
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        sys.modules[name] = pkg

    # Only the gumbel utility and GumbelAdjacency are needed by modules.py.
    gumbel_py = pkg_root / "third_party" / "utils" / "gumbel.py"
    if gumbel_py.exists():
        _load_module(f"{alias}.third_party.utils.gumbel", gumbel_py)
    _minimal_gumbel_adjacency_module(f"{alias}.third_party.utils.dag_optim")

    # Load utility submodules, then re-export the names used by _sdcd.py.
    utils_py = pkg_root / "utils" / "utils.py"
    train_utils_py = pkg_root / "utils" / "train_utils.py"
    utils_utils_mod = _load_module(f"{alias}.utils.utils", utils_py)
    train_utils_mod = _load_module(f"{alias}.utils.train_utils", train_utils_py)

    utils_pkg = sys.modules[f"{alias}.utils"]
    for name in [
        "TorchStandardScaler",
        "move_modules_to_device",
        "print_graph_from_weights",
        "set_random_seed_all",
    ]:
        setattr(utils_pkg, name, getattr(utils_utils_mod, name))
    for name in [
        "compute_metrics",
        "train_val_split",
        "create_intervention_dataset",
        "create_intervention_dataset_anndata",
    ]:
        if hasattr(train_utils_mod, name):
            setattr(utils_pkg, name, getattr(train_utils_mod, name))

    # Load the minimal model files required by _sdcd.py.
    _load_module(f"{alias}.models.base._base_model", pkg_root / "models" / "base" / "_base_model.py")
    _load_module(f"{alias}.models.modules", pkg_root / "models" / "modules.py")
    _load_module(f"{alias}.models._sdcd", pkg_root / "models" / "_sdcd.py")

    return sys.modules[alias]


class SDCDObservational:
    """Thin wrapper around the official SDCD implementation for observational-only data.

    The official trainer expects Dataset items shaped as (X, masks, regimes). For purely
    observational data we create:
      - mask_interventions_oh = all ones [n, d]
      - regimes = all zeros [n]
    which means no variables are intervened on.
    """

    def __init__(
        self,
        model_variance_flavor: str = "nn",
        standard_scale: bool = False,
        use_gumbel: bool = False,
        repo_root: Optional[Union[str, os.PathLike[str]]] = None,
    ) -> None:
        _load_sdcd_minimal(repo_root=repo_root)
        repo_sdcd_mod = importlib.import_module("sdcd_min.models._sdcd")
        RepoSDCD = getattr(repo_sdcd_mod, "SDCD")
        self._repo_model = RepoSDCD(
            model_variance_flavor=model_variance_flavor,
            standard_scale=standard_scale,
            use_gumbel=use_gumbel,
        )

    @staticmethod
    def create_observational_dataset(X: Union[np.ndarray, torch.Tensor]) -> TensorDataset:
        if isinstance(X, np.ndarray):
            X_t = torch.tensor(X, dtype=torch.float32)
        else:
            X_t = X.detach().cpu().float()

        n, d = X_t.shape
        mask_interventions_oh = torch.ones((n, d), dtype=torch.long)
        regimes = torch.zeros((n,), dtype=torch.long)
        return TensorDataset(X_t, mask_interventions_oh, regimes)

    def train_observational(
        self,
        X: Union[np.ndarray, torch.Tensor],
        *,
        B_true: Optional[np.ndarray] = None,
        val_fraction: float = 0.2,
        log_wandb: bool = False,
        finetune: bool = False,
        stage1_kwargs: Optional[Dict[str, Any]] = None,
        stage2_kwargs: Optional[Dict[str, Any]] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        train_kwargs: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
        device: Optional[torch.device] = None,
        skip_stage1: bool = False,
        warm_start: bool = False,
        skip_masking: bool = False,
    ) -> None:
        dataset = self.create_observational_dataset(X)
        self._repo_model.train(
            dataset,
            val_dataset=None,
            val_fraction=val_fraction,
            log_wandb=log_wandb,
            finetune=finetune,
            B_true=B_true,
            stage1_kwargs=stage1_kwargs,
            stage2_kwargs=stage2_kwargs,
            model_kwargs=model_kwargs,
            train_kwargs=train_kwargs,
            verbose=verbose,
            device=device,
            skip_stage1=skip_stage1,
            warm_start=warm_start,
            skip_masking=skip_masking,
        )

    def get_adjacency_matrix(self, threshold: Union[bool, float] = True) -> np.ndarray:
        return self._repo_model.get_adjacency_matrix(threshold=threshold)

    @property
    def threshold(self) -> float:
        return float(self._repo_model.threshold)

    @property
    def runtime_seconds(self) -> Optional[float]:
        return getattr(self._repo_model, "_train_runtime_in_sec", None)

    @property
    def mask(self) -> Optional[np.ndarray]:
        return getattr(self._repo_model, "_mask", None)

    @property
    def adj_matrix_raw(self) -> Optional[np.ndarray]:
        return getattr(self._repo_model, "_adj_matrix", None)


@torch.no_grad()
def compute_cov_cond(X: Union[np.ndarray, torch.Tensor], eps: float = 1e-12) -> float:
    if isinstance(X, np.ndarray):
        X_t = torch.tensor(X, dtype=torch.float64)
    else:
        X_t = X.detach().cpu().to(dtype=torch.float64)
    Xc = X_t - X_t.mean(0, keepdim=True)
    n = int(Xc.shape[0])
    cov = (Xc.T @ Xc) / float(max(n, 1))
    s = torch.linalg.svdvals(cov)
    smax = float(s.max().item())
    smin = float(s.min().clamp_min(eps).item())
    return smax / smin


def is_dag(B: np.ndarray) -> bool:
    return nx.is_directed_acyclic_graph(nx.DiGraph(B))


def topk_dag_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    d = scores.shape[0]
    edges = []
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            edges.append((i, j, float(scores[i, j])))
    edges.sort(key=lambda x: -x[2])

    g = nx.DiGraph()
    g.add_nodes_from(range(d))
    chosen = 0
    for i, j, w in edges:
        if chosen >= int(k):
            break
        if nx.has_path(g, j, i):
            continue
        g.add_edge(i, j)
        chosen += 1
    return nx.to_numpy_array(g, dtype=int)


def count_accuracy(B_true: np.ndarray, B_pred: np.ndarray) -> Dict[str, float]:
    """A simple directed-graph accuracy summary in the style commonly used in CD benchmarks."""
    B_true = np.asarray(B_true).astype(int)
    B_pred = np.asarray(B_pred).astype(int)
    if B_true.shape != B_pred.shape:
        raise ValueError(f"Shape mismatch: B_true {B_true.shape} vs B_pred {B_pred.shape}")

    B_true = B_true.copy()
    B_pred = B_pred.copy()
    d = B_true.shape[0]
    np.fill_diagonal(B_true, 0)
    np.fill_diagonal(B_pred, 0)

    pred = np.flatnonzero(B_pred)
    cond = np.flatnonzero(B_true)
    cond_reversed = np.flatnonzero(B_true.T)

    true_pos = np.intersect1d(pred, cond, assume_unique=False)
    false_pos = np.setdiff1d(pred, np.union1d(cond, cond_reversed), assume_unique=False)
    reverse = np.intersect1d(
        np.setdiff1d(pred, cond, assume_unique=False),
        cond_reversed,
        assume_unique=False,
    )

    pred_size = len(pred)
    cond_size = len(cond)
    cond_neg_size = d * (d - 1) - cond_size

    fdr = float((len(reverse) + len(false_pos)) / max(pred_size, 1))
    tpr = float(len(true_pos) / max(cond_size, 1))
    fpr = float((len(reverse) + len(false_pos)) / max(cond_neg_size, 1))

    pred_lower = np.flatnonzero(np.tril(B_pred + B_pred.T))
    cond_lower = np.flatnonzero(np.tril(B_true + B_true.T))
    extra_lower = np.setdiff1d(pred_lower, cond_lower, assume_unique=False)
    missing_lower = np.setdiff1d(cond_lower, pred_lower, assume_unique=False)
    shd = int(len(extra_lower) + len(missing_lower) + len(reverse))

    return {
        "fdr": fdr,
        "tpr": tpr,
        "fpr": fpr,
        "shd": float(shd),
        "pred_size": float(pred_size),
        "tp": float(len(true_pos)),
        "fp": float(len(false_pos)),
        "fn": float(cond_size - len(true_pos)),
        "reversed": float(len(reverse)),
    }
