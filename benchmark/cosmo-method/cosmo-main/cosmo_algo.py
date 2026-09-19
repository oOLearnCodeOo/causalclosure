from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter
from torch.utils.data import DataLoader, TensorDataset

ArrayLike = Union[np.ndarray, torch.Tensor]


@dataclass
class COSMOConfig:
    # Generic parameters from config/grids/cosmo*.yaml
    threshold: float = 0.3
    force_dag: bool = False
    batch_size: int = 64
    max_epochs: int = 2000
    early_stop: bool = False

    # generic.ConvergenceStop defaults
    convergence_tol: float = 1e-6
    convergence_interval: int = 100

    # COSMO custom parameters.
    # The public YAML exposes search ranges rather than one fixed point.
    # These defaults use representative values near the geometric center.
    learning_rate: float = 3.1622776601683795e-3
    l1_adj_reg: float = 3.1622776601683794e-4
    l2_adj_reg: float = 2.23606797749979e-3
    priority_reg: float = 1.7320508075688772e-3
    hidden_size: Optional[List[int]] = None  # linear: None, nonlinear: [10]
    init_temperature: float = 0.45
    temperature: float = 7.071067811865475e-4
    shift: float = 1e-2
    hard_threshold: bool = False
    anneal: Optional[str] = "cosine"  # cosine / linear / constant / none
    symmetric: bool = False

    # Data / runtime
    normalize: bool = True
    dtype: str = "float64"
    verbose: bool = False
    log_every: int = 100


class LocallyConnected(nn.Module):
    """Pure PyTorch port of the repo's locally connected layer."""

    def __init__(self, num_channels: int, input_features: int, output_features: int, bias: bool = True) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.input_features = int(input_features)
        self.output_features = int(output_features)
        self.weight = Parameter(torch.empty(self.num_channels, self.input_features, self.output_features))
        if bias:
            self.bias = Parameter(torch.empty(self.num_channels, self.output_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.input_features
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x to have shape [B, d, m1], got {tuple(x.shape)}")
        out = torch.einsum("bdm,dmh->bdh", x, self.weight)
        if self.bias is not None:
            out = out + self.bias.unsqueeze(0)
        return out


class AbstractLinearSCM(nn.Module):
    def __init__(self, n_nodes: int) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)

    @property
    def weighted_adj(self) -> torch.Tensor:
        return self.weight

    @property
    def weight(self) -> torch.Tensor:
        raise NotImplementedError

    def reset_parameters(self) -> None:
        self._reset_weight()

    def _reset_weight(self) -> None:
        raise NotImplementedError

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return batch @ self.weight


class PriorityLinearSCM(AbstractLinearSCM):
    """Pure PyTorch port of cosmolib.models.priority_linear_scm.PriorityLinearSCM."""

    def __init__(
        self,
        n_nodes: int,
        temperature: float,
        shift: float,
        hard_threshold: bool,
        symmetric: bool,
        adjacency_var: float = 0.0,
        priority_var: Optional[float] = None,
        monitor: bool = False,
    ) -> None:
        super().__init__(n_nodes=n_nodes)
        if shift <= 0:
            raise ValueError("shift must be strictly positive")

        self.nodes_priority = Parameter(torch.zeros((self.n_nodes, 1)))
        self.priority_var = float(priority_var) if priority_var is not None else float(shift) / math.sqrt(2.0)
        self.temperature = float(temperature)
        self.shift = float(shift)
        self.hard_threshold = bool(hard_threshold)
        self.adj = Parameter(torch.empty((self.n_nodes, self.n_nodes)))
        self.adjacency_var = float(adjacency_var)
        self.symmetric = bool(symmetric)
        self.monitor = bool(monitor)

        self.reset_parameters()

    def _reset_weight(self) -> None:
        nn.init.kaiming_uniform_(self.adj, nonlinearity="linear")
        nn.init.normal_(self.nodes_priority, std=self.priority_var)

    @property
    def orientation(self) -> torch.Tensor:
        dif_mat = self.nodes_priority.T - self.nodes_priority
        orient_mat = torch.sigmoid((dif_mat - self.shift) / self.temperature)
        orient_mat = orient_mat * (1.0 - torch.eye(self.n_nodes, device=orient_mat.device, dtype=orient_mat.dtype))
        if self.hard_threshold:
            hard_orient_mat = (dif_mat > self.shift).to(dtype=orient_mat.dtype)
            orient_mat = orient_mat + (hard_orient_mat - orient_mat).detach()
        return orient_mat

    @property
    def weight(self) -> torch.Tensor:
        if self.symmetric:
            adj = self.adj + self.adj.T
        else:
            adj = self.adj

        if self.monitor:
            self._weight = adj * self.orientation
            self._weight.retain_grad()
            return self._weight
        return adj * self.orientation

    def get_weighted_adjacency_matrix(self) -> torch.Tensor:
        return self.weight


class PriorityNonLinearSCM(PriorityLinearSCM):
    """Pure PyTorch port of cosmolib.models.priority_linear_scm.PriorityNonLinearSCM."""

    def __init__(
        self,
        n_nodes: int,
        hidden_size: List[int],
        temperature: float,
        shift: float,
        hard_threshold: bool,
        symmetric: bool,
        adjacency_var: float = 1e-1,
        priority_var: Optional[float] = None,
        monitor: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__(
            n_nodes=n_nodes,
            temperature=temperature,
            shift=shift,
            hard_threshold=hard_threshold,
            symmetric=symmetric,
            adjacency_var=adjacency_var,
            priority_var=priority_var,
            monitor=monitor,
        )
        self.hidden_size = [int(h) for h in hidden_size] + [1]

        self.adj = Parameter(torch.empty((self.n_nodes, self.n_nodes * self.hidden_size[0])))
        if bias:
            self.bias = Parameter(torch.empty(self.n_nodes * self.hidden_size[0]))
        else:
            self.register_parameter("bias", None)

        self.fully_connected = nn.ModuleList(
            [
                LocallyConnected(self.n_nodes, self.hidden_size[i], self.hidden_size[i + 1], bias=bias)
                for i in range(len(self.hidden_size) - 1)
            ]
        )
        self.init_adj()

    def init_adj(self) -> None:
        nn.init.kaiming_uniform_(self.adj, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.adj)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_batch: torch.Tensor) -> torch.Tensor:
        weight = self.weight.view(self.n_nodes, self.n_nodes * self.hidden_size[0])
        x_batch = F.linear(x_batch, weight.T, self.bias)
        x_batch = x_batch.view(-1, self.n_nodes, self.hidden_size[0])
        for fc in self.fully_connected:
            x_batch = torch.sigmoid(x_batch)
            x_batch = fc(x_batch)
        x_batch = x_batch.squeeze(dim=2)
        return x_batch

    @property
    def weight(self) -> torch.Tensor:
        weight = self.adj.view(self.n_nodes, self.n_nodes, self.hidden_size[0])
        weight = weight * self.orientation.unsqueeze(-1)
        if self.monitor:
            self._weight = weight
            self._weight.retain_grad()
        return weight

    @property
    def weighted_adj(self) -> torch.Tensor:
        return self.weight.sum(dim=2)

    def get_weighted_adjacency_matrix(self) -> torch.Tensor:
        return self.weighted_adj


class COSMOTorch:
    """Pure PyTorch COSMO runner that keeps the repo's math and drops Lightning only."""

    def __init__(self, cfg: COSMOConfig) -> None:
        self.cfg = cfg
        self.model: Optional[Union[PriorityLinearSCM, PriorityNonLinearSCM]] = None
        self.weighted_adj_: Optional[np.ndarray] = None
        self.causal_graph_: Optional[np.ndarray] = None
        self.execution_time_: Optional[float] = None
        self.mean_: Optional[torch.Tensor] = None
        self.history_: List[Dict[str, float]] = []

    @staticmethod
    def _resolve_dtype(dtype_name: str) -> torch.dtype:
        name = str(dtype_name).lower()
        if name in {"float32", "fp32", "torch.float32"}:
            return torch.float32
        return torch.float64

    def _make_dataset(self, X: ArrayLike, device: torch.device) -> torch.Tensor:
        dtype = self._resolve_dtype(self.cfg.dtype)
        if isinstance(X, np.ndarray):
            X_t = torch.tensor(X, dtype=dtype, device=device)
        else:
            X_t = X.detach().to(device=device, dtype=dtype)

        if self.cfg.normalize:
            self.mean_ = X_t.mean(dim=0, keepdim=True)
            X_t = X_t - self.mean_
        else:
            self.mean_ = torch.zeros((1, X_t.shape[1]), device=device, dtype=dtype)
        return X_t

    def _build_model(self, d: int, device: torch.device) -> Union[PriorityLinearSCM, PriorityNonLinearSCM]:
        dtype = self._resolve_dtype(self.cfg.dtype)
        if self.cfg.hidden_size is None:
            model: Union[PriorityLinearSCM, PriorityNonLinearSCM] = PriorityLinearSCM(
                n_nodes=int(d),
                temperature=float(self.cfg.init_temperature),
                shift=float(self.cfg.shift),
                hard_threshold=bool(self.cfg.hard_threshold),
                symmetric=bool(self.cfg.symmetric),
                monitor=False,
            )
        else:
            model = PriorityNonLinearSCM(
                n_nodes=int(d),
                hidden_size=[int(h) for h in self.cfg.hidden_size],
                temperature=float(self.cfg.init_temperature),
                shift=float(self.cfg.shift),
                hard_threshold=bool(self.cfg.hard_threshold),
                symmetric=bool(self.cfg.symmetric),
                monitor=False,
            )
        return model.to(device=device, dtype=dtype)

    def _make_loader(self, X_t: torch.Tensor) -> DataLoader:
        n = int(X_t.shape[0])
        dataset = TensorDataset(X_t)
        batch_size = min(int(self.cfg.batch_size), n) if n > 0 else int(self.cfg.batch_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    def _optimizer(self) -> torch.optim.Optimizer:
        if self.model is None:
            raise RuntimeError("Model has not been built yet")
        return torch.optim.Adam(self.model.parameters(), lr=float(self.cfg.learning_rate))

    def _single_epoch(self, loader: DataLoader, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        if self.model is None:
            raise RuntimeError("Model has not been built yet")

        self.model.train()
        loss_fn = nn.MSELoss()
        mse_sum = 0.0
        full_sum = 0.0
        adj_reg_sum = 0.0
        pri_reg_sum = 0.0
        n_batches = 0

        for (xb,) in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = self.model(xb)
            mse = loss_fn(pred, xb)
            l1_norm = torch.norm(self.model.adj, p=1)
            l2_norm = torch.norm(self.model.adj, p=2)
            adj_reg = float(self.cfg.l1_adj_reg) * l1_norm + float(self.cfg.l2_adj_reg) * l2_norm
            pri_reg = float(self.cfg.priority_reg) * torch.norm(self.model.nodes_priority, p=2)
            full = mse + adj_reg + pri_reg
            full.backward()
            optimizer.step()

            mse_sum += float(mse.item())
            full_sum += float(full.item())
            adj_reg_sum += float(adj_reg.item())
            pri_reg_sum += float(pri_reg.item())
            n_batches += 1

        denom = max(n_batches, 1)
        # The repo's ConvergenceStop watches Train_Step, i.e. the logged training loss.
        return {
            "Train_Step": full_sum / denom,
            "mse": mse_sum / denom,
            "adj_reg": adj_reg_sum / denom,
            "priority_reg": pri_reg_sum / denom,
            "temperature": float(self.model.temperature),
        }

    def _annealed_temperature(self, n_epochs: int, max_epochs: int) -> float:
        anneal = None if self.cfg.anneal is None else str(self.cfg.anneal).lower()
        t0 = float(self.cfg.init_temperature)
        tmin = float(self.cfg.temperature)
        if anneal in {None, "none"}:
            return t0
        if anneal == "cosine":
            return tmin + 0.5 * (t0 - tmin) * (1.0 + np.cos(np.pi * n_epochs / max_epochs))
        if anneal == "linear":
            return tmin + (1.0 - (n_epochs / max_epochs)) * (t0 - tmin)
        if anneal == "constant":
            return t0
        raise ValueError(f"Unknown anneal style: {self.cfg.anneal}")

    def _run_single_fit(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        *,
        repeat: Optional[int] = None,
        update_temperature_at_epoch_end: bool,
    ) -> None:
        if self.model is None:
            raise RuntimeError("Model has not been built yet")

        previous_loss = 1e6
        interval = max(int(self.cfg.convergence_interval), 1)

        for epoch in range(int(self.cfg.max_epochs)):
            hist = self._single_epoch(loader, optimizer)
            record: Dict[str, float] = {"epoch": float(epoch), **hist}
            if repeat is not None:
                record = {"repeat": float(repeat), **record}
            self.history_.append(record)

            if self.cfg.verbose and (epoch % max(int(self.cfg.log_every), 1) == 0):
                prefix = f"[repeat={repeat} epoch={epoch}]" if repeat is not None else f"[epoch={epoch}]"
                print(
                    f"{prefix} Train_Step={hist['Train_Step']:.6e} "
                    f"mse={hist['mse']:.6e} temp={hist['temperature']:.6e}"
                )

            # Mirror generic.ConvergenceStop: only if early_stop, skip epoch 0,
            # check every `interval`, compare current logged loss to previous_loss.
            if bool(self.cfg.early_stop) and (epoch % interval == 0) and epoch != 0:
                current = float(hist["Train_Step"])
                convergence_val = abs((previous_loss - current) / previous_loss)
                previous_loss = current
                if self.cfg.verbose:
                    prefix = f"[repeat={repeat}] " if repeat is not None else ""
                    print(f"{prefix}Convergence={convergence_val:.6e}")
                if convergence_val < float(self.cfg.convergence_tol):
                    if self.cfg.verbose:
                        prefix = f"[repeat={repeat}] " if repeat is not None else ""
                        print(f"{prefix}Stopped at epoch={epoch} by ConvergenceStop")
                    if update_temperature_at_epoch_end:
                        n_epochs = epoch + 1
                        self.model.temperature = float(
                            self._annealed_temperature(n_epochs=n_epochs, max_epochs=int(self.cfg.max_epochs))
                        )
                    break

            if update_temperature_at_epoch_end:
                n_epochs = epoch + 1
                self.model.temperature = float(
                    self._annealed_temperature(n_epochs=n_epochs, max_epochs=int(self.cfg.max_epochs))
                )

    def fit(self, X: ArrayLike, *, device: Optional[torch.device] = None) -> np.ndarray:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        X_t = self._make_dataset(X, device)
        _, d = X_t.shape
        loader = self._make_loader(X_t)
        self.model = self._build_model(int(d), device)

        start = time.process_time()
        anneal = None if self.cfg.anneal is None else str(self.cfg.anneal).lower()

        if anneal in {None, "none"}:
            cur_temp = float(self.cfg.init_temperature)
            rep = 0
            while cur_temp > float(self.cfg.temperature):
                rep += 1
                self.model.temperature = float(cur_temp)
                optimizer = self._optimizer()
                self._run_single_fit(loader, optimizer, repeat=rep, update_temperature_at_epoch_end=False)
                cur_temp = max(float(self.cfg.temperature), cur_temp * 0.5)

            rep += 1
            self.model.temperature = float(self.cfg.temperature)
            optimizer = self._optimizer()
            self._run_single_fit(loader, optimizer, repeat=rep, update_temperature_at_epoch_end=False)
        else:
            self.model.temperature = float(self.cfg.init_temperature)
            optimizer = self._optimizer()
            self._run_single_fit(loader, optimizer, repeat=None, update_temperature_at_epoch_end=True)

        self.execution_time_ = time.process_time() - start
        with torch.no_grad():
            w = self.model.get_weighted_adjacency_matrix().detach().cpu().numpy()
        self.weighted_adj_ = w
        self.causal_graph_ = mask_weights(
            w,
            threshold=float(self.cfg.threshold),
            force_dag=bool(self.cfg.force_dag),
        )
        return self.causal_graph_

    def get_weighted_adjacency_matrix(self) -> np.ndarray:
        if self.weighted_adj_ is None:
            raise RuntimeError("Model has not been fit yet")
        return self.weighted_adj_.copy()

    def get_adjacency_matrix(self) -> np.ndarray:
        if self.causal_graph_ is None:
            raise RuntimeError("Model has not been fit yet")
        return self.causal_graph_.copy()

    def evaluate(self, B_true: np.ndarray) -> Dict[str, float]:
        return count_accuracy(B_true, self.get_adjacency_matrix())

    def get_config_dict(self) -> Dict[str, Any]:
        return asdict(self.cfg)


def is_dag(adj_mat: np.ndarray) -> bool:
    return nx.is_directed_acyclic_graph(nx.DiGraph(adj_mat))


def threshold_till_dag(adj_mat: np.ndarray) -> np.ndarray:
    if is_dag(adj_mat):
        return adj_mat
    adj_mat = np.copy(adj_mat)
    nonzero_indices = np.where(adj_mat != 0)
    weight_indices_ls = list(zip(adj_mat[nonzero_indices], nonzero_indices[0], nonzero_indices[1]))
    sorted_weight_indices_ls = sorted(weight_indices_ls, key=lambda tup: abs(float(tup[0])))
    for _, j, i in sorted_weight_indices_ls:
        if is_dag(adj_mat):
            break
        adj_mat[j, i] = 0.0
    return adj_mat


def mask_weights(
    weights: np.ndarray,
    threshold: float = 0.1,
    relative: bool = False,
    force_dag: bool = False,
) -> np.ndarray:
    weights = np.array(weights, copy=True)
    if relative:
        denom = float(np.max(weights))
        if abs(denom) > 0:
            weights = weights / denom
    weights[np.abs(weights) <= float(threshold)] = 0.0
    if force_dag:
        weights = threshold_till_dag(weights)
    return (np.abs(weights) > 0).astype(int)


@torch.no_grad()
def compute_cov_cond(X: ArrayLike, eps: float = 1e-12) -> float:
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


def count_accuracy(B_true: np.ndarray, B_pred: np.ndarray) -> Dict[str, float]:
    B_true = np.asarray(B_true).astype(int).copy()
    B_pred = np.asarray(B_pred).astype(int).copy()
    if B_true.shape != B_pred.shape:
        raise ValueError(f"Shape mismatch: B_true {B_true.shape} vs B_pred {B_pred.shape}")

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
    precision = float(len(true_pos) / max(pred_size, 1))
    recall = tpr
    f1 = float(0.0 if (precision + recall) == 0 else 2.0 * precision * recall / (precision + recall))

    pred_lower = np.flatnonzero(np.tril(B_pred + B_pred.T))
    cond_lower = np.flatnonzero(np.tril(B_true + B_true.T))
    extra_lower = np.setdiff1d(pred_lower, cond_lower, assume_unique=False)
    missing_lower = np.setdiff1d(cond_lower, pred_lower, assume_unique=False)
    shd = int(len(extra_lower) + len(missing_lower) + len(reverse))

    return {
        "fdr": fdr,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "shd": float(shd),
        "pred_size": float(pred_size),
        "pred_size_und": float(len(pred_lower)),
        "tp": float(len(true_pos)),
        "fp": float(len(false_pos)),
        "fn": float(cond_size - len(true_pos)),
        "reversed": float(len(reverse)),
    }
