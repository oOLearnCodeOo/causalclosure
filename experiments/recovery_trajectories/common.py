"""Configuration, inputs and metrics for observation-data recovery, not graph repair."""
from __future__ import annotations
import dataclasses
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import numpy as np
import torch

VARIANTS = ('decomp', 'unnormalized', 'normalized')
CHANGES = {'decomp': {'mu_cycle': 0.0}, 'unnormalized': {'smnc_gamma': 0.0}, 'normalized': {}}
NAMES = {'linear': ('differentiable_order_wg_newv2_debug', 'DagmaWGNewV2Config', 'DagmaTorchLinearWGNewV2'),
         'nonlinear': ('differentiable_nonlinear_newv2', 'DagmaNonlinearNewV2Config', 'DagmaTorchNonlinearWGNewV2')}
GROUP = re.compile(r'd(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result')


def canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def json_write(path: Path, value: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True).encode()).hexdigest()


def state_hash(arrays: dict) -> str:
    h = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        if torch.is_tensor(value): value = value.detach().cpu().numpy()
        a = np.ascontiguousarray(value)
        h.update(str((key, a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def npz_write(path: Path, arrays: dict) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_source(source_dir: Path, family: str):
    stem, cfg_name, cls_name = NAMES[family]
    path = (Path(source_dir) / (stem + '.py')).resolve()
    if not path.is_file(): raise FileNotFoundError(path)
    key = '_recovery_' + family + '_' + digest(path)[:12]
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(spec); sys.modules[key] = mod
        spec.loader.exec_module(mod)
    mod = sys.modules[key]
    return mod, getattr(mod, cfg_name), getattr(mod, cls_name)


def derive_config(reference: dict, family: str, variant: str, cfg_type):
    expected = {f.name for f in dataclasses.fields(cfg_type)}
    if set(reference) != expected:
        raise ValueError(f'cfg_used schema mismatch: missing={sorted(expected-set(reference))}; extra={sorted(set(reference)-expected)}')
    canonical(reference)
    if variant not in VARIANTS: raise ValueError(variant)
    if reference['barrier_on'] != 'A': raise ValueError('Require original barrier_on=A')
    cue_key = 'mu_rel' if family == 'linear' else 'mu_order'
    if float(reference[cue_key]) != 0: raise ValueError('Order/relation supervision is not part of this study')
    if family == 'nonlinear' and reference['order_edge_detach'] is not False:
        raise ValueError('Detached closure has no training gradient')
    if family == 'linear' and reference['cycle_head'] not in ('smnc_final', 'smnc_all'):
        raise ValueError('Select a normalized reference; do not mix raw/final/all heads')
    if float(reference['smnc_gamma']) != 1 or float(reference['mu_cycle']) <= 0:
        raise ValueError('Reference must have gamma=1 and positive mu_cycle')
    ints = ['T', 'warm_iter', 'max_iter', 'cycle_every', 'checkpoint']
    if family == 'nonlinear': ints += ['hidden', 'decoder_depth']
    for name in ints:
        v = reference[name]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1: raise ValueError(f'Invalid {name}')
    for name in ('lr', 'smnc_tau', 'smnc_scale_tau'):
        if float(reference[name]) <= 0: raise ValueError(f'Invalid {name}')
    if not math.isfinite(float(reference['w_threshold'])) or float(reference['w_threshold']) < 0:
        raise ValueError('Invalid output threshold')
    cfg = cfg_type(**{**reference, **CHANGES[variant]})
    used = canonical(dataclasses.asdict(cfg))
    changed = sorted(k for k in reference if canonical(reference[k]) != used[k])
    if set(changed) != set(CHANGES[variant]): raise RuntimeError(f'Unexpected intervention: {changed}')
    return cfg, changed


def cue_free(payload: dict, family: str) -> None:
    if payload.get('used_order', False) is not False or payload.get('order_mode', 'none') != 'none':
        raise ValueError('Reference used actual order cues')
    if payload.get('order_source', 'none') != 'none': raise ValueError('Reference has an order source')
    mode = payload.get('dataset_order_mode', 'none')
    if mode == 'legacy':
        if not (payload.get('used_order') is False and payload.get('order_mode') == 'none'
                and payload.get('order_source') == 'none'):
            raise ValueError('legacy metadata requires explicit proof that no cues were used')
    elif mode != 'none': raise ValueError('Unsupported dataset_order_mode')
    if family == 'nonlinear' and (payload.get('used_order') is not False or payload.get('order_mode') != 'none'):
        raise ValueError('Nonlinear reference must explicitly document no cues')


def discover(root: Path, family: str, dims: list[int], ers: list[int], mids: list[int], cfg_type,
             data_dir: Path | None = None) -> list[dict]:
    root = Path(root).expanduser().resolve()
    if not root.is_dir(): raise FileNotFoundError(f'Reference directory does not exist: {root}')
    tasks = {}
    for path in sorted(root.rglob('metrics.json')):
        g = GROUP.fullmatch(path.parent.parent.name); m = re.fullmatch(r'm=(\d+)', path.parent.name)
        if not g or not m: continue
        d, s0, er, mid = int(g['d']), int(g['s0']), int(g['er']), int(m[1])
        if d not in dims or er not in ers or mid not in mids: continue
        key = (d, er, mid)
        if key in tasks: raise ValueError(f'Duplicate reference {key}; narrow --reference-root to one experiment')
        p = json.loads(path.read_text())
        if tuple(p.get(k) for k in ('d','s0','er','m')) != (d,s0,er,mid) or s0 != d*er:
            raise ValueError(f'Identity/edge-ratio mismatch: {path}')
        if p.get('status', 'success') not in ('success','completed','complete'): raise ValueError(f'Unsuccessful reference: {path}')
        cue_free(p, family); ref = p.get('cfg_used')
        if not isinstance(ref, dict): raise ValueError(f'Missing cfg_used: {path}')
        derive_config(ref, family, 'normalized', cfg_type)
        seed = p.get('seed')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError(f'Invalid training seed: {path}')
        original = Path(p['dataset_path']).expanduser()
        data = (Path(data_dir).expanduser()/original.name) if data_dir else original
        if not data.is_absolute() or not data.is_file(): raise FileNotFoundError(f'Dataset missing: {data}; use --data-dir for a moved dataset')
        raw = p.get('raw', {})
        metrics = {k: raw.get(k) for k in ('shd_directed_edgewise','f1_dir')}
        metrics = {k: (float(v) if isinstance(v,(int,float)) and math.isfinite(v) else None) for k,v in metrics.items()}
        tasks[key] = dict(family=family, d=d, s0=s0, er=er, m=mid, seed=seed,
            dataset_seed=p.get('dataset_seed'), dataset_path=str(data.resolve()),
            original_dataset_path=str(original), reference_path=str(path),
            reference_sha256=digest(path), cfg_reference=canonical(ref), historical_raw=metrics,
            dataset_order_mode=p.get('dataset_order_mode','none'))
    missing = [(d,e,m) for d in dims for e in ers for m in mids if (d,e,m) not in tasks]
    if missing: raise ValueError(f'Missing selected references (nothing will train): {missing}')
    return [tasks[k] for k in sorted(tasks)]


def is_dag(b: np.ndarray) -> bool:
    degree = b.sum(0).astype(int); queue = list(np.flatnonzero(degree == 0)); n = 0
    while queue:
        i = queue.pop(); n += 1
        for j in np.flatnonzero(b[i]):
            degree[j] -= 1
            if degree[j] == 0: queue.append(int(j))
    return n == len(b)


def load_data(task: dict, trust_pickle: bool):
    try: obj = torch.load(task['dataset_path'], map_location='cpu', weights_only=not trust_pickle)
    except Exception as exc: raise RuntimeError('Cannot load .pt; --trust-pickle is only for your own trusted legacy files') from exc
    if not isinstance(obj, dict) or not {'X','W_true'} <= obj.keys(): raise ValueError('Expected X and W_true')
    x = torch.as_tensor(obj['X'], dtype=torch.float64); w = torch.as_tensor(obj['W_true'], dtype=torch.float64)
    d = task['d']
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != d or tuple(w.shape) != (d,d): raise ValueError('Dataset shape mismatch')
    if not bool(torch.isfinite(x).all() & torch.isfinite(w).all()): raise ValueError('Nonfinite dataset')
    b = w.numpy() != 0
    if b.trace() or not is_dag(b) or int(b.sum()) != task['s0']: raise ValueError('Truth must be a DAG matching s0')
    if task.get('dataset_seed') is not None and obj.get('seed') != task['dataset_seed']: raise ValueError('Dataset seed mismatch')
    return x, b  # Never return or pass the dataset's order/reachability tensors.


def evaluate(a: np.ndarray, b: np.ndarray, threshold: float) -> dict:
    a = np.array(a, dtype=float, copy=True); b = np.asarray(b, bool)
    if a.shape != b.shape or not np.isfinite(a).all(): raise ValueError('Invalid adjacency')
    if not math.isfinite(threshold) or threshold < 0: raise ValueError('Invalid threshold')
    np.fill_diagonal(a, 0); scores = np.abs(a)
    pred = (scores >= threshold) & (scores > 0); np.fill_diagonal(pred, False)
    tp = int((pred & b).sum()); fp = int((pred & ~b).sum()); fn = int((~pred & b).sum())
    mask = ~np.eye(len(a),dtype=bool); y = b[mask].astype(int); s = scores[mask]
    order = np.argsort(-s, kind='stable'); y, s = y[order], s[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]),len(s)-1]; t = np.cumsum(y)[ends]
    recall = t/max(int(b.sum()),1); ap = float(np.sum(np.diff(np.r_[0.,recall]) * t/(ends+1)))
    ids = np.flatnonzero(scores.ravel() > 0); ids = ids[np.argsort(-scores.ravel()[ids],kind='stable')[:int(b.sum())]]
    top = np.zeros_like(b); top.ravel()[ids] = True
    ttp = int((top & b).sum()); tfp = int((top & ~b).sum()); tfn = int((~top & b).sum())
    row = dict(shd=fp+fn, f1=2*tp/max(2*tp+fp+fn,1), tp=tp, fp=fp, fn=fn,
               precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1), predicted_edges=int(pred.sum()),
               reversed_fp=int((pred & ~b & b.T).sum()), is_dag=is_dag(pred), ap=ap,
               topk_shd=tfp+tfn, topk_f1=2*ttp/max(2*ttp+tfp+tfn,1))
    for label,m in (('true',b),('false',mask & ~b)):
        v=scores[m]
        for q in (10,50,90): row[f'{label}_score_q{q}'] = float(np.percentile(v,q)) if len(v) else None
    return row
