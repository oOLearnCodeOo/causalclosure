"""Small-DAG data and candidate diagnostics. All adjacency axes are source,target.
Truth is used to construct controlled initializations ONLY; ER fits receive X only.
"""
from __future__ import annotations
import hashlib
from collections import deque
import numpy as np
import torch


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if torch.is_tensor(a):
            a = a.detach().cpu().numpy()
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def shortest_cycle(a, q, threshold=0.01):
    """Shortest cycle containing q, or None if q is inactive / has no return path."""
    b = np.abs(np.asarray(a)) >= threshold
    u, v = map(int, q)
    if not b[u, v]:
        return None
    b[u, v] = False
    dist = {v: 0}; queue = deque([v])
    while queue:
        i = queue.popleft()
        for j in np.flatnonzero(b[i]):
            j = int(j)
            if j == u:
                return dist[i] + 2
            if j not in dist:
                dist[j] = dist[i] + 1; queue.append(j)
    return None


def topological_order(b):
    b = np.asarray(b, dtype=bool)
    degree = b.sum(0).astype(int); queue = deque(np.flatnonzero(degree == 0))
    order = []
    while queue:
        i = int(queue.popleft()); order.append(i)
        for j in np.flatnonzero(b[i]):
            degree[j] -= 1
            if degree[j] == 0: queue.append(int(j))
    if len(order) != len(b): raise ValueError('Expected an acyclic ground truth')
    return order


def make_graph(d, length, motif, seed, er=2):
    """No global layering. Plant paths only for the controlled mechanism study.

    Background edges live entirely among non-motif nodes. This intentionally
    isolates planted cycles at initialization; it is NOT an ER benchmark.
    """
    r = np.random.default_rng(seed)
    b = np.zeros((d, d), bool); qs = []; paths = []
    if motif == 'er':
        edges = int(er * d)
        if edges < 1 or edges > d*(d-1)//2: raise ValueError('Infeasible ER edge budget')
        i, j = np.triu_indices(d, 1); pick = r.choice(len(i), edges, replace=False)
        b[i[pick], j[pick]] = True; used = d
    else:
        if length < 3: raise ValueError('Cycle length must be >=3')
        if motif == 'single':
            paths = [list(range(length))]; used = length
            qs = [(length-1, 0)]
        elif motif == 'disjoint':
            paths = [list(range(length)), list(range(length, 2*length))]
            used = 2*length; qs = [(length-1, 0), (2*length-1, length)]
        elif motif == 'overlap':
            shared = max(1, (length-1)//2)
            first = list(range(length))
            second = list(range(shared+1)) + list(range(length, 2*length-shared-2)) + [length-1]
            paths = [first, second]; used = 2*length-shared-2; qs = [(length-1, 0)]
        else:
            raise ValueError('Unknown motif')
        if used > d: raise ValueError(f'{motif}, L={length} needs {used} nodes; d={d}')
        for path in paths:
            for i, j in zip(path[:-1], path[1:]): b[i, j] = True
        # A non-isolated random DAG background, with no routes back to the motif.
        i, j = np.triu_indices(d-used, 1)
        if len(i):
            pick = r.choice(len(i), min(len(i), 2*(d-used)), replace=False)
            b[i[pick]+used, j[pick]+used] = True
    topological_order(b)
    perm = r.permutation(d); inv = np.argsort(perm)
    b = b[np.ix_(perm, perm)]
    qs = [(int(inv[i]), int(inv[j])) for i,j in qs]
    paths = [[int(inv[i]) for i in path] for path in paths]
    return b, qs, paths


def make_data(b, family, n, seed, hidden=10, strength=0.7, sigma=0.5):
    """Matched sigmoid teacher, not the legacy MLP100 benchmark.

    Every nonlinear parent's first-layer group norm equals strength. Dense hidden
    directions, nonzero output weights and unequal biases avoid dead units.
    Returns a common teacher state for controlled starts and independent test X.
    """
    d = len(b); r = np.random.default_rng(seed + 10001)
    w = b * strength * r.choice([-1., 1.], b.shape)
    u = r.uniform(0.5, 1.5, (d, hidden)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    w1 = w.T[:, None, :] * u[:, :, None]
    bias = r.uniform(-0.5, 0.5, (d, hidden)); w2 = 4*u
    sigmoid = lambda z: 1/(1+np.exp(-np.clip(z, -60, 60)))
    bias2 = -(sigmoid(bias)*w2).sum(1)
    e = r.normal(0, sigma, (n + max(256, n//2), d)); x = np.zeros_like(e)
    for j in topological_order(b):
        if family == 'linear': f = x @ w[:, j]
        elif family == 'nonlinear': f = (sigmoid(x @ w1[j].T+bias[j])*w2[j]).sum(1)+bias2[j]
        else: raise ValueError('Unknown family')
        x[:, j] = f + e[:, j]
    if not np.isfinite(x).all(): raise ValueError('Non-finite data')
    teacher = dict(w=w, w1=w1, bias=bias, w2=w2, bias2=bias2, directions=u)
    return x[:n].copy(), x[n:].copy(), teacher


def initial_arrays(b, qs, teacher, family, q_strength, off_gate=1e-6, bound=5.):
    a = teacher['w'].copy() if family == 'linear' else np.abs(teacher['w'])
    # Both cycles have the same q by default: no hidden weak-cycle rescaling.
    for q in qs: a[q] = q_strength
    if family == 'linear':
        gate = np.where(a != 0, np.abs(a), off_gate); np.fill_diagonal(gate, 0.5)
        if np.any(gate <= 0) or np.any(gate >= 1): raise ValueError('WG gate must be in (0,1)')
        m = np.arctanh(np.sign(a)/bound)
        z = np.log(gate/(1-gate)); np.fill_diagonal(z, -30)
        return a, dict(M=m, Z=z)
    w1 = teacher['w1'].copy()
    for i,j in qs: w1[j, :, i] = q_strength*teacher['directions'][j]
    return a, dict(w1=w1, bias=teacher['bias'], w2=teacher['w2'], bias2=teacher['bias2'])


def average_precision(b, a):
    mask = ~np.eye(len(b), dtype=bool); y = b[mask].astype(int); s = np.abs(a[mask])
    order = np.argsort(-s, kind='stable'); y=y[order]; s=s[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = np.cumsum(y)[ends]; recall = tp/max(int(y.sum()),1)
    precision = tp/(ends+1)
    return float(np.sum(np.diff(np.r_[0,recall])*precision))


def metrics(b, a, threshold=0.3):
    if not np.isfinite(a).all(): raise ValueError('Non-finite adjacency')
    p = np.abs(a) >= threshold; np.fill_diagonal(p, False)
    tp=int((p & b).sum()); fp=int((p & ~b).sum()); fn=int((~p & b).sum())
    return dict(shd=fp+fn, tp=tp, fp=fp, fn=fn, edges=int(p.sum()),
                f1=float(2*tp/max(2*tp+fp+fn,1)), ap=average_precision(b,a))


def snapshot(b, a, qs, paths, step, threshold, cycle_threshold):
    row = dict(step=int(step), **metrics(b,a,threshold))
    row['q_values'] = [float(abs(a[q])) for q in qs]
    row['q_min_cycle'] = [shortest_cycle(a,q,cycle_threshold) for q in qs]
    path_edges = sorted({(u,v) for path in paths for u,v in zip(path[:-1],path[1:])})
    row['path_retention'] = (float(np.mean([abs(a[e]) >= threshold for e in path_edges]))
                             if path_edges else None)
    row['true_retention'] = float(np.mean(np.abs(a[b]) >= threshold))
    # Per-edge shortest-cycle membership. It is NOT an enumeration/count of cycles.
    h = np.abs(a) >= cycle_threshold; np.fill_diagonal(h,False)
    hist = {}
    for i,j in zip(*np.where(h)):
        k = shortest_cycle(a,(i,j),cycle_threshold)
        if k is not None: hist[str(k)] = hist.get(str(k),0)+1
    row['cyclic_edge_shortest_lengths'] = hist
    return row


def exact_logmatmul(x, y, tau):
    """Stable small-d reference, including zero gradients for absent paths.

    Finite sentinel avoids logsumexp(-inf,...) backward NaNs on empty rows.
    No hidden replacement of the production numerical backend.
    """
    valid = (x > -5e29)[:, :, None] & (y > -5e29)[None, :, :]
    scores = torch.where(valid, (x[:,:,None]+y[None,:,:])/tau, -1e30)
    out = tau*torch.logsumexp(scores, dim=1)
    return torch.where(valid.any(dim=1), out, torch.full_like(out,-1e30))
