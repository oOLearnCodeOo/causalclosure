#!/usr/bin/env python3
"""Generate ER DAGs and linear/nonlinear SEM data with zero-mean Gaussian noise.

This is a new reproducible protocol, not the unidentified historical batch script.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

HERE = Path(__file__).resolve().parent
VERSION = 'gaussian_sem_v1'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_exclusive(path, writer):
    """Publish a complete file without overwriting an existing destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        writer(name)
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def stream_seed(base, d, er, m, stream):
    text = f'{VERSION}:{base}:{d}:{er}:{m}:{stream}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big') % (2**63)


def make_task(task):
    import igraph as ig
    import networkx as nx
    import numpy as np
    import torch
    from simulate_data_v2 import (simulate_dag, simulate_parameter,
                                  simulate_linear_sem, simulate_nonlinear_sem,
                                  build_dataset_pairwise)
    torch.set_num_threads(task['threads'])
    d, er, m = task['d'], task['er'], task['m']
    s0 = d * er
    out = Path(task['out'])
    seeds = {name: stream_seed(task['base_seed'], d, er, m, name)
             for name in ['graph', 'igraph', 'weights', 'linear_noise', 'nonlinear_sem', 'cues']}
    common = dict(generator=VERSION, d=d, s0=s0, er=er, m=m, n=task['n'],
                  base_seed=task['base_seed'], noise_scale=task['noise_scale'],
                  noise_type='gauss', noise_centered=True, standardized=False,
                  graph_type='ER', sample_num=task['sample_num'],
                  weight_ranges=[[-1.5, -0.5], [0.5, 1.5]], seeds=seeds,
                  source_hashes=task['source_hashes'], versions=task['versions'])
    pending = []
    records = []
    for family in task['families']:
        cfg = dict(common, family=family,
                   sem_type='linear' if family=='linear' else task['nonlinear_sem'])
        path = out / f'gauss_{family}' / f'dag_data_d={d}_s0={s0}_m={m}_without_standardization_gauss_{family}.pt'
        record_path = out / 'manifests' / f'gauss_{family}_d{d}_er{er}_m{m}.json'
        if path.exists() or record_path.exists():
            if not task['skip_existing']:
                raise FileExistsError(f'{path}: use --skip-existing to verify and reuse')
            if not path.is_file() or not record_path.is_file():
                raise ValueError(f'Incomplete existing data/manifest pair: {path}')
            record = json.loads(record_path.read_text())
            if record['config'] != cfg or record['sha256'] != sha256(path):
                raise ValueError(f'Existing data has different configuration or checksum: {path}')
            records.append(dict(path=str(path), status='verified_existing'))
        else:
            pending.append((family, cfg, path, record_path))
    if not pending:
        return records

    # Explicitly seed igraph as well as NumPy; task order and worker count do not set the RNG.
    ig.set_random_number_generator(random.Random(seeds['igraph']))
    b = simulate_dag(d, s0, 'ER', np.random.default_rng(seeds['graph']))
    if int(np.count_nonzero(b)) != s0 or not nx.is_directed_acyclic_graph(nx.DiGraph(b)):
        raise ValueError('Generated graph does not have the requested DAG/edge count')
    cues = {}
    if task['sample_num']:
        g, mask = build_dataset_pairwise(nx.DiGraph(b), task['sample_num'],
                                        rng=np.random.default_rng(seeds['cues']))
        cues = dict(G_obs=g.cpu(), Mask=mask.cpu())
    for family, cfg, path, record_path in pending:
        extra = {}
        if family == 'linear':
            w = simulate_parameter(b, rng=np.random.default_rng(seeds['weights']),
                                   w_ranges=((-1.5,-0.5),(0.5,1.5)))
            x = simulate_linear_sem(w, task['n'], sem_type='gauss',
                                    noise_scale=task['noise_scale'],
                                    rng=np.random.default_rng(seeds['linear_noise']))
            extra['W_weighted'] = torch.from_numpy(w.astype(np.float32))
        else:
            x = simulate_nonlinear_sem(b, task['n'], sem_type=task['nonlinear_sem'],
                                      noise_type='gauss', noise_scale=task['noise_scale'],
                                      rng=np.random.default_rng(seeds['nonlinear_sem']))
        x = x.astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite observations: d={d}, er={er}, m={m}, {family}')
        data = dict(W_true=torch.from_numpy(b.astype(np.float32)), X=torch.from_numpy(x),
                    d=d, s0=s0, er=er, m=m, seed=seeds['graph'], config=cfg, **cues, **extra)
        save_exclusive(path, lambda tmp: torch.save(data, tmp))
        record = dict(config=cfg, file=str(path), sha256=sha256(path), bytes=path.stat().st_size)
        save_exclusive(record_path, lambda tmp: Path(tmp).write_text(json.dumps(record,indent=2)+'\n'))
        records.append(dict(path=str(path), status='generated'))
    return records


def parser(fixed_family=None):
    p = argparse.ArgumentParser(description=__doc__)
    if fixed_family is None:
        p.add_argument('--family', choices=['linear','nonlinear','both'], default='both')
    else:
        p.set_defaults(family=fixed_family)
    p.add_argument('--out', type=Path, required=True, help='New batch root; never overwrite historical files')
    p.add_argument('--dims', nargs='+', type=int, default=[10,15,20,30,40,50,60,70,80,90,100])
    p.add_argument('--ers', nargs='+', type=int, default=[2,4,5,6,7,8])
    p.add_argument('--mids', nargs='+', type=int, default=[1,2,3,4,5])
    p.add_argument('--n', type=int, default=10000)
    p.add_argument('--noise-scale', type=float, default=0.2, help='Standard deviation of zero-mean Gaussian noise')
    p.add_argument('--base-seed', type=int, default=0)
    p.add_argument('--nonlinear-sem', choices=['mlp','mim'], default='mlp')
    p.add_argument('--sample-num', type=int, default=0, help='0 omits optional G_obs/Mask; 1000 saves legacy-style cues')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--skip-existing', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--task-file', type=Path, help='JSON list of {d, er, m} tasks selected from the requested grid')
    return p


def main(argv=None, fixed_family=None):
    args = parser(fixed_family).parse_args(argv)
    if args.n<1 or args.workers<1 or args.threads<1 or args.sample_num<0 or args.noise_scale<=0 or not __import__('math').isfinite(args.noise_scale) or args.base_seed<0:
        raise ValueError('Invalid n/workers/threads/sample-num/noise-scale/base-seed')
    for key in ['dims','ers','mids']:
        seq=getattr(args,key)
        if min(seq)<1 or len(seq)!=len(set(seq)):
            raise ValueError(f'{key} must contain unique positive integers')
    for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
        os.environ[name]=str(args.threads)
    import igraph as ig
    import networkx as nx
    import numpy as np
    import torch
    versions=dict(numpy=np.__version__,torch=str(torch.__version__),igraph=ig.__version__,networkx=nx.__version__)
    hashes={p.name:sha256(p) for p in [Path(__file__).resolve(),HERE/'simulate_data_v2.py']}
    families=['linear','nonlinear'] if args.family=='both' else [args.family]
    tasks=[]
    for d in args.dims:
        for er in args.ers:
            if d*er>d*(d-1)//2:
                print(f'SKIP impossible DAG: d={d}, er={er}, edges={d*er}',flush=True)
                continue
            for m in args.mids:
                tasks.append(dict(d=d,er=er,m=m,n=args.n,base_seed=args.base_seed,
                                  noise_scale=args.noise_scale,sample_num=args.sample_num,
                                  nonlinear_sem=args.nonlinear_sem,families=families,
                                  threads=args.threads,skip_existing=args.skip_existing,
                                  out=str(args.out.resolve()),source_hashes=hashes,versions=versions))
    if args.task_file:
        selected=json.loads(args.task_file.read_text())
        keys=[(r['d'],r['er'],r['m']) for r in selected]
        available={(r['d'],r['er'],r['m']) for r in tasks}
        if len(set(keys))!=len(keys) or not set(keys)<=available:
            raise ValueError('Task file has duplicates or tasks outside the requested grid')
        by_key={(r['d'],r['er'],r['m']):r for r in tasks}
        tasks=[by_key[key] for key in keys]
    if not tasks:
        raise ValueError('No feasible DAGs in requested selection')
    print(f'{len(tasks)} DAGs; {len(tasks)*len(families)} datasets; output={args.out.resolve()}',flush=True)
    if args.dry_run:
        print('DRY RUN: no files created. New protocol, not exact historical reproduction.',flush=True)
        return
    if args.workers==1:
        for task in tasks:
            print(json.dumps(make_task(task)),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(make_task,tasks):
                print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
