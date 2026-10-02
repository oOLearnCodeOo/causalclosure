#!/usr/bin/env python3
"""Validate a distributed Gaussian batch against its explicit task grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import numpy as np
import networkx as nx
import torch

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--workers',type=int,default=4); args=p.parse_args()
    torch.set_num_threads(1)
    out=args.out.resolve(); batch=json.loads((out/'batch_manifest.json').read_text())
    jobs=[(d,e,m) for d in batch['dims'] for e in batch['ers'] for m in batch['mids']]
    expected={f'dag_data_d={d}_s0={d*e}_m={m}_without_standardization_gauss_{family}.pt' for d,e,m in jobs for family in ['linear','nonlinear']}
    actual={p.name for family in ['linear','nonlinear'] for p in (out/f'gauss_{family}').glob('*.pt')}
    assert actual==expected,dict(missing=sorted(expected-actual),extra=sorted(actual-expected))
    assert len(list((out/'manifests').glob('*.json')))==len(expected)
    def check(task):
        d,e,m=task; previous=None; rows=[]
        for family in ['linear','nonlinear']:
            record=json.loads((out/'manifests'/f'gauss_{family}_d{d}_er{e}_m{m}.json').read_text())
            path=out/f'gauss_{family}'/f'dag_data_d={d}_s0={d*e}_m={m}_without_standardization_gauss_{family}.pt'
            blob=path.read_bytes(); assert hashlib.sha256(blob).hexdigest()==record['sha256'],str(path)
            j=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
            cfg=j['config']; assert cfg==record['config']; assert cfg['noise_type']=='gauss' and cfg['noise_centered'] and not cfg['standardized']
            assert cfg['noise_scale']==batch['noise_scale'] and cfg['n']==batch['n']
            assert cfg['source_hashes']['run_gaussian_data.py']==batch['generator_sha256']
            assert (j['d'],j['er'],j['m'],j['s0'])==(d,e,m,d*e)
            b=j['W_true'].numpy(); x=j['X'].numpy()
            assert b.shape==(d,d) and x.shape==(batch['n'],d)
            assert np.isfinite(x).all() and j['X'].dtype==torch.float32
            assert np.isin(b,[0,1]).all() and int(np.count_nonzero(b))==d*e and not np.diag(b).any()
            if previous is None:
                previous=b
                assert nx.is_directed_acyclic_graph(nx.DiGraph(b))
                assert np.array_equal(j['W_weighted'].numpy()!=0,b!=0)
            else: assert np.array_equal(previous,b)
            rows.append(dict(d=d,er=e,m=m,family=family,n=x.shape[0],edges=int(b.sum()),bytes=len(blob),sha256=record['sha256'],x_min=float(x.min()),x_max=float(x.max()),file=str(path)))
        return rows
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(check,jobs),1):
            rows.extend(result)
            if i%50==0: print(f'Validated {i}/{len(jobs)} paired DAGs',flush=True)
    with (out/'validation_files.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report=dict(status='complete',verified_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),dags=len(jobs),data_files=len(rows),bytes=sum(r['bytes'] for r in rows),sha256_verified=True,all_dags_acyclic=True,all_edge_counts_exact=True,all_X_finite=True,all_linear_nonlinear_graphs_match=True,all_shapes_match=True)
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
