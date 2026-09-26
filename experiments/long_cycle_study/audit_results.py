#!/usr/bin/env python3
"""Independently verify saved data, initialization, final adjacency and metrics.
No training. Works on one run directory or a parent containing several runs.
"""
import argparse
import csv
import json
from pathlib import Path
import hashlib
import numpy as np
from design import fingerprint, metrics


def file_sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(root):
    runs=[root] if (root/'manifest.json').exists() else sorted(p.parent for p in root.glob('*/manifest.json'))
    rows=[]
    for run in runs:
        protocol=json.loads((run/'manifest.json').read_text())
        for rp in sorted(run.glob('*/*/result.json')):
            result=json.loads(rp.read_text()); dest=rp.parent
            with np.load(dest.parent/'data.npz',allow_pickle=False) as data:
                x=data['X']; b=data['B']
            with np.load(dest/'initial_state.npz',allow_pickle=False) as initial:
                init_sha=fingerprint(*(initial[k] for k in initial.files))
            with np.load(dest/'final.npz',allow_pickle=False) as final:
                a=final['A']; stored_b=final['B']; d=len(b)
                if result['family']=='linear':
                    actual=result['config']['w_bound']*np.tanh(final['M'])/(1+np.exp(-np.clip(final['Z'],-700,700)))
                else:
                    w=final['fc1.weight'].reshape(d,-1,d)
                    mask=final['fc1_pair_mask']
                    actual=np.sqrt(((w*mask.T[:,None,:])**2).sum(1).T+1e-12)*mask
                np.fill_diagonal(actual,0)
            computed=metrics(b,a,protocol['threshold'])
            checks=dict(data_hash=fingerprint(x,b)==result['data_sha'],
                        initial_hash=init_sha==result['init_sha'],
                        final_hash=file_sha(dest/'final.npz')==result['final_sha'],
                        trace_hash=file_sha(dest/'trace.json')==result['trace_sha'],
                        truth_matches=np.array_equal(b,stored_b),
                        adjacency_from_parameters=np.allclose(actual,a,rtol=1e-12,atol=1e-12),
                        metrics_match=computed==result['metrics'])
            rows.append(dict(run=run.name,case=dest.parent.name,variant=dest.name,
                             verified=all(checks.values()),**checks,**computed))
        status=json.loads((run/'status.json').read_text())
        count=sum(r['run']==run.name for r in rows)
        if status['completed_fits']!=count: raise RuntimeError(f'Count mismatch in {run}')
        if count!=status['expected_fits'] or status['failures']:
            raise RuntimeError(f'Run is not fully completed: {run}')
    if not rows: raise RuntimeError('No complete records to audit')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();rows=audit(a.root)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    good=sum(r['verified'] for r in rows);print(f'Verified {good}/{len(rows)} saved fits')
    return 0 if good==len(rows) else 1

if __name__=='__main__': raise SystemExit(main())
