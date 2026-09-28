#!/usr/bin/env python3
"""Offline recovery metrics from original, jointly trained model trajectories.

Truth labels are used HERE, never to choose optimization updates or stop points.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import evaluate, json_write, state_hash, fingerprint
from diagnostics import structure_metrics


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def reconstruct(z,family,cfg):
    if family=='linear':
        gate=1/(1+np.exp(-np.clip(z['Z']/cfg['tau_g'],-700,700)))
        a=cfg['w_bound']*np.tanh(z['M'])*gate
    else:
        d=len(z['A']); w=z['state__fc1.weight'].reshape(d,cfg['hidden'],d)
        mask=z['state__fc1_pair_mask']; w=w*mask.T[:,None,:]
        a=np.sqrt((w*w).sum(axis=1).T+1e-12)*mask
    np.fill_diagonal(a,0)
    return a


def cycle_metrics(a,threshold):
    h=(np.abs(a)>=threshold)&(np.abs(a)>0);np.fill_diagonal(h,False)
    n=len(h); inf=n+1
    distance=np.where(h,1,inf);np.fill_diagonal(distance,0)
    for k in range(n): distance=np.minimum(distance,distance[:,k,None]+distance[None,k,:])
    lengths=distance.T[h]+1; valid=lengths<=n
    mutual=(distance<inf)&(distance.T<inf)
    return dict(edges=int(h.sum()),cyclic_edges=int(valid.sum()),
                shortest2_edges=int((lengths==2).sum()),
                shortest3to7_edges=int(((lengths>=3)&(lengths<=7)&valid).sum()),
                shortest8plus_edges=int(((lengths>=8)&valid).sum()),
                max_scc=int(mutual.sum(axis=1).max()))


def analyze(root,cycle_thresholds=(.01,.1,.3)):
    from run_recovery import folder_for,verify_fit
    root=Path(root);plan=json.loads((root/'manifest.json').read_text())
    final_rows=[]; trace_rows=[]; cycle_rows=[]; statuses=[]; histories=[]; pair_rows=[]; groups={}
    for task in plan['tasks']:
        identity={k:task[k] for k in ('family','d','s0','er','m','seed')}; group={}
        for v in plan['variants']:
            folder=folder_for(root,task,v);mp=folder/'metrics.json'
            r=json.loads(mp.read_text()) if mp.exists() else {'status':'pending'}
            statuses.append({**identity,'variant':v,'status':r['status'],'error':r.get('error')})
            if r['status']!='success':continue
            r=verify_fit(folder,fingerprint(dict(protocol=fingerprint(plan),task=task,variant=v)))
            with np.load(folder/'truth.npz',allow_pickle=False) as f: b=f['B'].astype(bool)
            if state_hash({'B':b})!=task['truth_sha256']:raise ValueError('Truth hash mismatch')
            with np.load(folder/'final.npz',allow_pickle=False) as f: final={k:f[k] for k in f.files}
            if not np.allclose(reconstruct(final,task['family'],r['cfg_used']),final['A'],rtol=1e-10,atol=1e-11):
                raise ValueError(f'Final parameter/adjacency mismatch: {folder}')
            met=evaluate(final['A'],b,r['cfg_used']['w_threshold'])
            if met!=r['metrics']:raise ValueError(f'Final metrics mismatch: {folder}')
            row={**identity,'variant':v,**met,'update_proposals_success':r['update_proposals_success'],
                 'runtime_seconds_including_recording':r['runtime_seconds_including_recording'],
                 **structure_metrics(final['A'],b)}
            final_rows.append(row);group[v]=(r,row)
            if v=='normalized':
                for metric,old_key in (('shd','shd_directed_edgewise'),('f1','f1_dir')):
                    old=task['historical_raw'].get(old_key)
                    histories.append({**identity,'metric':metric,'historical_reference':old,'rerun':met[metric],
                                      'rerun_minus_history':met[metric]-old if old is not None else None,
                                      'label':'historical_configuration_replay_not_a_paired_baseline'})
            index=json.loads((folder/'trace_index.json').read_text());attempts={a['attempt']:a for a in index['attempts']}
            before={};cumulative=0
            for a in index['attempts']:
                before[a['attempt']]=cumulative
                if a['status']=='success':cumulative+=a['update_proposals']
            previous=None
            for snap in index['snapshots']:
                with np.load(folder/snap['file'],allow_pickle=False) as f:z={k:f[k] for k in f.files}
                if not np.allclose(reconstruct(z,task['family'],r['cfg_used']),z['A'],rtol=1e-10,atol=1e-11):
                    raise ValueError(f'Snapshot mismatch: {folder/snap["file"]}')
                if snap is index['snapshots'][0]:
                    keys=('M','Z') if task['family']=='linear' else tuple(k for k in z if k.startswith('state__'))
                    if state_hash({k:z[k] for k in keys})!=r['initial_state_sha256']:
                        raise ValueError(f'Initial-state hash mismatch: {folder}')
                attempt=attempts[snap['attempt']]
                line={**identity,'variant':v,**snap,'attempt_status':attempt['status'],
                      'cumulative_updates':before[snap['attempt']]+snap['local_updates'],
                      'mu':attempt['mu'],'mu_cycle':attempt['mu_cycle'],'s':attempt['s'],
                      **evaluate(z['A'],b,r['cfg_used']['w_threshold']),**structure_metrics(z['A'],b)}
                for name in ('G','Wf'):
                    if name not in z:continue
                    for label,mask in (('true',b),('false',~b & ~np.eye(len(b),dtype=bool))):
                        values=np.abs(z[name][mask]);line[f'{name}_{label}_mean']=float(values.mean()) if len(values) else None
                if attempt['status']=='success':
                    pred=(np.abs(z['A'])>=r['cfg_used']['w_threshold'])&(z['A']!=0);np.fill_diagonal(pred,False)
                    if previous is not None:
                        added=pred & ~previous;removed=previous & ~pred
                        line.update(added_true=int((added&b).sum()),added_false=int((added&~b).sum()),
                                    removed_true=int((removed&b).sum()),removed_false=int((removed&~b).sum()))
                    previous=pred
                    for name,thresholds in (('A',cycle_thresholds),('G',(.1,.5))):
                        for th in thresholds:
                            cycle_rows.append({**identity,'variant':v,'stage':snap['stage'],'attempt':snap['attempt'],
                                'phase':snap['phase'],'local_updates':snap['local_updates'],
                                'cumulative_updates':line['cumulative_updates'],'matrix':name,'threshold':th,
                                **cycle_metrics(z[name],th)})
                trace_rows.append(line)
        if group:
            if len({r['initial_state_sha256'] for r,_ in group.values()})!=1:raise ValueError('Initial states differ')
            for left,right in (('decomp','normalized'),('unnormalized','normalized'),('decomp','unnormalized')):
                if left not in group or right not in group:continue
                a,c=group[left][1],group[right][1]
                pair={**identity,'base':left,'comparison':right,'same_data_and_init':True}
                for key in ('shd','f1','tp','fp','fn','reversed_fp','predicted_edges','ap','topk_f1','skeleton_ap','direction_margin_mean','direction_correct_fraction'):
                    pair.update({f'{key}_base':a[key],f'{key}_comparison':c[key],f'{key}_delta':c[key]-a[key]})
                pair_rows.append(pair)
    write_csv(root/'per_run.csv',final_rows);write_csv(root/'run_status.csv',statuses)
    write_csv(root/'paired.csv',pair_rows);write_csv(root/'historical_reference_check.csv',histories)
    write_csv(root/'trajectory_all_attempts.csv',trace_rows)
    write_csv(root/'trajectory_success.csv',[r for r in trace_rows if r['attempt_status']=='success'])
    write_csv(root/'cycle_diagnostics.csv',cycle_rows)
    summary=[]
    for p in pair_rows:
        key=(p['family'],p['d'],p['er'],p['base'],p['comparison']);groups.setdefault(key,[]).append(p)
    for (family,d,er,base,comparison),rows in groups.items():
        row=dict(family=family,d=d,er=er,base=base,comparison=comparison,n_pairs=len(rows))
        for met in ('shd','f1','fp','fn','ap'):
            vals=np.asarray([r[met+'_delta'] for r in rows]);row[met+'_mean_delta']=float(vals.mean())
            row[met+'_sample_sd_delta']=float(vals.std(ddof=1)) if len(vals)>1 else None
        summary.append(row)
    write_csv(root/'paired_summary.csv',summary)
    count={s:sum(r['status']==s for r in statuses) for s in sorted({r['status'] for r in statuses})}
    json_write(root/'analysis_status.json',dict(verified_fits=len(final_rows),pairs=len(pair_rows),status_counts=count,
                note='A completed fixed/early-stopped fit is not a convergence or accuracy guarantee.'))
    print(f'ANALYZED {len(final_rows)} successful fits; counts={count}',flush=True)
    return final_rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cycle-thresholds',nargs='+',type=float,default=[.01,.1,.3]);args=p.parse_args()
    if any(t<=0 or not np.isfinite(t) for t in args.cycle_thresholds):raise ValueError('Thresholds must be finite and positive')
    analyze(args.out,args.cycle_thresholds)
