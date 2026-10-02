#!/usr/bin/env python3
"""Run DAGMA on ER8 with the recorded per-run shared SMNC hyperparameters."""
import argparse
import concurrent.futures
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
SHARED = ['lambda1', 'w_threshold', 'lr', 'warm_iter', 'max_iter', 'T',
          'mu_init', 'mu_factor', 's', 'checkpoint', 'beta_1', 'beta_2']
METRICS = ['f1', 'f1_dir', 'shd_structural', 'shd_directed_edgewise', 'prec_dir', 'rec_dir']

def dump(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(out):
    source = ROOT / 'results/smnc_rep_0807_per_m_lambda'
    rows = []
    for p in sorted(source.glob('*/*er8_result/m=*/metrics.json')):
        j = json.loads(p.read_text())
        assert j['er'] == 8 and j['cfg_used']['tol'] == 1e-6
        assert j['used_order'] is False
        cfg = dict(method='dagma_linear', loss_type='l2', dtype='float64', verbose=False)
        cfg.update({k: j['cfg_used'][k] for k in SHARED})
        rows.append(dict(d=j['d'], s0=j['s0'], er=8, m=j['m'], seed=j['seed'],
                         dataset_path=j['dataset_path'], dataset_sha256=digest(j['dataset_path']),
                         smnc_metrics_path=str(p), smnc_metrics_sha256=digest(p),
                         smnc_cfg=j['cfg_used'], cfg=cfg,
                         smnc_metrics={mode: {k: j[mode][k] for k in METRICS} for mode in ['raw','topk']}))
    rows.sort(key=lambda r: (r['d'], r['m']))
    assert len(rows) == 45
    assert {(r['d'],r['m']) for r in rows} == {(d,m) for d in range(20,101,10) for m in range(1,6)}
    for r in rows:
        r['result_dir'] = str(out / 'noorder' / f"d{r['d']}_s{r['s0']:04d}_er8_result" / f"m={r['m']}")
    code = [ROOT/'benchmark/dagma'/name for name in ['linear.py','utils_new.py','run_gaussian_linear_dagma.py']]
    manifest = dict(smnc_root=str(source), out_dir=str(out), matched_fields=SHARED,
                    matched_internal_default={'tol':1e-6},
                    note='Algorithm-specific SMNC parameters have no DAGMA counterpart. DAGMA preprocessing and raw/topk evaluation are unchanged. Seeds match each SMNC run. No best-run selection.',
                    python=sys.executable, source_hashes={str(p):digest(p) for p in code}, runs=rows)
    path = out/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old != manifest:
            raise ValueError('Existing manifest differs; refusing to mix experiments')
    else:
        dump(path,manifest)
    return manifest

def worker(row):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'benchmark/dagma'))
    import run_gaussian_linear_dagma as runner
    directory=Path(row['result_dir']); directory.mkdir(parents=True,exist_ok=True)
    mp=directory/'metrics.json'; rp=directory/'result.pt'
    try:
        if mp.exists() and rp.exists():
            old=runner.load_json(mp)
            runner.validate_cached_metrics(old,(row['d'],row['s0'],8,row['m']),row['cfg'])
            assert old['seed']==row['seed']
            return dict(d=row['d'],m=row['m'],status='cached')
        with (directory/'run.log').open('w',buffering=1) as log, contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            print(json.dumps(row,indent=2),flush=True)
            base_seed=row['seed']-(1000*row['m']+10*row['d']+row['s0'])
            metrics,result=runner.run_one_dataset(row['d'],row['s0'],8,row['m'],Path(row['dataset_path']),row['cfg'],base_seed)
            metrics['matched_smnc_metrics_path']=row['smnc_metrics_path']
            metrics['matched_smnc_metrics_sha256']=row['smnc_metrics_sha256']
            metrics['dataset_sha256']=row['dataset_sha256']
            torch.save(result,rp.with_suffix('.pt.tmp')); rp.with_suffix('.pt.tmp').replace(rp)
            runner.save_json(mp,metrics)
        return dict(d=row['d'],m=row['m'],status='complete',seconds=metrics['time_sec'])
    except Exception:
        error=traceback.format_exc(); (directory/'error.txt').write_text(error)
        return dict(d=row['d'],m=row['m'],status='failed',error=error)

def summarize(out,manifest):
    import numpy as np
    records=[]; groups={}
    legacy=Path('/scratch/sfeng51/uncertainty_proj/dagma/gaussian_linear_dagma_outdefault/noorder')
    for r in manifest['runs']:
        p=Path(r['result_dir'])/'metrics.json'
        if not p.exists(): continue
        j=json.loads(p.read_text()); assert j['cfg_used']==r['cfg'] and j['seed']==r['seed']
        baseline=list(legacy.glob(f"d{r['d']}_s*_er8_result/result_m={r['m']}_gaussian_linear_noorder.npz"))
        assert len(baseline)==1
        with np.load(baseline[0],allow_pickle=False) as z:
            for mode in ['raw','topk']:
                for metric in METRICS:
                    records.append(dict(d=r['d'],s0=r['s0'],m=r['m'],mode=mode,metric=metric,
                        dagma_matched=j[mode][metric],smnc=r['smnc_metrics'][mode][metric],
                        dagma_outdefault=float(z[f'{mode}_{metric}'])))
        groups.setdefault(r['d'],[]).append(j)
    if not records: return
    with (out/'comparison_per_run.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    aggregates=[]
    for d in [None]+sorted(groups):
        for mode in ['raw','topk']:
            for metric in METRICS:
                rows=[r for r in records if (d is None or r['d']==d) and r['mode']==mode and r['metric']==metric]
                entry=dict(d='all' if d is None else d,mode=mode,metric=metric,n=len(rows))
                for method in ['dagma_matched','smnc','dagma_outdefault']:
                    entry[method]=float(np.mean([r[method] for r in rows]))
                sign=-1 if 'shd' in metric else 1
                diffs=[sign*(r['smnc']-r['dagma_matched']) for r in rows]
                entry.update(smnc_wins=sum(x>1e-9 for x in diffs),ties=sum(abs(x)<=1e-9 for x in diffs),dagma_wins=sum(x< -1e-9 for x in diffs))
                aggregates.append(entry)
    with (out/'comparison_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregates[0])); w.writeheader(); w.writerows(aggregates)
    for d,rows in groups.items():
        summary=dict(d=d,er=8,num_m_found=len(rows),num_m_expected=5,cfg_by_m={r['m']:r['cfg_used'] for r in rows})
        for mode in ['raw','topk']:
            summary[mode+'_mean']={k:float(np.mean([r[mode][k] for r in rows])) for k in METRICS}
        dump(out/'noorder'/f'd{d}_s{d*8:04d}_er8_result'/'summary.json',summary)
    complete=sum(len(v) for v in groups.values())
    lines=[f'# ER8: DAGMA with SMNC shared hyperparameters', '',f'Completed: {complete}/45 runs. All matched runs included; no best-run selection.', '',
           '| Mode | Metric | DAGMA matched | SMNC | DAGMA outdefault | SMNC wins/ties/losses |',
           '|---|---|---:|---:|---:|---|']
    for r in aggregates:
        if r['d']=='all': lines.append(f"| {r['mode']} | {r['metric']} | {r['dagma_matched']:.6f} | {r['smnc']:.6f} | {r['dagma_outdefault']:.6f} | {r['smnc_wins']}/{r['ties']}/{r['dagma_wins']} |")
    lines += ['', 'Shared parameters are transferred per run from the recorded SMNC configuration. Algorithm-specific parameters and algorithm internals differ. Top-k is computed on thresholded DAGMA weights, matching the existing runner. This is a hyperparameter-transfer experiment, not a claim of equally optimal tuning.']
    (out/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out-dir',type=Path,default=ROOT/'results/dagma_linear_er8_smnc_matched_hparams_20260929'); p.add_argument('--workers',type=int,default=8); p.add_argument('--prepare-only',action='store_true'); p.add_argument('--summarize-only',action='store_true'); args=p.parse_args()
    out=args.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    (out/'run.pid').write_text(str(os.getpid())+'\n')
    manifest=prepare(out); print(f"Prepared {len(manifest['runs'])} runs in {out}",flush=True)
    if args.prepare_only: return
    if not args.summarize_only:
        statuses=[]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(worker,r) for r in manifest['runs']]
            for f in concurrent.futures.as_completed(futures):
                status=f.result(); statuses.append(status); dump(out/'status.json',statuses); print(json.dumps(status),flush=True)
        summarize(out,manifest)
        if any(s['status']=='failed' for s in statuses): raise SystemExit(1)
    else: summarize(out,manifest)

if __name__=='__main__':
    main()
