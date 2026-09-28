#!/usr/bin/env python3
"""Offline prediction-to-graph diagnostics from completed recovery fits.

May run alongside training: reads success records only and writes a separate
analysis directory. No optimization selection uses graph truth or test samples.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import math
from pathlib import Path
import numpy as np
import torch
from common import (digest, fingerprint, state_hash, json_write, npz_write,
                    load_source, load_data)
from analyze_recovery import write_csv
from run_recovery import folder_for, verify_fit
from diagnostics import (structure_metrics, restore_model, prediction_diagnostics,
                         jacobian_rms, boundary_one_step, predict, fit_score, difference)

HERE = Path(__file__).resolve().parent


def task_key(task):
    return f"d={task['d']}/er={task['er']}/m={task['m']}"


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def evaluation_data(task, xtrain, mode='auto', max_rows=1024, trust_pickle=False, mapping=None):
    """An already trained-on subset is NEVER labeled held-out evaluation data."""
    source = Path(task['dataset_path']); key = 'X'
    label = 'train_diagnostic_NOT_heldout'
    if mapping is not None:
        item = mapping.get(task_key(task))
        if not isinstance(item, dict):
            raise ValueError(f'Missing diagnostic map entry {task_key(task)}')
        if item.get('training_x_sha256') != task['x_sha256']:
            raise ValueError('External diagnostic map training-X identity mismatch')
        source = Path(item['path']).expanduser(); key = item.get('key', 'X')
        if not source.is_absolute():
            raise ValueError('External evaluation path must be absolute')
        if source.resolve() == Path(task['dataset_path']).resolve():
            raise ValueError('External evaluation file must differ from the training file')
        label = 'external_diagnostic_user_supplied'
        obj = (read_npz(source) if source.suffix == '.npz' else
               torch.load(source, map_location='cpu', weights_only=not trust_pickle))
        if key not in obj:
            raise ValueError(f'Evaluation key {key} missing')
        x = torch.as_tensor(obj[key], dtype=torch.float64)
    elif mode == 'train':
        x = xtrain.detach().cpu().clone()
    else:
        obj = torch.load(source, map_location='cpu', weights_only=not trust_pickle)
        if 'X_test' in obj:
            key = 'X_test'; x = torch.as_tensor(obj[key], dtype=torch.float64)
            label = 'embedded_X_test_NOT_used_by_fit'
        elif mode == 'test':
            raise ValueError('No X_test: supply independent data or explicitly use train/auto diagnostics')
        else:
            x = xtrain.detach().cpu().clone()
    if x.ndim != 2 or x.shape[1] != task['d'] or len(x) < 2 or not torch.isfinite(x).all():
        raise ValueError('Invalid evaluation matrix')
    if label != 'train_diagnostic_NOT_heldout' and x.shape == xtrain.shape and torch.equal(x, xtrain.cpu()):
        raise ValueError('Claimed evaluation data exactly equals training X')
    full_hash = state_hash({'X': x}); indices = np.arange(len(x))
    if max_rows and len(x) > max_rows:
        indices = np.sort(np.random.default_rng(task['seed'] + 900009).choice(len(x), max_rows, replace=False))
        x = x[torch.as_tensor(indices)].clone()
    metadata = dict(evaluation_label=label, evaluation_path=str(source.resolve()), evaluation_key=key,
                    evaluation_file_sha256=digest(source), evaluation_full_x_sha256=full_hash,
                    evaluation_x_sha256=state_hash({'X': x}), evaluation_rows=len(x),
                    row_indices_sha256=state_hash({'rows': indices}),
                    row_selection_seed=task['seed'] + 900009)
    return x, indices, metadata


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='Existing recovery_trajectories output')
    p.add_argument('--analysis-out', type=Path, help='Separate output, default OUT/diagnostics_v2')
    p.add_argument('--source-dir', type=Path, default=HERE.parents[1] / 'src')
    p.add_argument('--device', default='cpu'); p.add_argument('--threads', type=int, default=4)
    p.add_argument('--snapshots', choices=['stage_end', 'all', 'final'], default='stage_end')
    p.add_argument('--eval-mode', choices=['auto', 'train', 'test'], default='auto')
    p.add_argument('--diagnostic-map', type=Path, help='JSON keyed d=60/er=4/m=1 with path/key/training_x_sha256')
    p.add_argument('--max-rows', type=int, default=1024, help='Evaluation only; 0 evaluates all available rows')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--edge-ratios', type=float, nargs='*', default=[2., 4., 8.], help='Fixed k=ratio*d, not oracle')
    p.add_argument('--thresholds', type=float, nargs='*', default=[], help='Additional prespecified thresholds')
    p.add_argument('--oracle-topk', action='store_true', help='Additional true-s0 DIAGNOSTIC only')
    p.add_argument('--jacobian', action='store_true', help='Local functional derivatives, not total causal effects')
    p.add_argument('--jacobian-rows', type=int, default=128)
    p.add_argument('--one-step', action='store_true', help='Native first proposal at decomp stage starts')
    p.add_argument('--one-step-stages', type=int, nargs='+', default=[2, 4])
    p.add_argument('--trust-pickle', action='store_true')
    p.add_argument('--resume', action='store_true', help='Reuse diagnostics matching all hashes and options')
    return p


def validate_args(args):
    if min(args.threads, args.batch_size, args.jacobian_rows) < 1 or args.max_rows < 0:
        raise ValueError('Invalid analysis row/batch/thread settings')
    if any(not math.isfinite(v) or v <= 0 for v in args.edge_ratios):
        raise ValueError('Invalid edge ratios')
    if any(not math.isfinite(v) or v < 0 for v in args.thresholds):
        raise ValueError('Invalid thresholds')
    if min(args.one_step_stages) < 1:
        raise ValueError('Invalid one-step stages')


def analyze(args):
    validate_args(args)
    root = args.out.expanduser().resolve()
    dest = (args.analysis_out or root / 'diagnostics_v2').expanduser().resolve()
    if dest == root or dest in root.parents or any(p in dest.parts for p in ('snapshots', 'previous_attempts')):
        raise ValueError('Analysis output must not replace training outputs or snapshots')
    plan = json.loads((root / 'manifest.json').read_text()); protocol = fingerprint(plan)
    mod, cfg_type, base = load_source(args.source_dir, plan['family'])
    if digest(Path(mod.__file__)) != plan['source_sha256']:
        raise ValueError('Source changed since training; use the source recorded in manifest')
    mapping = json.loads(args.diagnostic_map.read_text()) if args.diagnostic_map else None
    options = {k: v for k, v in vars(args).items()
               if k not in ('resume', 'out', 'analysis_out', 'diagnostic_map', 'source_dir')}
    config = dict(schema=2, training_protocol=protocol, options=options, diagnostic_map=mapping,
                  source_sha256=plan['source_sha256'], torch=str(torch.__version__), numpy=np.__version__,
                  analysis_code={p.name: digest(p) for p in
                                 (Path(__file__), HERE / 'diagnostics.py', HERE / 'common.py',
                                  HERE / 'analyze_recovery.py', HERE / 'run_recovery.py')})
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mp = dest / 'analysis_manifest.json'
        if mp.exists():
            if not args.resume or json.loads(mp.read_text()) != config:
                raise ValueError('Existing/different analysis protocol; use --resume or new --analysis-out')
        elif any(p.name != '.lock' for p in dest.iterdir()):
            raise ValueError('Nonempty analysis output without a manifest')
        else:
            json_write(mp, config)
        torch.set_num_threads(args.threads)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        dev = torch.device(args.device)
        if dev.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        gap_rows = []; score_rows = []; step_rows = []; statuses = []
        for task in plan['tasks']:
            xtrain = None
            for variant in plan['variants']:
                folder = folder_for(root, task, variant); metpath = folder / 'metrics.json'
                record = json.loads(metpath.read_text()) if metpath.is_file() else {'status': 'pending'}
                identity = {k: task[k] for k in ('family', 'd', 's0', 'er', 'm', 'seed')}
                identity['variant'] = variant
                statuses.append({**identity, 'training_status': record['status']})
                if record['status'] != 'success':
                    continue
                runid = fingerprint(dict(protocol=protocol, task=task, variant=variant))
                record = verify_fit(folder, runid)
                if xtrain is None:
                    if digest(Path(task['dataset_path'])) != task['dataset_sha256']:
                        raise ValueError('Training file changed since the run')
                    xtrain, truth = load_data(task, args.trust_pickle)
                    if state_hash({'X': xtrain}) != task['x_sha256'] or state_hash({'B': truth}) != task['truth_sha256']:
                        raise ValueError('Training X/truth mismatch')
                    evaluation, indices, evalmeta = evaluation_data(
                        task, xtrain, args.eval_mode, args.max_rows, args.trust_pickle, mapping)
                    print(f"EVAL {task_key(task)} {evalmeta['evaluation_label']} n={len(evaluation)}", flush=True)
                cfg = cfg_type(**record['cfg_used'])
                context = read_npz(folder / 'training_context.npz') if task['family'] == 'linear' else None
                # Fit centers linear X. Evaluation uses TRAINING means, never its own means.
                xx = evaluation - xtrain.mean(0) if task['family'] == 'linear' else evaluation.clone()
                xx = xx.to(dev)
                index = json.loads((folder / 'trace_index.json').read_text())
                attempts = {a['attempt']: a for a in index['attempts']}; selected = []
                for snap in index['snapshots']:
                    if attempts[snap['attempt']]['status'] != 'success':
                        continue
                    wants_step = (args.one_step and variant == 'decomp' and snap['phase'] == 'start'
                                  and snap['stage'] in args.one_step_stages)
                    wants_gap = args.snapshots == 'all' or (args.snapshots == 'stage_end' and snap['phase'] == 'end')
                    if wants_gap or wants_step:
                        selected.append((snap, wants_gap, wants_step))
                if args.snapshots == 'final':
                    last = max(a['stage'] for a in index['attempts'] if a['status'] == 'success')
                    selected.append((dict(file='final.npz', sha256=record['artifacts']['final.npz'],
                        stage=last, attempt=index['attempts'][-1]['attempt'], phase='final',
                        local_updates=record['update_proposals_success']), True, False))
                for snap, wants_gap, wants_step in selected:
                    sid = f"d{task['d']}_er{task['er']}_m{task['m']}_{variant}_{Path(snap['file']).stem}"
                    cache = dest / 'records' / sid; cache.mkdir(parents=True, exist_ok=True)
                    proof = fingerprint(dict(config=config, run_id=runid, snapshot=snap, evaluation=evalmeta))
                    rp = cache / 'result.json'
                    if rp.exists() and args.resume:
                        rr = json.loads(rp.read_text())
                        if rr['proof'] != proof or digest(cache / 'arrays.npz') != rr['arrays_sha256']:
                            raise ValueError('Diagnostic cache changed/corrupt; use new analysis output')
                    else:
                        if digest(folder / snap['file']) != snap['sha256']:
                            raise ValueError('Snapshot changed')
                        arrays = read_npz(folder / snap['file'])
                        model = restore_model(base, cfg, task['family'], arrays, dev, context, plan['initialization_dtype'])
                        meta = {**identity, **evalmeta, 'stage': snap['stage'], 'attempt': snap['attempt'],
                                'phase': snap['phase'], 'local_updates': snap['local_updates'], 'snapshot_file': snap['file']}
                        gaps = []; scores = []; steps = []
                        out_arrays = {'A': arrays['A'], 'evaluation_row_indices': indices}
                        if wants_gap:
                            gaps, masks = prediction_diagnostics(model, cfg, task['family'], arrays, xx, truth,
                                args.edge_ratios, args.oracle_topk, args.batch_size, args.thresholds)
                            out_arrays.update(masks); metrics = structure_metrics(arrays['A'], truth)
                            scores.append({**meta, 'score_type': 'parameter', **metrics,
                                'continuous_mse': gaps[0]['continuous_mse'], 'continuous_fit_score': gaps[0]['continuous_fit_score']})
                            if args.jacobian:
                                jids = np.sort(np.random.default_rng(task['seed'] + 900019).choice(
                                    len(xx), min(len(xx), args.jacobian_rows), replace=False))
                                out_arrays['jacobian_original_row_indices'] = indices[jids]
                                j = jacobian_rms(model, xx[torch.as_tensor(jids, device=dev)],
                                    task['family'], arrays, min(64, args.batch_size))
                                out_arrays['jacobian_rms'] = j
                                scores.append({**meta, 'score_type': 'local_jacobian_rms', 'jacobian_rows': len(jids),
                                    'jacobian_diagonal_rms_mean': float(np.diag(j).mean()), **structure_metrics(j, truth),
                                    'continuous_mse': gaps[0]['continuous_mse'], 'continuous_fit_score': gaps[0]['continuous_fit_score']})
                            gaps = [{**meta, **metrics, **r} for r in gaps]
                        if wants_step:
                            before = structure_metrics(arrays['A'], truth)
                            p0 = predict(model, arrays, task['family'], xx, batch_size=args.batch_size)
                            scale = model._cov_scale_factor if task['family'] == 'linear' else 1.
                            loss0 = fit_score(p0, xx, task['family'], cfg, scale)
                            for intervention in ('decomp', 'unnormalized', 'normalized'):
                                try:
                                    mm, cc, after, info = boundary_one_step(base, cfg_type, task['cfg_reference'],
                                        task['family'], arrays, attempts[snap['attempt']], xtrain, context,
                                        intervention, dev, plan['initialization_dtype'])
                                    p1 = predict(mm, after, task['family'], xx, batch_size=args.batch_size)
                                    loss1 = fit_score(p1, xx, task['family'], cc, scale)
                                    metrics = structure_metrics(after['A'], truth)
                                    delta = np.abs(after['A']) - np.abs(arrays['A'])
                                    offmask = ~np.eye(len(truth), dtype=bool)
                                    row = {**meta, **info, 'source_variant': variant, 'status': 'success',
                                        'fit_score_before': loss0, 'fit_score_after': loss1, 'fit_score_delta': difference(loss1, loss0),
                                        'prediction_step_mse': float(((p1-p0)**2).mean().cpu()),
                                        'true_edge_abs_score_delta_mean': float(delta[truth].mean()) if truth.any() else None,
                                        'false_edge_abs_score_delta_mean': float(delta[~truth & offmask].mean()) if (~truth & offmask).any() else None}
                                    for k, v in metrics.items():
                                        row[k+'_before'] = before[k]; row[k+'_after'] = v; row[k+'_delta'] = difference(v, before[k])
                                    steps.append(row)
                                    for k, v in after.items():
                                        out_arrays['step__'+intervention+'__'+k] = v
                                except RuntimeError as exc:
                                    steps.append({**meta, 'source_variant': variant, 'variant': intervention,
                                                  'status': 'failed_first_proposal', 'error': str(exc)})
                        rr = dict(proof=proof, gaps=gaps, scores=scores, steps=steps)
                        npz_write(cache / 'arrays.npz', out_arrays)
                        rr['arrays_sha256'] = digest(cache / 'arrays.npz'); json_write(rp, rr)
                    gap_rows.extend(rr['gaps']); score_rows.extend(rr['scores']); step_rows.extend(rr['steps'])
                print(f'DIAGNOSED {task_key(task)} {variant}', flush=True)
        write_csv(dest / 'extraction_gap.csv', gap_rows); write_csv(dest / 'fit_structure.csv', score_rows)
        write_csv(dest / 'stage_boundary_one_step.csv', step_rows); write_csv(dest / 'training_status_seen.csv', statuses)
        json_write(dest / 'STATUS.json', dict(training_status_counts={k: sum(s['training_status'] == k for s in statuses)
            for k in sorted({s['training_status'] for s in statuses})}, extraction_rows=len(gap_rows),
            score_rows=len(score_rows), one_step_rows=len(step_rows),
            note='Diagnostics, not additional independent fits. Train diagnostics are NOT held-out results.'))
        return gap_rows, score_rows, step_rows


if __name__ == '__main__':
    analyze(parser().parse_args())
