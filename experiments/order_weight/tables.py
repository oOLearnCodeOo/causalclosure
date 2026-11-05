#!/usr/bin/env python3
"""Refresh standardized nonlinear tables from completed saved training metrics.

No training or full tensor re-evaluation. Each timestamped snapshot is immutable.
Uses only the Python standard library; run with the uncertainty environment.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ('baseline', 'hard', 'hard_soft_0p01', 'hard_soft_0p5')
MEASURES = ('f1', 'shd', 'precision', 'recall', 'predicted_edges')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def workbook(path, sheets):
    """Small standards-based XLSX with numeric cells, filters and frozen headers."""
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    package = 'http://schemas.openxmlformats.org/package/2006/relationships'
    def col(n):
        s = ''
        while n:
            n, r = divmod(n - 1, 26)
            s = chr(65 + r) + s
        return s
    with ZipFile(path, 'w', ZIP_DEFLATED) as z:
        types = ['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
                 '<Default Extension="xml" ContentType="application/xml"/>',
                 '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>']
        links, names = [], []
        for i, (name, rows) in enumerate(sheets.items(), 1):
            if not rows:
                rows = [{'status': 'No completed rows'}]
            grid = [list(rows[0])] + [[r[k] for k in rows[0]] for r in rows]
            xml_rows = []
            for ri, values in enumerate(grid, 1):
                cells = []
                for ci, value in enumerate(values, 1):
                    address = f'{col(ci)}{ri}'
                    if value is None:
                        cells.append(f'<c r="{address}"/>')
                    elif isinstance(value, (int, float)) and not isinstance(value, bool):
                        cells.append(f'<c r="{address}"><v>{value}</v></c>')
                    else:
                        cells.append(f'<c r="{address}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
                xml_rows.append(f'<row r="{ri}">' + ''.join(cells) + '</row>')
            area = f'A1:{col(len(grid[0]))}{len(grid)}'
            xml = (f'<worksheet xmlns="{ns}"><dimension ref="{area}"/>'
                   '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
                   f'<cols><col min="1" max="{len(grid[0])}" width="22" customWidth="1"/></cols>'
                   '<sheetData>' + ''.join(xml_rows) + f'</sheetData><autoFilter ref="{area}"/></worksheet>')
            z.writestr(f'xl/worksheets/sheet{i}.xml', xml)
            types.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
            names.append(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
            links.append(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>')
        z.writestr('[Content_Types].xml', '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + ''.join(types) + '</Types>')
        z.writestr('_rels/.rels', f'<Relationships xmlns="{package}"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr('xl/workbook.xml', f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>' + ''.join(names) + '</sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', f'<Relationships xmlns="{package}">' + ''.join(links) + '</Relationships>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT/'results/order_weight_full/plan.json')
    parser.add_argument('--out-root', type=Path, default=ROOT/'results/order_weight_full/tables')
    args = parser.parse_args()
    now = dt.datetime.now(ZoneInfo('America/Phoenix'))
    cutoff = now.timestamp()
    plan = json.loads(args.plan.read_text())
    paths = {'new': args.plan, 'source': Path(plan['source_plan']), 'pilot': Path(plan['pilot_plan'])}
    plans = {k: json.loads(p.read_text()) for k, p in paths.items()}
    hashes = {str(p): digest(p) for p in paths.values()}
    hashes[str(Path(__file__).resolve())] = digest(__file__)
    plan_hashes = {k: hashes[str(p)] for k, p in paths.items()}
    for p in plans.values():
        for source, expected in p['source_sha256'].items():
            if Path(source).suffix in ('.py', '.sh'):
                assert digest(source) == expected, source
                hashes[source] = expected
    # The original sweep has already undergone tensor and input validation.
    source_report = paths['source'].parent/'analysis/runs.csv'
    source_summary = json.loads(source_report.with_name('summary.json').read_text())
    assert source_summary['complete'] and not source_summary['issues']
    assert source_summary['plan_sha256'] == plan_hashes['source']
    with source_report.open() as f:
        audited = {(r['dataset_id'], r['arm']): r for r in csv.DictReader(f)
                   if r['preprocess'] == 'standardize' and r['variant'] == 'raw'}
    hashes[str(source_report)] = digest(source_report)
    hashes[str(source_report.with_name('summary.json'))] = digest(source_report.with_name('summary.json'))
    jobs = []
    for group in plan['groups']:
        if group['preprocess'] != 'standardize':
            continue
        anchor = plans['source']['tasks'][group['refs']['hard']['index']]
        for condition in CONDITIONS:
            ref = group['refs'][condition]
            task = plans[ref['origin']]['tasks'][ref['index']]
            for key in ('data_sha256', 'cue_sha256', 'stats_sha256', 'reference_initial_hash'):
                assert task[key] == anchor[key], (condition, key)
            differences = {k for k in task['cfg'] if task['cfg'][k] != anchor['cfg'][k]}
            assert differences <= {'mu_order', 'hard_forbid_direct_from_order'}
            assert task['metadata']['preprocess'] == 'standardize'
            expected_weight = 0 if condition in ('baseline', 'hard') else (.01 if condition.endswith('0p01') else .5)
            assert task['cfg']['mu_order'] == expected_weight
            jobs.append((condition, ref['origin'], task))

    def read_job(item):
        condition, origin, task = item
        path = Path(task['out_dir'])/'metrics.json'
        identity = {k: task['metadata'][k] for k in ('dataset_id', 'd', 'er', 'm')}
        identity.update(condition=condition, origin=origin, metrics_path=str(path))
        try:
            if not path.exists() or not path.with_name('result.pt').exists():
                return 'pending', identity
            if path.stat().st_mtime > cutoff or path.with_name('result.pt').stat().st_mtime > cutoff:
                return 'pending', identity
            raw = path.read_bytes()
            saved = json.loads(raw)
            assert saved['cfg'] == task['cfg']
            assert saved['plan_sha256'] == plan_hashes[origin]
            assert saved['initial_hash'] == saved['reference_initial_hash'] == task['reference_initial_hash']
            assert all(saved['metadata'][k] == v for k, v in task['metadata'].items())
            assert saved['metadata']['arm'] == task['arm']
            assert not saved['metadata']['smoke_only']
            stages = [s for s in saved['attempts'] if s['success']]
            assert len(stages) == task['cfg']['T'] == 5
            for i, stage in enumerate(stages):
                assert math.isclose(stage['mu'], task['cfg']['mu_init'] * task['cfg']['mu_factor']**i)
                assert math.isclose(stage['mu_order'], task['cfg']['mu_order'] * task['cfg']['mu_order_factor']**i, abs_tol=1e-15)
            assert path.with_name('result.pt').stat().st_size > 0
            v = saved['metrics']['raw']  # Threshold .3, NOT raw preprocessing.
            assert task['cfg']['w_threshold'] == .3
            tp, fp, fn = (v[k] for k in ('tp', 'fp', 'fn'))
            assert all(isinstance(x, int) and x >= 0 for x in (tp, fp, fn))
            assert v['nnz_pred'] == tp + fp and v['nnz_true'] == tp + fn
            assert v['shd_directed_edgewise'] == fp + fn
            for key, num, denom in [('precision', tp, tp+fp), ('recall', tp, tp+fn), ('f1', 2*tp, 2*tp+fp+fn)]:
                assert math.isclose(v[key], num/denom if denom else 0, abs_tol=1e-12)
            if origin == 'source':
                row = audited[(identity['dataset_id'], task['arm'])]
                for k in ('f1', 'precision', 'recall', 'shd_directed_edgewise', 'tp', 'fp', 'fn'):
                    assert math.isclose(float(row[k]), v[k], abs_tol=1e-12)
            identity.update(mu_order=task['cfg']['mu_order'], f1=v['f1'], shd=v['shd_directed_edgewise'],
                            precision=v['precision'], recall=v['recall'], predicted_edges=v['nnz_pred'],
                            true_edges=v['nnz_true'], tp=tp, fp=fp, fn=fn, is_dag=v['is_dag'],
                            pilot_selected=origin == 'pilot', metrics_sha256=hashlib.sha256(raw).hexdigest())
            return 'complete', identity
        except Exception as exc:
            return 'invalid', dict(identity, error=repr(exc))

    print(f'Reading {len(jobs)} standardized run records at snapshot {now.isoformat()}', flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(read_job, jobs))
    rows = [r for state, r in records if state == 'complete']
    issues = [r for state, r in records if state == 'invalid']
    print('Record states', dict(Counter(state for state, _ in records)), flush=True)
    if issues:
        raise RuntimeError(json.dumps(issues, indent=2))
    by_key = {(r['d'], r['er'], r['m'], r['condition']): r for r in rows}
    assert len(by_key) == len(rows)
    settings = sorted({(t['metadata']['d'], t['metadata']['er']) for _, _, t in jobs})
    coverage, tables, deltas = [], {}, []
    for d, er in settings:
        cover = dict(d=d, er=er)
        for condition in CONDITIONS:
            available = [m for m in range(1, 6) if (d, er, m, condition) in by_key]
            cover[condition+'_n'] = len(available)
            cover[condition+'_replicates'] = ','.join(map(str, available))
        coverage.append(cover)

    def aggregate(d, er, conditions):
        reps = [m for m in range(1, 6) if all((d, er, m, c) in by_key for c in conditions.values())]
        item = dict(d=d, er=er, n=len(reps), replicates=','.join(map(str, reps)),
                    status='complete' if len(reps)==5 else 'partial' if reps else 'pending',
                    includes_selected_pilot=any(by_key[d,er,m,c]['pilot_selected'] for m in reps for c in conditions.values()))
        for label, condition in conditions.items():
            for metric in MEASURES:
                values = [by_key[d,er,m,condition][metric] for m in reps]
                item[f'{label}_{metric}_mean'] = statistics.mean(values) if values else None
                item[f'{label}_{metric}_sd'] = statistics.stdev(values) if len(values)>1 else None
        return item, reps

    def paired(item, reps, reference, candidate):
        delta = {k:item[k] for k in ('d','er','n','replicates','status')}
        delta.update(reference=reference,candidate=candidate)
        for metric in ('f1','shd'):
            values = [by_key[item['d'],item['er'],m,candidate][metric]-by_key[item['d'],item['er'],m,reference][metric] for m in reps]
            item['delta_'+metric] = statistics.mean(values) if values else None
            delta['delta_'+metric+'_mean'] = item['delta_'+metric]
            delta['delta_'+metric+'_sd'] = statistics.stdev(values) if len(values)>1 else None
            delta[metric+'_better'] = sum(v>1e-12 if metric=='f1' else v< -1e-12 for v in values)
            delta[metric+'_worse'] = sum(v< -1e-12 if metric=='f1' else v>1e-12 for v in values)
            delta[metric+'_tied'] = sum(abs(v)<=1e-12 for v in values)
        deltas.append(delta)

    for suffix,weight in [('0p01',.01),('0p5',.5)]:
        focused=[]
        for d,er in settings:
            item,reps=aggregate(d,er,{'baseline':'baseline','hard':'hard','hard_soft':'hard_soft_'+suffix})
            item['mu_order']=weight
            paired(item,reps,'hard','hard_soft_'+suffix)
            focused.append(item)
        tables[suffix]=focused
    weights=[]
    for d,er in settings:
        item,reps=aggregate(d,er,{'hard':'hard','weight_0p01':'hard_soft_0p01','weight_0p5':'hard_soft_0p5'})
        paired(item,reps,'hard_soft_0p5','hard_soft_0p01')
        weights.append(item)

    out=args.out_root/now.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    notes=[
        ('snapshot',now.isoformat()),
        ('focus','Hard+soft 0.01 first, hard+soft 0.5 second; baseline and hard-only controls. Soft-only excluded.'),
        ('data','Standardized Gaussian nonlinear; mu_init=0.3; approximately 50% true-ancestor cues; fixed edge threshold 0.3.'),
        ('arms','Baseline: no cues/mask. Hard-only: reverse direct-edge mask, mu_order=0. Hard+soft: same mask plus Tij=1 and Tji=0 closure supervision.'),
        ('matching','Every d/ER row uses identical completed m across its displayed methods. Direct weight comparison rematches both weights; never subtract unmatched partial means.'),
        ('statistics','Mean and sample SD; n<5 preliminary. Main delta=hard+soft minus hard-only. Weight delta=0.01 minus 0.5. F1 higher, directed edgewise SHD=FP+FN lower are better; reversals count twice.'),
        ('validation','Saved configs, initializations, metric arithmetic and five successful stages checked; source metrics matched to tensor-audited report. New 0.01 tensors not re-evaluated here.'),
        ('pilot','d60/ER5 at 0.01 includes selected pilot m1; not fully independent confirmation.'),
        ('update','/home/sfeng51/.conda/envs/uncertainty/bin/python experiments/order_weight/tables.py'),
    ]
    sheets={}
    for suffix in ('0p01','0p5'):
        for metric in ('f1','shd'):
            keys=('d','er','n','replicates','status','includes_selected_pilot')+tuple(
                f'{label}_{metric}_{stat}' for label in ('baseline','hard','hard_soft') for stat in ('mean','sd'))+('delta_'+metric,)
            sheets[suffix+'_'+metric]=[{k:r[k] for k in keys} for r in tables[suffix]]
        sheets['hard_soft_'+suffix]=tables[suffix]
    sheets.update(weight_comparison=weights,paired_deltas=deltas,coverage=coverage,completed_runs=rows,
                  notes=[{'item':k,'description':v} for k,v in notes])
    for name,values in sheets.items():write_csv(out/(name+'.csv'),values)
    workbook(out/'standardized.xlsx',sheets)

    intro=[f'快照：{now.isoformat()}','',
        '仅标准化 nonlinear。每行在同一 d/ER 内使用相同重复实验 m，显示均值 ± 样本标准差。n<5 为暂定，— 为暂无配对结果。', '',
        '主表 Δ=hard+soft−hard-only；权重对比表 Δ=0.01−0.5。ΔF1>0、ΔSHD<0 表示改善，粗体不代表统计显著。','',
        'μ_init=0.3，约50%真实祖先关系提示，边阈值0.3。Baseline 不加提示；hard 屏蔽反向直接边；soft 监督 Tij=1、Tji=0。','',
        '[Excel](standardized.xlsx) · [0.01](hard_soft_0p01.md) · [0.5](hard_soft_0p5.md) · [两个权重直接对比](weight_comparison.md) · [完成情况](coverage.csv)','']
    foot=['* d60/ER5 的0.01包含用于选参数的 pilot m1，并非完全独立验证。','',
          '核对保存配置、初始化、指标算术和5个成功阶段；source结果与此前完整审核报告核对。本次没有重新计算0.01模型文件指标。','',
          '更新命令（生成新快照，保留旧表）：','','```bash',notes[-1][1],'```','']
    def section(data,title,columns,reference,delta_label):
        lines=['## '+title,'']
        for metric,metric_title,digits in [('f1','F1 ↑',4),('shd','SHD ↓',1)]:
            lines+=['### '+metric_title,'', '| d | ER | n/5 | '+' | '.join(name for _,name in columns)+' | '+delta_label+' |',
                    '|---:|---:|:---:|'+ '---|'*len(columns)+'---:|']
            for r in data:
                cells=[]
                for label,_ in columns:
                    mean,sd=r[f'{label}_{metric}_mean'],r[f'{label}_{metric}_sd']
                    if mean is None:cells.append('—');continue
                    value=f'{mean:.{digits}f}'+(f' ± {sd:.{digits}f}' if sd is not None else ' (单次)')
                    base=r[f'{reference}_{metric}_mean']
                    if label in ('hard_soft','weight_0p01') and (mean>base+1e-12 if metric=='f1' else mean<base-1e-12):value='**'+value+'**'
                    cells.append(value)
                delta=r['delta_'+metric];change=f'{delta:+.{digits}f}' if delta is not None else '—'
                marker='*' if r['includes_selected_pilot'] else ''
                lines.append(f"| {r['d']} | {r['er']}{marker} | {r['n']}/5 | "+' | '.join(cells)+' | '+change+' |')
            lines.append('')
        return lines
    combined=['# 标准化 nonlinear：Hard+Soft 权重比较','']+intro
    for suffix,label in [('0p01','0.01'),('0p5','0.5')]:
        body=section(tables[suffix],'μ_order='+label,[('baseline','Baseline'),('hard','Hard-only'),('hard_soft','Hard+Soft '+label)],'hard','Δ vs hard')
        (out/('hard_soft_'+suffix+'.md')).write_text('\n'.join(['# Hard+Soft μ_order='+label,'']+intro+body+foot),encoding='utf-8')
        combined+=body
    body=section(weights,'Hard+Soft：相同重复实验下 0.01 vs 0.5',[('hard','Hard-only'),('weight_0p01','Hard+Soft 0.01'),('weight_0p5','Hard+Soft 0.5')],'weight_0p5','Δ 0.01−0.5')
    (out/'weight_comparison.md').write_text('\n'.join(['# Hard+Soft：两个权重直接对比','']+intro+body+foot),encoding='utf-8')
    (out/'tables.md').write_text('\n'.join(combined+body+foot),encoding='utf-8')
    summary=dict(focus='hard+soft 0.01 and 0.5 with matched weight comparison',snapshot=now.isoformat(),
        expected_standardized_runs=len(jobs),completed_runs=len(rows),pending_runs=sum(state=='pending' for state,_ in records),issues=issues,
        conditions=dict(Counter(r['condition'] for r in rows)),
        complete_five_settings={s:sum(r['n']==5 for r in t) for s,t in tables.items()},
        partial_settings={s:[{k:r[k] for k in ('d','er','n','replicates')} for r in t if 0<r['n']<5] for s,t in tables.items()},
        all_saved_graphs_dag=all(r['is_dag'] for r in rows),source_sha256=hashes,
        metric_sha256={r['metrics_path']:r['metrics_sha256'] for r in rows},notes=dict(notes))
    for p,expected in hashes.items():assert digest(p)==expected,p
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.out_root/'latest.json').write_text(json.dumps({'snapshot':str(out),'created':now.isoformat()},indent=2)+'\n')
    print('SAVED',out,flush=True)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('source_sha256','metric_sha256','notes')},indent=2),flush=True)


if __name__ == '__main__':
    main()
