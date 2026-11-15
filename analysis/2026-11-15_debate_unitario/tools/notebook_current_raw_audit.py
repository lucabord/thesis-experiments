"""Read-only validation of archived runs; write an independent audit report."""
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'thesis-experiments/experiments'
DEST = Path(os.environ.get('THESIS_ANALYSIS_OUTPUT_DIR', str(ROOT / 'statistical_analysis_2026-11-15_debate_unitario'))) / 'raw_audit'
DEST.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'ap4fed-surrogate/Docker'))
import experiment_pipeline as pipeline
import baseline_pipeline as baseline


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def same(a, b):
    if isinstance(a, (float, int)) and not isinstance(a, bool):
        return isinstance(b, (float, int)) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)
    return a == b


def write_csv(name, rows):
    if not rows:
        (DEST / name).write_text('')
        return
    fields = sorted({key for row in rows for key in row})
    with (DEST / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


issues = []
records = []
manifests = {}
groups = defaultdict(lambda: {'runs': 0, 'teacher_examples': 0, 'skipped_no_consensus': 0,
    'weight_values': set(), 'failed_attempts': 0, 'attempts': 0, 'commits': set()})
summaries = defaultdict(list)
failures = []
profile_records = []
for config_path in sorted(DATA.glob('**/run_*/config.json')):
    run_dir = config_path.parent
    relative = run_dir.relative_to(DATA)
    rel = str(relative)
    config = json.loads(config_path.read_text())
    static = relative.parts[0] == 'EXP_BASELINES'
    manifest_path = next((p / 'manifest.json' for p in run_dir.parents if (p / 'manifest.json').is_file()), None)
    if manifest_path is None:
        issues.append({'path': rel, 'type': 'missing_manifest'})
        continue
    manifest = manifests.setdefault(str(manifest_path.relative_to(DATA)), json.loads(manifest_path.read_text()))
    if manifest.get('status') != 'success':
        issues.append({'path': rel, 'type': 'manifest_status', 'detail': str(manifest.get('status'))})
    run_id = run_dir.name
    record = {'path': rel, 'model': relative.parts[0], 'modality': run_dir.parent.name,
        'run_id': run_id, 'adaptation': str(config.get('adaptation')), 'validated': False}
    try:
        if static:
            summary = baseline.summarize_run(run_dir, run_id, config)
        else:
            summary = pipeline.validate_run(run_dir, manifest['experiment_id'], run_id, config)
            agents = read_csv(run_dir / 'FLwithAP_agent_metrics.csv')
            record['failed_attempts'] = summary['failed_agent_attempts']
            record['attempts'] = summary['agent_attempts']
            record['providers'] = ';'.join(sorted({r['Provider'] for r in agents}))
            expected_model = 'Qwen/Qwen3-32B' if record['model'] == 'Qwen_32B' else 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B'
            if {r['Agent Model'] for r in agents} != {expected_model}:
                issues.append({'path': rel, 'type': 'wrong_teacher_model'})
            for row in agents:
                if not pipeline.truthy(row['Agent Success']):
                    failures.append({'path': rel, 'call_id': row['Call ID'], 'error_type': row['Error Type'],
                        'error_message': row['Error Message'], 'provider': row['Provider']})
        for round_number in range(1, 11):
            if not (run_dir / f'FLwithAP_performance_metrics_round{round_number}.csv').is_file():
                issues.append({'path': rel, 'type': 'missing_round_csv', 'detail': round_number})
        record['validated'] = True
        summary = {'run_id': run_id, **summary}
        summaries[run_dir.parent].append(summary)
    except Exception as exc:
        issues.append({'path': rel, 'type': 'pipeline_validation', 'detail': str(exc)})
        summary = None
    records.append(record)
    if not static:
        adaptation = str(config.get('adaptation', '')).lower()
        strategy = config.get('distillation_fallback') if adaptation == 'distillation' else config.get('caching_fallback') if adaptation == 'caching' else adaptation
        if adaptation == 'caching' and strategy is None:
            strategy = config.get('cache_fallback')
        profile = {k: config.get(k) for k in ['simulation_type','rounds','clients','clients_per_round','client_details','patterns']}
        values = [float(r['Val F1']) for r in read_csv(run_dir / 'FLwithAP_performance_metrics_round1.csv') if r.get('Val F1')]
        profile_records.append({'path': rel, 'key': (record['model'],record['modality'],str(strategy),run_id),
            'original': adaptation in {'voting','role','debate'},
            'profile': hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest(),
            'first_f1': values[-1] if values else None})
    if config.get('adaptation') != 'distillation':
        continue
    variant = 'NO_INTUITIONS' if 'NO_INTUITIONS' in relative.parts else 'INTUITIONS'
    strategy = config['distillation_fallback']
    group_name = f'{record["model"]}/{variant}/{strategy}'
    group = groups[group_name]
    group['runs'] += 1
    group['failed_attempts'] += record.get('failed_attempts', 0)
    group['attempts'] += record.get('attempts', 0)
    group['commits'].add(manifest.get('code',{}).get('commit',''))
    expected_config = {'distillation_teacher_rounds':3,'distillation_regularization_c':0.1,
        'distillation_min_votes_per_class':2,'distillation_retrain_policy':'every_llm_label','distillation_feature_mode':'paper_3'}
    band = re.search(r'_U(10|20|30)_', run_dir.parent.parent.name)
    if not band:
        issues.append({'path': rel, 'type': 'unexpected_distillation_campaign'})
    else:
        width = int(band.group(1)) / 100
        expected_config.update(distillation_uncertainty_low=0.5-width/2,distillation_uncertainty_high=0.5+width/2)
    for key, value in expected_config.items():
        if not same(value,config.get(key)):
            issues.append({'path':rel,'type':'distillation_parameter','detail':f'{key}: {config.get(key)} != {value}'})
    for row in read_csv(run_dir / 'FLwithAP_distillation_decisions.csv'):
        added = pipeline.truthy(row['training_example_added'])
        skip = pipeline.truthy(row['teacher_signal_skip_training'])
        if skip:
            group['skipped_no_consensus'] += 1
            if added:
                issues.append({'path':rel,'type':'training_despite_skip','round':row['round']})
        if not added:
            continue
        group['teacher_examples'] += 1
        weights = [float(row['teacher_confidence_'+p]) for p in ['cs','mc','hdh']]
        group['weight_values'].update(weights)
        if variant == 'NO_INTUITIONS':
            if weights != [1.0]*3 or row['teacher_signal_status'] != 'hard_label':
                issues.append({'path':rel,'type':'nonunit_D_weight','round':row['round'],'detail':str(weights)})
            if strategy == 'debate' and not 1 <= int(row['teacher_signal_consensus_turn']) <= 5:
                issues.append({'path':rel,'type':'invalid_debate_consensus_turn','round':row['round']})
        elif strategy == 'debate':
            try:
                turn = int(row['teacher_signal_consensus_turn'])
                expected = (6-turn)/5
                assert 1 <= turn <= 5 and row['teacher_signal_status'] == 'unanimous'
                assert all(same(w,expected) for w in weights)
            except (ValueError, AssertionError):
                issues.append({'path':rel,'type':'incorrect_debate_weight','round':row['round'],'detail':str(weights)})
        elif strategy == 'voting':
            if any(not (same(w,1.0) or same(w,2/3)) for w in weights):
                issues.append({'path':rel,'type':'incorrect_voting_weight','round':row['round'],'detail':str(weights)})
        elif strategy == 'role' and any(not 0 <= w <= 1 for w in weights):
            issues.append({'path':rel,'type':'invalid_role_weight','round':row['round']})

summary_checks = Counter()
for modality_dir, computed in summaries.items():
    path = modality_dir / 'average/summary.json'
    if not path.is_file():
        issues.append({'path':str(modality_dir.relative_to(DATA)),'type':'missing_summary'})
        continue
    saved = json.loads(path.read_text())
    relative = str(path.relative_to(DATA))
    if saved.get('completed_runs') != 10 or len(computed) != 10:
        issues.append({'path':relative,'type':'incomplete_modality','detail':str(len(computed))})
    by_run = {r['run_id']:r for r in saved['per_run']}
    if set(by_run) != {f'run_{n:02d}' for n in range(1,11)}:
        issues.append({'path':relative,'type':'summary_run_ids'})
    for current in computed:
        previous = by_run.get(current['run_id'],{})
        for key in current.keys() & previous.keys():
            summary_checks['per_run_fields'] += 1
            if not same(current[key],previous[key]):
                issues.append({'path':relative,'type':'summary_run_mismatch','run':current['run_id'],
                    'detail':f'{key}: computed {current[key]} vs saved {previous[key]}'})
    for key, saved_value in saved.get('averages',{}).items():
        if all(isinstance(r.get(key),(int,float)) and not isinstance(r.get(key),bool) for r in computed):
            summary_checks['averages'] += 1
            mean = statistics.mean(r[key] for r in computed)
            if not same(mean,saved_value):
                issues.append({'path':relative,'type':'summary_average_mismatch','detail':key})
    summary_checks['files'] += 1

reference = {r['key']:r for r in profile_records if r['original']}
pairing = Counter()
for record in profile_records:
    if record['original']:
        continue
    match = reference.get(record['key'])
    if match is None:
        pairing['no_reference_key'] += 1
        continue
    pairing['pairs'] += 1
    pairing['same_profile'] += record['profile'] == match['profile']
    pairing['same_first_round_f1'] += record['first_f1'] == match['first_f1']

group_rows = []
for name, values in sorted(groups.items()):
    row = {'group':name,**values,'weight_values':sorted(values['weight_values']),'commits':sorted(values['commits'])}
    group_rows.append(row)
    if row['runs'] != 60:
        issues.append({'path':name,'type':'incomplete_group','detail':row['runs']})
    if '/INTUITIONS/role' in name and len(row['weight_values']) <= 1:
        issues.append({'path':name,'type':'constant_DI_role_weight','detail':str(row['weight_values'])})

payload = {'date':'2026-11-15','runs':len(records),'pipeline_validated':sum(r['validated'] for r in records),
    'distillation_runs':sum(r['runs'] for r in group_rows),'manifests':len(manifests),
    'dirty_manifests':sum(bool(m.get('code',{}).get('dirty')) for m in manifests.values()),
    'summary_checks':dict(summary_checks),'pairing':dict(pairing),
    'issue_count':len(issues),'issue_types':dict(Counter(i['type'] for i in issues)),
    'failed_api_attempts':len(failures),'runs_with_failed_api_attempts':len({r['path'] for r in failures}),
    'distillation_groups':group_rows,'issues':issues}
(DEST/'audit.json').write_text(json.dumps(payload,indent=2)+'\n')
write_csv('runs.csv',records)
write_csv('issues.csv',issues)
write_csv('failed_api_attempts.csv',failures)
print(json.dumps(payload,indent=2))
if issues:
    raise SystemExit(1)
