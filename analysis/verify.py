"""Offline release checks. This verifies exported records, not remote weight bytes."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT / "results"
P = R / "provenance"


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    manifest = R / 'SHA256SUMS'
    files = sorted(f for f in R.rglob('*') if f.is_file() and f != manifest)
    expected = sorted(f"{sha(f)}  {f.relative_to(R).as_posix()}" for f in files)
    require(expected == sorted(manifest.read_text(encoding='utf8').splitlines()), 'results digest list')
    digests = read(P / 'source-digests.json')['files']
    for name, entry in digests.items():
        require(sha(P/name) == entry['published_sha256'], name)
        if entry['transform'] == 'verbatim':
            require(sha(P/name) == entry['source_sha256'], name + ' original')
    cmp = read(R / 'comparison.json')
    run = read(P / 'run.json')
    source = read(ROOT / 'experiment/history/sources.json')
    checkpts = {c['step']: c for c in run['checkpoints']}
    for i, stage in enumerate(run['stages']):
        ref = source[str(stage['last'])]
        require(stage['source_sha256'] == ref['archive_sha256'] and stage['commit'] == ref['git'], 'source versions')
        if i:
            chain = read(P / ('prior_lineage.json' if i == 1 else 'lineage.json'))
            require(chain['step'] == stage['first']-1 and chain['initial_data_offset'] == 64*chain['step'], 'offset')
            require(chain['checkpoint'] == checkpts[chain['step']]['manifest_sha256'], 'parent checkpoint')
            require(chain['parent'] == run['stages'][i-1]['run_id'] and chain['child'] == stage['run_id'], 'lineage')
            require(chain['child_config'] == stage['config_sha256'], 'configuration digest')
    require(read(P / 'verification.json')['passed'] and read(P/'probe_replay.json')['passed'], 'preflight or replay')
    require(read(P/'prior_stop_608.json')['step'] == 608, 'stop record')
    require(run['final']['checkpoint_sha256'] == digests['commit.json']['source_sha256'], 'checkpoint digest')
    commit = read(P/'commit.json')
    require(commit['step'] == 1005 and commit['teacher'] == 1000, 'update / teacher')
    require({item['rank'] for item in commit['ranks']} == set(range(8)), 'final rank ids')
    require(all(item['adam_steps'] == [1005] for item in commit['ranks']), 'final Adam')
    require(sum(item['size'] for item in commit['ranks']) == checkpts[1005]['shard_bytes'], 'shard sizes')
    export = run['final']['export']
    check = read(P/'weights_check.json')
    encoded = json.dumps(export, indent=2).encode('utf8')
    require(hashlib.sha256(encoded).hexdigest() == check['manifest_sha256'], 'model export manifest')
    require(export['config'] == digests['config.json']['source_sha256'] == commit['config'], 'configuration')
    require(check['verified_sha256'] and set(check['sizes']) == set(export['files']), 'export inventory')
    require(sum(check['sizes'].values()) == check['bytes'] and len(check['sizes']) == 23, 'export sizes')
    require(sha(P/'eval480.json') == cmp['sample_hash'] == sha(ROOT/'experiment/configs/eval480.json'), 'NQ order')
    require(read(P/'metrics.json') == cmp['tips']['metrics'], 'TIPS metrics')
    require(read(P/'baseline.json')['metrics'] == cmp['archived']['metrics'], 'GRPO metrics')
    for side, cfg in [('tips', 'tips'), ('a1', 'archived')]:
        for key, digest in cmp[cfg]['sha256'].items():
            require(run['evaluation'][side][key] == digest, f'{side}/{key}')
    scorer = read(P/'scorers.json')
    require(scorer['tips_sha'] == scorer['archived_copy_sha'] and not scorer['runtime_identity_proven'], 'scoring caveat')
    for step in (335, 670):
        folder = R/'milestones'/str(step)
        check = read(folder/'export_check.json')
        evidence = read(folder/'evidence.json')
        comp = read(folder/'comparison.json')
        stage = next(item for item in run['stages'] if item['first'] <= step <= item['last'])
        require(step == check['step'] == check['export']['step'] == evidence['step'], 'milestone step')
        require(check['config_sha256'] == check['export']['config'] == stage['config_sha256'], 'milestone config')
        require(check['run_id'] == stage['run_id'], 'milestone branch')
        require(check['checkpoint_sha256'] == checkpts[step]['manifest_sha256'], 'milestone commit record')
        require(check['verified_files'] == len(check['export']['files']) == 23, 'Actor file count')
        require(check['export']['source']=='updated_actor' and evidence['checkpoint_metadata_unchanged'], 'Actor')
        require(check['export_sha256']==hashlib.sha256(json.dumps(check['export'],indent=2).encode()).hexdigest(), 'Actor manifest hash')
        require(check['scorer_sha256']==scorer['tips_sha'], 'same TIPS scorer')
        require(evidence['evaluator_sha256']==sha(HERE/'evaluate_intermediate.py'), 'supplementary evaluator')
        require(evidence['launcher_sha256']==sha(HERE/'run_intermediate.py'), 'supplementary supervisor')
        replay=evidence['replay']
        require(replay['passed'] and replay['serial_parallel_identical'] and replay['queries']==280
                and replay['documents']==840 and replay['max_score_error']<1e-5, 'retrieval verification')
        for side in ('tips','archived'):
            require(all(evidence['hashes'][side][name]==value for name,value in comp[side]['sha256'].items()), 'pair provenance')
        if (folder/'eval_diagnostics.csv').exists():
            from diagnostics import validate
            from reproduce import table
            prefix = f'milestones/{step}/'
            validate(table(prefix+'eval_diagnostics.csv'),table(prefix+'paired_480.csv'),comp)
    print(f"OK: {len(files)} result files, {len(digests)} source records, training lineage and export inventory", flush=True)
    subprocess.run([sys.executable, '-B', str(HERE/'validate_credits.py')], check=True, cwd=ROOT)
    for script in ('reproduce.py', 'diagnostics.py', 'figures.py', 'milestones.py'):
        subprocess.run([sys.executable, '-B', str(HERE/script), '--check'], check=True, cwd=ROOT)


if __name__ == '__main__':
    verify()
