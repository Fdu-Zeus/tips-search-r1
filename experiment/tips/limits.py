"""Runtime safeguards. No edits to scoring, retrieval or optimization."""
import json,math
from pathlib import Path
from pin import ROOT,sha

ALPHA=0.015662371410197457

def refresh_interval(cfg):
    if cfg.get('mode')=='verification':
        if cfg.get('rehearsal_at')!=2 or cfg.get('updates')!=3:
            raise ValueError('invalid rehearsal')
        return 2
    if cfg.get('refresh',200)!=200:raise ValueError('unexpected teacher schedule')
    return 200


def approved(run,cfg):
    if cfg['mode']!='formal':return
    gate=ROOT/'reports'/'authorization'/f'{run.name}.json'
    if not gate.is_file():raise PermissionError('preflight evidence missing')
    g=json.loads(gate.read_text())
    if not (g['formal_id']==run.name and g['passed'] is True and g['tests']=={
        'real_batch':True,'snapshot_switch':True,'independent_resume':True}
        and g['commit']==cfg['commit'] and g['assets']==cfg['assets'] and
        g['production_sha']==sha(ROOT/'configs/production.json') and
        g['verification_sha']==sha(ROOT/'runs'/g['verification_id']/'verification.json')):
        raise PermissionError('failed or mismatched preflight')
    from tips.lineage import validate_link
    validate_link(run,cfg,g)
    if cfg.get('approval')!='requires-verification' or cfg['alpha']!=ALPHA or refresh_interval(cfg)!=200:
        raise ValueError('formal settings differ')


def annotate(record,events,agent):
    q=record['queries']
    if agent['step']!=record['step'] or agent['query_count']!=q or agent['rows']!=record['trajectories']:
        raise ValueError('agent telemetry mismatch')
    # Same definition as A1. This is a syntax/placeholder filter, not semantic quality.
    valid=q-agent['placeholder_or_empty_count']
    if not 0<=valid<=q:raise ValueError('invalid counts')
    record.update(valid_queries=valid,valid_query_ratio=valid/q if q else None,
        answer_rate=agent['model_answer_present_trajectory_count']/agent['rows'],
        answer_count=agent['model_answer_present_trajectory_count'],
        invalid_actions=agent['invalid_action_count'] if 'invalid_action_count' in agent else agent['action_counts'].get('invalid',0),
        queries_per_trajectory=q/agent['rows'],search_distribution=agent['search_distribution'],
        obs_clipped=sum(e['observation_truncated'] for row in events for e in row),
        credited_segments=sum(e.get('process_advantage',0)!=0 for row in events for e in row),
        classified_no_answer=agent['rows']-agent['model_answer_present_trajectory_count'])
    if record['credited_segments']>q or not 0<=record['answer_rate']<=1:
        raise ValueError('agent metric range')


def alerts(record):
    q=record['queries']
    a=record['actor']
    flags=[]
    if record['zero_search_fraction']>=.99:flags.append('zero_search_ge_99pct')
    if record['answer_rate']<=.01:flags.append('answers_le_1pct')
    if q>=20 and record['valid_query_ratio']<=.01:flags.append('valid_query_le_1pct')
    if q>=20 and (record['delta']['absolute_mean']>1 or record['delta']['abs_max']>10):
        flags.append('information_outlier')
    if q>=20 and (not record['affected_tokens'] or not record.get('contrast_groups',1)):
        flags.append('no_segment_credit')
    if a['actor/grad_norm']==0:flags.append('zero_gradient')
    if a['actor/lr_used']>0 and a['actor/param_probe_delta']==0:flags.append('unchanged_probe')
    return flags


def check_trend(history,record):
    a=record['actor']
    if a['actor/adam_step']!=record['step'] or a['actor/optimizer_steps_this_batch']!=1:
        raise RuntimeError('Adam step disagrees with transaction')
    if a['actor/old_abs_error']>.1 or (record.get('contrast_groups',1) and record['affected_tokens'] and a['actor/tips_pg_change']==0 and a['actor/pg_clipfrac']==0):
        raise RuntimeError('policy log probability or segment gradient mismatch')
    record['alerts']=alerts(record)
    history.append(record['alerts'])
    del history[:-10]
    for flag in record['alerts']:
        horizon=5 if flag in ('information_outlier','zero_gradient','unchanged_probe') else 10
        if len(history)>=horizon and all(flag in x for x in history[-horizon:]):
            raise RuntimeError(f'persistent anomaly: {flag} over {horizon} updates')
