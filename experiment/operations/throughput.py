"""Summarize the actual handoff and subsequent timings. Does not control training."""
import json
from statistics import mean,median
from tips.lineage import PARENT,CHILD,CUT
from results import ROOT,read,write

def timing(r,steps):
    if not steps:return None
    def path(i):return r/f'transactions/{i}.json'
    rows=[read(path(i)) for i in steps]
    seconds=[path(i).stat().st_mtime-path(i-1).stat().st_mtime for i in steps]
    extra=[x.get('checkpoint_s',0.)+x.get('export_s',0.) for x in rows]
    regular=[s-over for s,over in zip(seconds,extra)]
    return dict(first=steps[0],last=steps[-1],updates=len(rows),mean_wall_s=mean(seconds),
            mean_excluding_checkpoint_and_export_s=mean(regular),median_s=median(regular),
            generation_s=mean(x['timings']['gen'] for x in rows),
            old_prob_s=mean(x['timings']['old_log_prob'] for x in rows),
            actor_s=mean(x['timings']['update_actor'] for x in rows),
            teacher_s=mean(x['teacher_wall_s'] for x in rows),
            query_count=mean(x['queries'] for x in rows),policy_tokens=mean(x['policy_tokens'] for x in rows),
            observation_tokens=mean(x['obs_tokens'] for x in rows),
            teacher_load_s=mean(x['teacher'].get('load_s',0) for x in rows) if 'load_s' in rows[0]['teacher'] else None,
            teacher_verify_s=mean(x['teacher']['verify_s'] for x in rows),
            teacher_host_hits=sum(int(x['teacher'].get('host_cache_hit',False)) for x in rows))

def performance(r,last):
    out=r/'analysis'
    old=timing(PARENT,list(range(CUT-20,CUT)))
    new=timing(r,list(range(max(CUT+3,last-19),last+1)))
    receipts=[]
    for step in (601,602):
        if last<step:continue
        x=read(r/'performance'/f'validated_{step}.json')
        records=[]
        for rank in range(8):
            with (r/f'probe_rank{rank}.jsonl').open() as f:
                records.extend(row for row in (json.loads(s) for s in f if s.endswith('\n')) if row['step']==step)
        receipts.append(dict(step=step,shadow=x['shadow'],ranks=len(x['ranks']),
          max_final_error=max(z['max_error'] for z in x['ranks']),
          per_rank_shadow_s=[z['shadow_seconds'] for z in x['ranks']],
          microbatches=len(records),excluded_gradient_nonzero=sum(z['excluded_nonzero'] for z in records),
          nonzero_credits=sum(z['nonzero'] for z in records)))
    diag=read(PARENT.parents[1]/'reports/cutover/equal_work.json')
    recent=read(out/'rank_summary.json')['recent']
    cp=read(r/'restored_600.json')
    report=dict(through_step=last,parent=PARENT.name,restored=cp,
       historical_matched_compute_ratio=diag['relative_to_other_six'],last_rank_counts=recent['last_counts'],
       parent_timing=old,continuation_timing=new,probability_checks=receipts,
       retrieval=read(r/'provenance/retrieval_validation.json'),
       caveat='First two updates are protocol checks. Windows have different examples, lengths and platform load.')
    if new is not None and new['updates']>=5:
        k='mean_excluding_checkpoint_and_export_s'
        report['descriptive_throughput_ratio']=old[k]/new[k]
        report['hours_at_recent_speed_excluding_eval']=new['mean_wall_s']*(1005-last)/3600
    write(out/'performance.json',report)
