"""Gather only scalar telemetry. Never change loss tensors, sample placement or optimizer."""
import math
import os
from pathlib import Path
import torch
import torch.distributed as dist
from tips.state import dump

WORLD=8
MICROS=20
PRE=('tips_changed_tokens_per_micro','tips_pg_change','old_abs_error','pg_clipfrac',
     'pg_loss','ppo_kl','entropy_loss','kl_loss','kl_coef')
POST=('grad_norm','lr_used','param_probe_delta','adam_step','optimizer_steps_this_batch','adam_state_entries')

def contrast_count(rows):
    # Identical deltas may leave sub-ulp residues after mean subtraction.
    # Count actual differences before centering, with no numerical cutoff.
    groups={}
    for x in rows:
        ordinal=0
        for e in x['events']:
            if not e['http']:continue
            groups.setdefault((x['uid'],ordinal),set()).add(e['delta'])
            ordinal+=1
    return sum(len(v)>1 for v in groups.values())

def require(ok,reason):
    if not ok:raise RuntimeError(reason)

def local(step,rank,metrics,fields):
    values={'rank':rank,'step':step}
    for key in fields:
        seq=metrics['actor/'+key]
        if not isinstance(seq,(list,tuple)):seq=[seq]
        if fields==PRE and key not in ('kl_coef','kl_loss'):
            require(len(seq)==MICROS,'missing microbatch: '+key)
        values[key]=math.fsum(float(x) for x in seq)/len(seq)
    if fields==PRE:
        values['microbatches']=len(metrics['actor/tips_pg_change'])
        values['changed']=sum(metrics['actor/tips_changed_tokens_per_micro'])
        values['max_change']=max(metrics['actor/tips_pg_change'])
    return values

def gather(values):
    require(dist.get_world_size()==WORLD,'wrong world')
    vector=torch.tensor(list(values.values()),device=torch.cuda.current_device(),dtype=torch.float64)
    slots=[torch.empty_like(vector) for _ in range(WORLD)]
    dist.all_gather(slots,vector)
    return [dict(zip(values,data)) for data in torch.stack(slots).cpu().tolist()]

def merge(rows,fields,step,expect_credit):
    require([v['rank'] for v in rows]==list(range(WORLD)) and all(v['step']==step for v in rows),
            'missing, duplicate or stale rank')
    require(all(math.isfinite(v) for r in rows for v in r.values()),'nonfinite rank telemetry')
    if fields==PRE:
        require(all(r['microbatches']==MICROS for r in rows),'incomplete batch')
        require(all(r['old_abs_error']<=.1 for r in rows),'policy log probability mismatch')
        require(all((r['changed']>0)==(r['max_change']>0)==(r['tips_pg_change']>0) for r in rows),
                'inconsistent gradient evidence')
        if expect_credit and not any(r['changed']>0 or r['pg_clipfrac']>0 for r in rows):
            raise RuntimeError('global segment gradient mismatch')
    else:
        require(all(r['adam_step']==step and r['optimizer_steps_this_batch']==1 and
                    r['adam_state_entries']>0 for r in rows),'inconsistent Adam update')
        require(len(set(r['lr_used'] for r in rows))==1,'inconsistent learning rate')
    return {'actor/'+key:math.fsum(v[key] for v in rows)/WORLD for key in fields}

def aggregate(metrics,step,fields,expect_credit=False):
    rank=dist.get_rank()
    rows=gather(local(step,rank,metrics,fields))
    if rank==0:
        phase='before' if fields==PRE else 'after'
        dump(Path(os.environ['TIPS_RUN'])/'performance'/f'{phase}_adam_{step}.json',
             dict(step=step,phase=phase,expect_credit=expect_credit,ranks=rows))
    # All ranks return identical actor metrics before DataProto.concat retains rank zero.
    metrics.update(merge(rows,fields,step,expect_credit))
