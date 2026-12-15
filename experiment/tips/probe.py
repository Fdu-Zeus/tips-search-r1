"""Compare dL_pg/dlogp with the same clip ratio, advantages and mask used by dp_actor."""
import os,json
from pathlib import Path
import torch
from verl.trainer.ppo.core_algos import compute_policy_loss
from verl.utils.py_functional import append_to_dict


def observe(step,metrics,logp,old,adv,bonus,mask,clip,accum):
    x=logp.detach().requires_grad_(True)
    def grad(a):
        loss,_,_=compute_policy_loss(old,x,a,mask,clip)
        return torch.autograd.grad(loss/accum,x)[0].detach()
    control=grad(adv-bonus)
    shaped=grad(adv)
    diff=(shaped-control).abs()
    errors=(logp.detach()-old).abs()
    valid=mask.bool()
    if not torch.isfinite(diff).all() or shaped[~valid].any() or not valid.any():
        raise RuntimeError('invalid or unmasked PG gradient')
    record=dict(step=step,max_pg_change=float(diff.max()),nonzero=int(diff.count_nonzero()),
                max_abs_logp_error=float(errors[valid].max()),mean_abs_logp_error=float(errors[valid].mean()),
                excluded_nonzero=int(shaped[~valid].count_nonzero()))
    if record['nonzero']:
        i,j=(int(axis[0]) for axis in torch.where(diff==diff.max()))
    append_to_dict(metrics,{'actor/tips_changed_tokens_per_micro':record['nonzero'],
                            'actor/tips_pg_change':record['max_pg_change'],
                            'actor/old_abs_error':record['mean_abs_logp_error']})
    if os.environ.get('TIPS_MODE') in ('smoke','verification','formal'):
        if record['nonzero']:
            record.update(row=i,col=j,adv=float(adv[i,j]),bonus=float(bonus[i,j]),grad=float(shaped[i,j]),
                          control=float(control[i,j]),logp=float(x.detach()[i,j]),old=float(old[i,j]))
        rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        with open(Path(os.environ['TIPS_RUN'])/f'probe_rank{rank}.jsonl','a') as out:
            out.write(json.dumps(record)+'\n')
