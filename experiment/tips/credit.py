"""TIPS + GRPO adaptation. PBRS and optimized advantages are separate channels."""
from collections import defaultdict
import math
import torch


def stats(xs):
    x = torch.as_tensor(xs,dtype=torch.float64).flatten()
    if not x.numel():
        return {'count':0}
    if not torch.isfinite(x).all():
        raise FloatingPointError('nonfinite sample')
    return dict(count=x.numel(),mean=x.mean().item(),absolute_mean=x.abs().mean().item(),
                variance=x.var(unbiased=False).item(),min=x.min().item(),max=x.max().item(),
                abs_p95=x.abs().quantile(.95).item(),abs_max=x.abs().max().item())


def pilot(raw):
    # Fixed after the initial train-only pilot. No lower floor on high-variance batches.
    s = stats(raw)
    if not s['count'] or not s['absolute_mean']:
        raise ValueError('pilot has no informative search')
    return min(.30, .2/s['absolute_mean'], .5/s['abs_max'])


@torch.no_grad()
def assign(em, mask, ids, events, phis, alpha, size=5):
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    if not math.isfinite(alpha) or alpha < 0 or em.ndim != 2 or mask.shape!=em.shape:
        raise ValueError('invalid credit inputs')
    n,t = mask.shape
    if not len(ids)==len(events)==len(phis)==n or not t:
        raise ValueError('incomplete batch')
    groups, peers = defaultdict(list), defaultdict(list)
    valid = mask.bool()
    # Use the exact A1 sample-standard-deviation and epsilon, masking non-actions.
    outcome = compute_grpo_outcome_advantage(em,mask,ids)[0]
    bonus = torch.zeros_like(em)
    process = torch.zeros_like(em)
    terminal = torch.zeros_like(em)
    seg = torch.full_like(mask,-1,dtype=torch.long)
    rows = []
    for i,(uid,ev,phi) in enumerate(zip(ids,events,phis)):
        groups[uid].append(i)
        if len(phi)!=1+sum(e['http'] for e in ev) or not all(map(math.isfinite,phi)):
            raise ValueError('missing or nonfinite potential')
        k=offset=0
        expected = torch.zeros_like(valid[i])
        row = []
        for e in ev:
            l,r,u = e['start'],e['end'],e['after']
            if l!=offset or not l<=r<=u<=t:
                raise ValueError('bad action or observation span')
            offset=u
            expected[l:r]=True
            entry=dict(e,phi_before=phi[k],delta=0.,placement=None)
            if e['http']:
                if l==r or e['action']!='search':
                    raise ValueError('bad search event')
                delta=alpha*(phi[k+1]-phi[k])
                process[i,r-1]=delta
                seg[i,l:r]=k
                peers[uid,k].append((i,l,r,delta))
                k+=1
                entry.update(delta=delta,placement=r-1)
            entry['phi_after']=phi[k]
            row.append(entry)
        if not torch.equal(expected, valid[i]):
            raise ValueError('loss mask disagrees with event ledger')
        # Logical absorbing transition after the last observable state. If no final
        # action was emitted, it may share the last model position with a delta.
        pos = int(torch.where(valid[i])[0][-1]) if valid[i].any() else -1
        if pos<0 and em[i].any():
            raise ValueError('nonzero EM without a model token')
        terminal[i,pos] = -alpha*phi[-1]
        rows.append(dict(uid=str(uid),em=float(em[i].sum()),phi=phi,events=row,
                         correction=float(terminal[i,pos]),terminal_position=pos))
    for g in groups.values():
        if len(g)!=size or any(phis[i][0]!=phis[g[0]][0] for i in g):
            raise ValueError('wrong group size or inconsistent S0')
    for matched in peers.values():
        # Center within (question, ordinal of actual executed search). No std
        # normalization of the process channel: retain alpha and avoid tiny-std blowup.
        mean=math.fsum(v for *_,v in matched)/len(matched)
        for i,l,r,v in matched:
            bonus[i,l:r]=v-mean
    if not torch.isfinite(outcome).all():
        raise FloatingPointError('outcome')
    shaped=em+process+terminal
    returns=shaped.flip(1).cumsum(1).flip(1)
    adv=outcome+bonus
    if not torch.allclose(shaped.sum(1),em.sum(1)-alpha*em.new_tensor([p[0] for p in phis]),atol=2.e-5):
        raise ValueError('PBRS telescope broken')
    if not torch.isfinite(adv).all() or torch.count_nonzero(adv[~valid]):
        raise FloatingPointError('nonfinite or unmasked advantages')
    for i,row in enumerate(rows):
        for event in row['events']:
            l=event['start']
            if event['end']>l:
                event.update(mc_return=returns[i,l].item(),advantage=adv[i,l].item(),
                             outcome=outcome[i,l].item(),process_advantage=bonus[i,l].item())
    return dict(advantages=adv,returns=returns*mask,token_level_rewards=shaped,
                tips_process=process,tips_terminal=terminal,tips_bonus=bonus,tips_segment=seg), rows
