"""Offline audit. Reads committed data and local rank states without starting Ray or any model."""
import json,math,sys,collections,re
from pathlib import Path
from pin import ROOT,sha
import torch
from tips.credit import assign,stats,pilot
from tips.state import load,dump,read_blob,checked_run
from monitor import GIB
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

def lines(f):
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]

def main(run):
    run=checked_run(run)
    config=load(run/'config.json')
    assert config['mode']=='smoke' and config['updates']==2
    attempt,=(run/'attempts').iterdir()
    end=load(attempt/'end.json')
    assert end['actual_updates']==2
    train=(attempt/'train.log').read_text(errors='replace')
    sync=collections.Counter(re.findall(r'TIPS_VLLM_SYNC_OK (\d+) dtensor',train))
    assert set(sync)==set(map(str,range(8))) and min(sync.values())>=2
    assert train.count('E4_PARAM_GRAD_OPTIMIZER_OFFLOAD_VERIFIED')==16
    assert 'Traceback (most recent call last)' not in train
    resources=lines(run/'resources.jsonl')
    gpu=[load(p) for p in (run/'cuda').glob('*.json')]
    assert len(gpu)==8
    result=dict(source=config['commit'],elapsed=end['elapsed'],syncs=dict(sync),
                peak_gpu_alloc_gib=max(x['peak_allocated_bytes'] for x in gpu)/GIB,
                peak_gpu_reserved_gib=max(x['peak_reserved_bytes'] for x in gpu)/GIB,
                system_peaks_gib={k:max(x[k] for x in resources)/GIB for k in ['usage','rss','cache','working','shmem']},
                max_cpu_cores=max(x['cpu_cores'] for x in resources),
                mean_cpu_cores=sum(x['cpu_cores'] for x in resources)/len(resources),
                cgroup_failures=resources[-1]['failcnt']-resources[0]['failcnt'],steps=[])
    assert result['cgroup_failures']==0
    probes=[x for f in run.glob('probe_rank*.jsonl') for x in lines(f)]
    agents=lines(run/'logs/agent_audit/step_agent_metrics.jsonl')
    all_raw=[]
    all_info=[]
    for step in (1,2):
        tx=load(run/'transactions'/f'{step}.json')
        assert tx['actual_updates']==step and tx['teacher']['version']==0
        assert tx['actor']['actor/adam_step']==step and tx['actor']['actor/optimizer_steps_this_batch']==1
        assert tx['actor']['actor/grad_norm']>0 and tx['actor']['actor/tips_pg_change']>0
        assert all(map(math.isfinite,tx['actor'].values()))
        assert tx['actor']['actor/param_probe_delta']>0 if step==2 else tx['actor']['actor/lr_used']==0.
        p=[x for x in probes if x['step']==step]
        assert len(p)==40 and sum(x['excluded_nonzero'] for x in p)==0
        assert max(x['max_abs_logp_error'] for x in p)==0
        rows=load(run/'turns'/f'{step}.json')
        b=torch.load(run/f'tensors_{step}.pt',weights_only=True,map_location='cpu')
        assert all(torch.isfinite(t).all() for t in b.values())
        width=b['responses'].size(1)
        ids=[r['uid'] for r in rows]
        events=[r['events'] for r in rows]
        phis=[r['phi'] for r in rows]
        assert len(rows)==40 and len(set(ids))==8 and all(ids.count(k)==5 for k in set(ids))
        assert all(r['trajectory_id'].split(':')[-1].startswith('train_') for r in rows)
        raw=[q-p0 for ps in phis for p0,q in zip(ps,ps[1:])]
        if step==1:assert pilot(raw)==tx['alpha']
        all_raw+=raw
        all_info.extend(x*tx['alpha'] for x in raw)
        mask=b['info_mask'][:,-width:]
        obs=(~mask.bool()) & b['attention_mask'][:,-width:].bool()
        assert not b['advantages'][obs].any() and not b['tips_process'][obs].any()
        em=b['token_level_scores']
        check,detail=assign(em,mask,ids,events,phis,tx['alpha'])
        assert all(torch.equal(t,b[k]) for k,t in check.items())
        control=compute_grpo_outcome_advantage(em,mask,ids)[0]
        assert torch.allclose(control+b['tips_bonus'],b['advantages'])
        row_sum=b['token_level_rewards'].sum(-1)
        residual=(row_sum-em.sum(-1)+tx['alpha']*torch.tensor([v[0] for v in phis])).abs().max().item()
        naive=compute_grpo_outcome_advantage(b['token_level_rewards'],mask,ids)[0]
        same=[]
        for uid in sorted(set(ids)):
            group=[row for row in rows if row['uid']==uid]
            if len({row['em'] for row in group})==1 and any(e.get('process_advantage') for row in group for e in row['events']):
                same.append(dict(uid=uid,em=group[0]['em'],first_search=[[x['delta'],x.get('advantage')] for row in group for x in row['events'] if x['http'] and x['turn']==0]))
        ai=agents[step-1]
        assert ai['query_count']==len(raw)==tx['queries'] and ai['rows']==40
        result['steps'].append(dict(step=step,changed_gradient_tokens=sum(x['nonzero'] for x in p),
            max_change=max(x['max_pg_change'] for x in p),max_old_error=max(x['max_abs_logp_error'] for x in p),
            obs_tokens=int(obs.sum()),unmasked_observation_gradients=0,uniform_em_active=same,
            telescope_residual=residual,naive_float32_adv_error=float((naive-control).abs().max()),
            truncated=sum(e['observation_truncated'] for row in events for e in row),
            invalid=sum(e['action']=='invalid' for row in events for e in row),actions=sum(len(row) for row in events),
            teacher_peak_gib=tx['teacher']['peak']['reserved']/GIB,
            queries=tx['queries'],posts=tx['posts'],zero=tx['zero_search_fraction'],unfinished=tx['incomplete_fraction'],
            timings=tx['timings'],actor=tx['actor'],alpha=tx['alpha'],em=tx['em']['mean']))
    result.update(raw=stats(all_raw),scaled=stats(all_info))
    dump(ROOT/'reports/smoke_metrics.json',result)
    print('PROBES_AND_TENSORS_OK',flush=True)
    cp=run/'checkpoints/2'
    md=load(cp/'commit.json')
    assert md['step']==md['teacher']+2==2 and md['config']==sha(run/'config.json')
    assert md['teacher_sha']==sha(ROOT/'configs/assets.lock.json') and md['alpha']==tx['alpha']
    assert len(read_blob(cp/'driver.pt',md['driver'])['order'])==16
    assert len(md['ranks'])==8
    sizes=[]
    for item in md['ranks']:
        p=cp/f"rank{item['rank']}.pt"
        obj=read_blob(p,item['digest'])
        assert obj['rank']==item['rank'] and obj['world']==8 and obj['scheduler']['last_epoch']==2
        assert obj['rng']['gpu'] is not None and obj['generation'] is not None
        assert len(obj['optimizer']['state'])==len(obj['params'])==37
        assert {int(x['step']) for x in obj['optimizer']['state'].values()}=={2}
        sizes.append(p.stat().st_size)
        print('CHECKPOINT_READ_OK',obj['rank'],sizes[-1],flush=True)
        del obj
    result['checkpoint']=dict(bytes=sum(sizes),seconds=tx['checkpoint_s'],rank_files_verified=len(sizes))
    result['verified']=True
    dump(ROOT/'reports/smoke_metrics.json',result)
    print('OFFLINE_AUDIT_OK')

if __name__=='__main__':
    main(ROOT/'runs'/sys.argv[1])
