"""Reconstruct the *monitor* at unit PPO ratio. No model, generation or optimizer."""
import json,os,statistics
from pathlib import Path
from unittest.mock import patch
import torch
from pin import ROOT,sha
from tips.lineage import PARENT,read,ensure,stopped_source
from tips.probe import observe
from tips.rank_metrics import PRE,local,merge,contrast_count
from results import write

def audit():
    stopped_source()
    rows=read(PARENT/'turns/608.json')
    x=read(PARENT/'transactions/608.json')
    seen=contrast_count(rows)
    ensure(len(rows)==320 and seen==2 and x['actor']['actor/tips_pg_change']==0,'source batch changed')
    hist=[]
    for i in (101,102):
        data=[[v for v in map(json.loads,(PARENT/f'probe_rank{j}.jsonl').read_text().splitlines())
               if v['step']==i] for j in range(8)]
        vals=[statistics.mean(q['max_pg_change'] for q in items) for items in data]
        reported=read(PARENT/f'transactions/{i}.json')['actor']['actor/tips_pg_change']
        ensure([len(row) for row in data]==[20]*8 and abs(vals[0]-reported)<1.e-16 and
               abs(statistics.mean(vals)-reported)>1.e-16,'historical probe evidence')
        hist.append(dict(step=i,logged=reported,rank0=vals[0],eight=statistics.mean(vals)))
    ranks=[]
    with patch.dict(os.environ,TIPS_MODE='monitor_replay',TIPS_RESUME='0'):
        for rank in range(8):
            obs={}
            for i in range(rank*40,(rank+1)*40,2):
                pair=rows[i:i+2]
                width=max(e['end'] for row in pair for e in row['events'])
                adv=torch.zeros(2,width)
                bonus=torch.zeros_like(adv)
                mask=torch.zeros_like(adv)
                for j,row in enumerate(pair):
                    for e in row['events']:
                        k=slice(e['start'],e['end'])
                        adv[j,k]=e['advantage']
                        bonus[j,k]=e['process_advantage']
                        mask[j,k]=1
                old=torch.zeros_like(adv)
                observe(608,obs,old,old,adv,bonus,mask,.2,20)
            # Constant probe inputs only. No inference about the missing actual ratios.
            for k in ['pg_clipfrac','pg_loss','ppo_kl','entropy_loss']:obs['actor/'+k]=[0.]*20
            obs.update({'actor/kl_loss':0.,'actor/kl_coef':.001})
            ranks.append(local(608,rank,obs,PRE))
    merged=merge(ranks,PRE,608,True)
    ensure(ranks[0]['changed']==0 and merged['actor/tips_pg_change']>0,'rank aggregation failed')
    return dict(passed=True,step=608,source=PARENT.name,turns_sha=sha(PARENT/'turns/608.json'),
        mode='Stored advantages and action masks, synthetic unit PPO ratio. Actual old per-rank gradients unavailable.',
        archived=hist,contrast_groups=seen,unit_ratio_changed=[v['changed'] for v in ranks],
        unit_ratio_global=merged['actor/tips_pg_change'])
if __name__=='__main__':
    d=audit()
    write(ROOT/'reports/probe_replay.json',d)
    print(json.dumps(d))
