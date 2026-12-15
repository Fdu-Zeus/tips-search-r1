"""Hook between RewardManager and the unchanged clipped actor loss."""
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from tips.credit import assign,pilot,stats
from tips.state import checked_run,load,dump,commit,export,resume
from tips.teacher import make_requests,version_for
from tips.limits import refresh_interval,annotate,check_trend


class Session:
    def __init__(self,trainer):
        self.run=checked_run(os.environ['TIPS_RUN'])
        self.cfg=load(self.run/'config.json')
        self.group=trainer.actor_rollout_wg
        self.alpha=self.cfg['alpha']
        self.done=int(os.environ.get('TIPS_RESUME','0'))
        self.interval=refresh_interval(self.cfg)
        self.history=[load(self.run/'transactions'/f'{i}.json').get('alerts',[])
                      for i in range(max(1,self.done-9),self.done+1)]
        if self.done:
            self.order,self.alpha=resume(self.run,self.group,self.done)
        else:
            # Explicit permutation with the original DataLoader's shuffle generator convention.
            seed=int(torch.empty((),dtype=torch.int64).random_().item())
            g=torch.Generator().manual_seed(seed)
            self.order=torch.randperm(len(trainer.train_dataset),generator=g).tolist()
        if self.cfg['updates']*self.cfg['prompts']>len(self.order):
            raise ValueError('A1 plan assumes a single epoch')
        trainer.global_steps=self.done+1
        trainer.train_dataloader=torch.utils.data.DataLoader(trainer.train_dataset,
            batch_size=self.cfg['prompts'],drop_last=True,
            sampler=self.order[self.done*self.cfg['prompts']:],
            generator=torch.Generator().manual_seed(42),collate_fn=trainer.train_dataloader.collate_fn)
        self.tok=trainer.tokenizer

    def score(self,data,step):
        if step!=self.done+1 or step>self.cfg['updates']:
            raise RuntimeError('attempted out-of-budget update')
        t0=time.monotonic()
        v=version_for(step,self.interval)
        req=make_requests(data,self.tok)
        response=self.group.tips_score(str(self.run),step,v,req)
        info,=[x for x in response if x is not None]
        if info['version']!=v:
            raise RuntimeError('teacher version mismatch')
        phis=info.pop('phis')
        raw=[q-p for ps in phis for p,q in zip(ps,ps[1:])]
        if self.alpha is None:
            assert self.cfg['mode']=='smoke' and step==1
            self.alpha=pilot(raw)
            dump(self.run/'pilot.json',dict(train_only=True,step=1,raw=stats(raw),
                 alpha=self.alpha,scaled=stats([x*self.alpha for x in raw])))
        b=data.batch
        mask=b['info_mask'][:,-b['responses'].size(1):]
        ids=data.non_tensor_batch['uid']
        ev=data.non_tensor_batch['tips_events']
        if len(set(ids))!=self.cfg['prompts']:
            raise ValueError('prompt count')
        result,rows=assign(b['token_level_scores'],mask,ids,ev,phis,self.alpha)
        for key,value in result.items():
            b[key]=value
        for row,tid in zip(rows,data.non_tensor_batch['audit_trajectory_id']):
            row['trajectory_id']=tid
        for key in ['old_log_probs','ref_log_prob','advantages','returns','token_level_rewards']:
            if not torch.isfinite(b[key]).all():
                raise FloatingPointError(key)
        m=mask.bool()
        active=int(torch.count_nonzero(b['tips_bonus']))
        if self.cfg['mode'] in ('smoke','verification') and not active:
            raise RuntimeError('smoke cannot demonstrate segment credit')
        scales=[x*self.alpha for x in raw]
        self.record=dict(step=step,prompts=len(set(ids)),trajectories=len(rows),alpha=self.alpha,
             teacher=info,teacher_wall_s=time.monotonic()-t0,raw=stats(raw),delta=stats(scales),
             advantage=stats(b['advantages'][m]),bonus=stats(b['tips_bonus'][m]),
             em=stats(b['token_level_scores'].sum(-1)),affected_tokens=active,
             posts=int(data.meta_info['tips_posts']),queries=len(raw),
             empty_query_fraction=sum(e['empty_query'] for series in ev for e in series)/max(1,len(raw)),
             empty_result_fraction=sum(e['empty_result'] for series in ev for e in series)/max(1,len(raw)),
             zero_search_fraction=sum(len(p)==1 for p in phis)/len(phis),
             incomplete_fraction=sum(not s or s[-1]['action']!='answer' for s in ev)/len(ev),
             tool_failures=0)
        if self.cfg['mode']=='formal':
            from tips.rank_metrics import contrast_count
            self.record['contrast_groups']=contrast_count(rows)
        annotate(self.record,[x['events'] for x in rows],load(self.run/'logs/agent_audit/latest_agent_status.json'))
        self.record['obs_tokens']=int(((~m)&b['attention_mask'][:,-m.shape[1]:].bool()).sum())
        self.record['policy_tokens']=int(m.sum())
        dump(self.run/'turns'/f'{step}.json',rows)
        if self.cfg['mode'] in ('smoke','verification'):
            sample={key:b[key].cpu() for key in ['responses','attention_mask','info_mask','old_log_probs',
                   'ref_log_prob','token_level_scores',*result.keys()]}
            torch.save(sample,self.run/f'tensors_{step}.pt')
        return data

    def prepare_update(self,step,data):
        if not torch.equal(data.batch['loss_mask'],data.batch['info_mask'][:,-data.batch['responses'].size(1):]):
            raise ValueError('loss mask')
        if self.cfg['mode']=='formal':
            from tips.fastpath import validate_records
            data.meta_info['tips_expect_credit']=bool(self.record['contrast_groups'] and self.record['affected_tokens'])
            validate_records(self.run,step,max(len(s) for s in data.non_tensor_batch['tips_events']))
        tx=self.run/'transactions'/f'{step}.json'
        with tx.open('x') as f:json.dump({'step':step,'status':'pending'},f)
        data.meta_info['tips_step']=step

    def finish(self,step,metrics,timing):
        if metrics.get('actor/optimizer_steps_this_batch')!=1 or metrics.get('actor/adam_state_entries',0)<=0:
            raise RuntimeError('optimizer did not advance')
        if not all(math.isfinite(float(v)) for k,v in metrics.items() if k.startswith('actor/')):
            raise FloatingPointError('nonfinite actor metrics')
        self.done=step
        tx=self.run/'transactions'/f'{step}.json'
        self.record.update(status='updated',actual_updates=step,
            actor={k:float(v) for k,v in metrics.items() if k.startswith('actor/')},
            timings={k:float(v) for k,v in timing.items()})
        try:
            check_trend(self.history,self.record)
        except Exception as exc:
            self.record['stop_reason']=str(exc)
            dump(tx,self.record)
            dump(self.run/'STOP_REASON.json',self.record)
            raise
        dump(tx,self.record)
        start=time.monotonic()
        if step%self.interval==0 or step%335==0:
            export(self.run,step,self.group)
        self.record['export_s']=time.monotonic()-start
        self.record['next_teacher']=version_for(step+1,self.interval)
        if step%self.cfg['save_every']==0 or step%self.interval==0 or step%335==0 or step==self.cfg['updates']:
            start=time.monotonic()
            self.record['checkpoint_bytes']=commit(self.run,self.group,step,version_for(step+1,self.interval),self.alpha,self.order)
            self.record['checkpoint_s']=time.monotonic()-start
        dump(tx,self.record)
        dump(self.run/'latest.json',self.record)
        print('TIPS_COMMITTED',step,self.record['affected_tokens'],flush=True)
