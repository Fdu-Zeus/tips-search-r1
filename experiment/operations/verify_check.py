"""Offline evidence gate for the FSDP Qwen experiment. Never submits jobs."""
import collections,json,re,sys,math,time
from pathlib import Path
from pin import ROOT,sha
from run import check_assets
from tips.state import load,dump,checked_run,BASE,read_blob
from tips.limits import ALPHA
from tips.credit import assign
import torch


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def micro_checks(rows,x,b,p,step):
    # old_log_probs are from rollout order. FSDP data balancing then repacks pairs.
    ids=[int(y['trajectory_id'].split(':')[2]) for y in rows]
    require(sorted(ids)==list(range(320)) and len(p)==160,'permutation')
    m=b['info_mask'][:,-b['responses'].size(1):].bool()
    retained=checked=lost=0
    for j,q in enumerate(p):
        lo=2*j
        if ids[lo]%2==0 and ids[lo]+1==ids[lo+1]:
            retained+=1
            require(q['max_abs_logp_error']<1e-5,'same packing, different policy')
        n=int(b['tips_bonus'][lo:lo+2].count_nonzero())
        require(0<=q['nonzero']<=n,'PG changes outside support')
        if q['nonzero']<n:
            require(q['max_abs_logp_error']>=math.log(1.2) or q['max_abs_logp_error']<1.e-5,
                    'unexplained missing gradient signal')
            lost+=n-q['nonzero']
        if q['nonzero']:
            i=lo+q['row']
            k=q['col']
            require(m[i,k] and q['old']==b['old_log_probs'][i,k].item() and
                    q['adv']==b['advantages'][i,k].item() and q['bonus']==b['tips_bonus'][i,k].item(),
                    'microbatch coordinates')
            ratio=math.exp(q['logp']-q['old'])
            def expected(a):
                if (ratio>1.2 and a>0) or (ratio<.8 and a<0):return 0.
                return -a*ratio/int(m[lo:lo+2].sum())/20
            for actual,adv in [(q['grad'],q['adv']),(q['control'],q['adv']-q['bonus'])]:
                require(math.isclose(actual,expected(adv),rel_tol=2.e-5,abs_tol=1.e-10),'wrong dL/dlogp')
            checked+=1
    changed=sum(q['nonzero'] for q in p)
    require(checked>0 and changed+lost==x['affected_tokens'] and
            changed>=.99*x['affected_tokens'] and x['actor']['actor/pg_clipfrac']<.01 and
            x['actor']['actor/old_abs_error']<=.1,'unexpected clipping or alignment')
    return dict(retained=retained,checked=checked,changed=changed,support=x['affected_tokens'],
                missing=lost,logp_abs_micro_mean=x['actor']['actor/old_abs_error'],
                clip_fraction=x['actor']['actor/pg_clipfrac'])

def evidence(run):
    r=checked_run(run)
    check_assets()
    cfg=load(r/'config.json')
    c=load(r/'resolved.json')
    require(cfg['mode']=='verification' and cfg['updates']==3 and cfg['alpha']==ALPHA and
            cfg['refresh']==200 and cfg['rehearsal_at']==2,'verification settings')
    a=c['actor_rollout_ref']
    require(Path(a['model']['path'])==BASE and a['actor']['ppo_mini_batch_size']==320 and
            a['actor']['ppo_micro_batch_size']==16 and a['rollout']['n_agent']==5 and
            c['data']['train_batch_size']==64 and c['data']['val_files'] is None and
            c['trainer']['n_gpus_per_node']==8,'official batch and training set')
    require(not (r/'STOP_REASON.json').exists() and not (r/'tool_failures.jsonl').exists(),'earlier fault')
    retriever=r.parent/('retriever_'+r.name)
    require(load(retriever/'progress.json')['stage']=='awaiting_evidence_check' and
            not (retriever/'dense_cpu_failure.json').exists(),'retriever did not survive resource test')
    host_trace=[]
    phases=sorted((r/'attempts').iterdir())
    require(len(phases)==2,'two separate Ray sessions expected')
    attempts=[]
    for phase,first,last in zip(phases,[0,2],[2,3]):
        start=load(phase/'start.json')
        end=load(phase/'end.json')
        require(start['resume']==first and end['actual_updates']==last and end['status']=='success','wrong transaction range')
        log=(phase/'train.log').read_text(errors='replace')
        host_trace.extend(map(int,re.findall(r'"cgroup_bytes":\s*(\d+)',log)))
        counts=collections.Counter(re.findall(r'TIPS_VLLM_SYNC_OK (\d+) dtensor',log))
        require(set(counts)==set(map(str,range(8))) and min(counts.values())>=last-first,'vLLM synchronization missing')
        require(log.count('E4_PARAM_GRAD_OPTIMIZER_OFFLOAD_VERIFIED')==8*(last-first),'offload evidence')
        require('Traceback (most recent call last)' not in log and 'CUDA out of memory' not in log,'fatal worker exception')
        if first:
            evicted=re.findall(r'TIPS_RELEASED_RESTORE_CACHE (\d+) (\d+)',log)
            require(sorted(int(i[0]) for i in evicted)==list(range(8)) and
                    sum(int(i[1]) for i in evicted)>34*2**30,'missing cache release')
            loaded=re.findall(r'TIPS_RESTORE_VERIFIED (\d+) 2 (\d+) (\d+)',log)
            require(sorted(int(i[0]) for i in loaded)==list(range(8)) and all(x==y=='37' for _,x,y in loaded),'restored rank state')
        attempts.append(dict(id=phase.name,resume=first,updated_through=last,seconds=end['elapsed'],syncs=counts))
    restored=load(r/'restored_2.json')
    require(restored['commit_sha']==sha(r/'checkpoints/2/commit.json') and restored['ranks']==list(range(8))
            and restored['teacher']==2 and restored['next_offset']==128 and restored['alpha']==ALPHA,'restart receipt')
    exp=r/'exports/2'
    src=load(exp/'source.json')
    require(src['step']==2 and src['source']=='updated_actor' and src['config']==sha(r/'config.json')
            and any(name.endswith('.safetensors') for name in src['files']),'snapshot identity')
    checkpoint=[]
    for k in [2,3]:
        folder=r/'checkpoints'/str(k)
        md=load(folder/'commit.json')
        require(md['step']==k and md['teacher']==2 and md['alpha']==ALPHA and
                md['teacher_sha']==sha(exp/'source.json') and md['config']==sha(r/'config.json'),'teacher seal')
        require(sorted(row['rank'] for row in md['ranks'])==list(range(8)) and
                all(x['adam_steps']==[k] and x['size']==(folder/f"rank{x['rank']}.pt").stat().st_size for x in md['ranks']),'checkpoint rank layout')
        drv=read_blob(folder/'driver.pt',md['driver'])
        if k==2:order=drv['order']
        else:require(drv['order']==order,'sampler changed')
        checkpoint.append(dict(step=k,bytes=sum(x['size'] for x in md['ranks']),sha256=sha(folder/'commit.json')))
    require(len(set(order))==len(order)==192,'verification dataset size')
    packing=load(r/'packing_check.json')
    require(packing['passed'] and len(packing['tests'])>=2,'missing independent packing replay')
    probes=[json.loads(l) for p in sorted(r.glob('probe_rank*.jsonl')) for l in p.read_text().splitlines()]
    seen=set()
    steps=[]
    for step in range(1,4):
        x=load(r/'transactions'/f'{step}.json')
        worker=x['actor']
        v=2 if step==3 else 0
        source=exp if v else BASE
        digest=sha(source/('source.json' if v else 'download_manifest.json'))
        require(x['teacher']['version']==v and Path(x['teacher']['source'])==source and
                x['teacher']['source_sha']==digest and x['teacher']['forward_count']>0,'teacher scored with wrong source')
        require((x['status'],x['actual_updates'],x['prompts'],x['trajectories'],x['alpha'])==
                ('updated',step,64,320,ALPHA),'batch or step')
        require(0<worker['actor/grad_norm'] and worker['actor/optimizer_steps_this_batch']==1 and
                worker['actor/adam_step']==step and all(map(math.isfinite,worker.values())),'gradient, Adam or loss')
        require((worker['actor/param_probe_delta']>0 and worker['actor/lr_used']>0) if step>=2 else
                (worker['actor/param_probe_delta']==0 and worker['actor/lr_used']==0),'expected warmup and parameter change')
        require(not x['alerts'] and x['queries']>0 and x['tool_failures']==0,'abnormal sampling or signal')
        p=[q for q in probes if q['step']==step]
        require(len(p)==160 and sum(q['nonzero'] for q in p)>0 and not any(q['excluded_nonzero'] for q in p),'gradient mask')
        rows=load(r/'turns'/f'{step}.json')
        uid=[row['uid'] for row in rows]
        require(not seen.intersection(uid) and len(set(uid))==64 and all(uid.count(k)==5 for k in set(uid)),'grouping/replay')
        seen.update(uid)
        require(all(row['trajectory_id'].split(':')[-1]=='train_'+str(row['uid']) for row in rows),'train split or ID')
        b=torch.load(r/f'tensors_{step}.pt',weights_only=True,map_location='cpu')
        require(all(torch.isfinite(t).all() for t in b.values()),'nonfinite tensor')
        width=b['responses'].size(1)
        mask=b['info_mask'][:,-width:]
        obs=~mask.bool() & b['attention_mask'][:,-width:].bool()
        require(obs.any() and not b['tips_bonus'][obs].any() and not b['advantages'][obs].any() and
                not b['tips_process'][obs].any(),'tool tokens')
        checked,_=assign(b['token_level_scores'],mask,uid,[row['events'] for row in rows],[row['phi'] for row in rows],ALPHA)
        require(all(torch.equal(t,b[k]) for k,t in checked.items()),'credit recompute')
        alignment=micro_checks(rows,x,b,p,step)
        steps.append(dict(step=step,alignment=alignment,version=v,teacher_sha=digest,teacher_seconds=x['teacher_wall_s'],
                   teacher_peak_reserved_gib=x['teacher']['peak']['reserved']/2**30,
                   em=x['em']['mean'],queries=x['queries'],valid_query_ratio=x['valid_query_ratio'],
                   answer_rate=x['answer_rate'],zero_search=x['zero_search_fraction'],grad_norm=worker['actor/grad_norm'],
                   parameter_probe=worker['actor/param_probe_delta'],changed=sum(q['nonzero'] for q in p),
                   obs=int(obs.sum()),tool_gradient_nonzero=0,max_logp_error=max(q['max_abs_logp_error'] for q in p),
                   delta=x['delta'],timings=x['timings'],checkpoint_s=x.get('checkpoint_s'),export_s=x['export_s']))
    stats=[json.loads(l) for l in (r/'resources.jsonl').read_text().splitlines()]
    gpu=[load(p) for p in (r/'cuda').glob('*.json')]
    peaks={k:max(row[k] for row in stats)/2**30 for k in ['usage','working','cache','rss','shmem']}
    peaks.update(host_trace_gib=max(host_trace)/2**30,guard_limit_gib=224,service_survived=True)
    peaks.update(cpu_cores=max(row['cpu_cores'] for row in stats),gpu_allocated=max(x['peak_allocated_bytes'] for x in gpu)/2**30,
                 gpu_reserved=max(x['peak_reserved_bytes'] for x in gpu)/2**30,fail_delta=stats[-1]['failcnt']-stats[0]['failcnt'])
    require(len(gpu)>=16 and peaks['fail_delta']==0 and peaks['gpu_reserved']<20 and peaks['working']<224,'quota or missing GPU peaks')
    evidence=dict(passed=True,run_id=r.name,commit=cfg['commit'],assets=cfg['assets'],steps=steps,
                  phases=attempts,checkpoints=checkpoint,peaks=peaks,distinct_prompts=len(seen),time=time.time(),
                  packing=packing,tests=dict(real_batch=True,snapshot_switch=True,independent_resume=True))
    dump(r/'verification.json',evidence)
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':
    evidence(ROOT/'runs'/sys.argv[1])
