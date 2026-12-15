"""Report observed stragglers. No remapping of sampling streams or device allocation."""
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from results import ROOT,read,write,table

def old_samples(run):
    # Complete measurements only. Use transaction mtimes as the step boundaries.
    logs=sorted(run.glob('attempts/*/train.log'))
    data=defaultdict(list)
    end=read(run/'latest.json')['step']
    ts={i:(run/f'transactions/{i}.json').stat().st_mtime for i in range(1,end+1)}
    for log in logs:
        with log.open('rb') as inp:
            for line in inp:
                if b'A1_CUDA_PROCESS_METRICS {' not in line:continue
                try:
                    row=json.loads(b'{'+line.split(b'A1_CUDA_PROCESS_METRICS {',1)[-1])
                    if row['phase'] in ('After entering rollout sharding manager','After rollout generation'):
                        data[int(row['logical_gpu'])].append((row['timestamp_unix'],row['phase']))
                except (KeyError,ValueError):continue
    for i in range(2,end+1):
        step=[]
        for rank in range(8):
            obs=[(t,k) for t,k in data[rank] if ts[i-1]<t<=ts[i]]
            if len(obs)!=6 or any(k!=('After entering rollout sharding manager' if j%2==0
                                      else 'After rollout generation') for j,(_,k) in enumerate(obs)):break
            step.append([dict(gen_end=obs[2*j+1][0],gen_s=obs[2*j+1][0]-obs[2*j][0]) for j in range(3)])
        if len(step)==8:yield i,step

def new_samples(run):
    data=defaultdict(lambda:defaultdict(list))
    for p in (run/'performance').glob('rank*.jsonl'):
        with p.open() as f:
            for line in f:
                if not line.endswith('\n'):continue
                x=json.loads(line)
                if x['kind']=='turn':data[x['step']][x['rank']].append(x)
    for i in sorted(data):
        step=[data[i][rank] for rank in range(8)]
        if len(set(map(len,step)))==1 and step[0]:
            yield i,step

def report(samples):
    records=[]
    for i,group in samples:
        for j,turn in enumerate(zip(*group)):
            slow=max(range(8),key=lambda g:turn[g]['gen_end'])
            for g,x in enumerate(turn):
                records.append(dict(step=i,turn=j,rank=g,seconds=x['gen_s'],
                                    last=g==slow,lag_s=turn[slow]['gen_end']-x['gen_end'],
                                    rows=x.get('rows'),tokens=x.get('tokens'),max_tokens=x.get('max_tokens'),
                                    post_s=x.get('post_s'),shadow_s=x.get('shadow_s')))
    if not records:return {},[]
    summary=dict(steps=sorted(set(x['step'] for x in records)),turns=len(records)//8,
                 last_counts=dict(Counter(x['rank'] for x in records if x['last'])),per_rank={})
    for g in range(8):
        xs=[x for x in records if x['rank']==g]
        d={k:mean(x[k] for x in xs) for k in ('seconds','lag_s','rows','tokens','max_tokens','post_s','shadow_s')
           if xs[0][k] is not None}
        d['mean_generation_s_per_step']=sum(x['seconds'] for x in xs)/len(summary['steps'])
        if d.get('tokens'):d['raw_tokens_per_second']=d['tokens']/d['seconds']
        summary['per_rank'][g]=d
    return summary,records

def save(run,out,old=False):
    samples=list(old_samples(run) if old else new_samples(run))
    summary,rows=report(samples)
    if not rows:raise RuntimeError('no complete eight-rank data')
    recent,_=report(samples[-15:])
    write(out/'rank_summary.json',dict(all=summary,recent=recent))
    table(out/'rank_times.csv',rows)
    return recent

if __name__=='__main__':
    if sys.argv[1]=='parent':
        run=ROOT.parent/'tips_search_r1/runs'/'tips_grpo_b64_20261212_v1'
        print(json.dumps(save(run,ROOT/'reports',True)))
    else:
        run=ROOT/'runs'/sys.argv[1]
        print(json.dumps(save(run,run/'analysis')))
