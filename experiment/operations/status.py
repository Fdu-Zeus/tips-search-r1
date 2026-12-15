"""Compact read-only progress query. Run at the experiment root after sourcing env.sh."""
from datetime import datetime,timezone,timedelta
import json,os,sys,time,re
from results import ROOT,read,phase_stats,evaldir,require
ZONE=timezone(timedelta(hours=8))

def local(t):
    return datetime.fromtimestamp(t,ZONE).strftime('%Y-%m-%d %H:%M:%S')

def tail(file,cap=8192):
    with file.open('rb') as stream:
        stream.seek(max(0,file.stat().st_size-cap))
        return stream.read().decode('utf-8',errors='replace').splitlines()

def status(name):
    require(re.fullmatch('tips_grpo_b64_[A-Za-z0-9_-]+',name),'run name')
    r=ROOT/'runs'/name
    report=ROOT/'reports/operations'/name
    event=read(report/'status.json')
    print(local(time.time()),name,'stage',event['stage'],'as of',local(event['time']))
    print('supervisor',event['pid'],'process present',os.path.exists('/proc/'+str(event['pid'])))
    if event.get('reason'):print('STOP',event['reason'])
    if not r.exists():return
    if (r/'STOP_REASON.json').is_file():
        print('STOP',read(r/'STOP_REASON.json').get('stop_reason'))
    if (r/'latest.json').is_file():
        latest=read(r/'latest.json')
        i=latest['step']
        w=[read(r/f'transactions/{j}.json') for j in range(max(1,i-24),i+1)]
        m=phase_stats(w)
        print('completed',i,'/1005','latest teacher',latest['teacher']['version'],
              'last update',local((r/'latest.json').stat().st_mtime),'next teacher',latest['next_teacher'])
        print('recent',json.dumps(m,default=str))
        print('last step','EM',latest['em']['mean'],'answer rate',latest['answer_rate'],
              'queries',latest['queries'],'valid fraction',latest['valid_query_ratio'],
              'zero-search',latest['zero_search_fraction'],'grad',latest['actor']['actor/grad_norm'],
              'parameter change',latest['actor']['actor/param_probe_delta'],'flags',latest['alerts'])
        w=[x for x in w if x['step']>=603]
        if len(w)>1 and i<1005 and event['stage']=='training':
            elapsed=(r/f'transactions/{i}.json').stat().st_mtime-(r/f'transactions/{w[0]["step"]}.json').stat().st_mtime
            print('recent seconds/update',round(elapsed/(len(w)-1),2),'rough remaining hours',
                  round((1005-i)*elapsed/(len(w)-1)/3600,2))
    ck=[int(f.parent.name) for f in (r/'checkpoints').glob('*/commit.json') if f.parent.name.isdecimal()]
    if ck:print('committed checkpoints',len(ck),'latest',max(ck))
    if (r/'resources.jsonl').is_file():
        lines=tail(r/'resources.jsonl')
        if lines:
            try:x=json.loads(lines[-1])
            except ValueError:x=json.loads(lines[-2])
            gpu=[read(p) for p in (r/'cuda').glob('*.json')]
            print('last working GiB',round(x['working']/2**30,1),'failcnt',x['failcnt'],
                'peak allocator reserved GiB',round(max((g['peak_reserved_bytes'] for g in gpu),default=0)/2**30,3))
    logs=sorted(r.glob('attempts/*/train.log'))
    if logs and event['stage'] not in ('completed','comparing','trained','evaluating_final_480'):
        recent=tail(logs[-1])
        for l in recent[-2:]:print(l[:140])
    if (report/'evaluation.log').is_file():
        print('eval dir',evaldir(r).relative_to(ROOT))
        for l in tail(report/'evaluation.log')[-2:]:print(l[:140])
    if (r/'analysis/REPORT.md').is_file():
        print('report',r/'analysis/REPORT.md')

if __name__=='__main__':status(sys.argv[1])
