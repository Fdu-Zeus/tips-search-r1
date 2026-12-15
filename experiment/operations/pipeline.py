"""One verified experiment, no retry, with final-checkpoint-only NQ evaluation."""
import os,sys,re,subprocess,shutil,json,time,traceback
from pathlib import Path
from run import check_assets,free_gpus,git_version
from serve import start_service,health,close
from results import (ROOT,read,write,require,sha,evaldir,evaluation,OLD,summarize,compare,phase_stats)
from tips.limits import ALPHA
from tips.lineage import FIRST,PARENT,CHILD,CUT,CHILD_ID,ensure,no_unresolved_updates
from ranks import save as rank_stats
from throughput import performance

def git(*args):
    env=dict(os.environ,GIT_CONFIG_GLOBAL='/dev/null',GIT_CONFIG_NOSYSTEM='1')
    return subprocess.check_output(['git',*args],env=env,text=True).strip()

def final_check(r,rows,code):
    require(len(rows)==1005 and not (r/'STOP_REASON.json').exists() and
        not (r/'tool_failures.jsonl').exists(),'not all updates succeeded')
    require(git_version()==code==read(r/'config.json')['commit'],'changing source')
    require(len(list((r/'transactions').glob('*.json')))==1005,'extra transactions')
    require(read(r/'latest.json')['step']==1005,'last update')
    for i,x in enumerate(rows,1):
        require(x['step']==x['actual_updates']==x['actor']['actor/adam_step']==i and x['prompts']==64 and
                x['trajectories']==320 and x['alpha']==ALPHA and x['teacher']['version']==(i-1)//200*200
                and x['next_teacher']==i//200*200 and not x.get('stop_reason'),'incomplete schedule')
        if i%50==0 or i%335==0:
            md=read((FIRST if i<=100 else PARENT if i<CUT else r)/'checkpoints'/str(i)/'commit.json')
            require(md['step']==i and md['teacher']==x['next_teacher'] and
                    sorted(u['rank'] for u in md['ranks'])==list(range(8)),'checkpoint mismatch')
    no_unresolved_updates(r,1005)
    for x in rows[CUT:]:
        require('contrast_groups' in x and (r/f"performance/after_adam_{x['step']}.json").exists(),
                'missing eight-rank record')
    for step in (CUT+1,CUT+2):
        receipt=read(r/'performance'/f'validated_{step}.json')
        require(receipt['step']==step and receipt['before_optimizer'] and len(receipt['ranks'])==8,
                'missing probability audit')
    require(read(r/'exports/1005/source.json')['step']==1005,'final export')

def idle():
    for _ in range(60):
        for gpu in ('7','6'):
            if not subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid',
                    '--format=csv,noheader'],text=True).strip():return gpu
        time.sleep(5)
    raise RuntimeError('no available evaluation GPU')

def continue_training(code):
    from bridge import fresh,prepare,SERVICE,REPORT,HANDOFF,check_code
    require(code==check_code(),'continuation code changed')
    free_gpus()
    fresh()
    fid,r,d,report=CHILD_ID,CHILD,SERVICE,REPORT
    report.mkdir(parents=True)
    service=trainer=None
    rows=[]
    def note(stage,**extras):
        event=dict(run_id=fid,time=time.time(),stage=stage,pid=os.getpid(),completed=len(rows),**extras)
        print(json.dumps(event),flush=True)
        write(report/'status.json',event)
        with (report/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    def collect():
        while len(rows)<1005:
            path=r/'transactions'/f'{len(rows)+1}.json'
            if not path.is_file():break
            try:x=read(path)
            except json.JSONDecodeError:break # pending sentinel may still be written
            if x['status']!='updated' or 'next_teacher' not in x:break
            if (x['step']%50==0 or x['step']%335==0) and 'checkpoint_s' not in x:break
            rows.append(x)
            note('training',latest=phase_stats([x]),teacher=x['teacher']['version'],trainer=trainer.pid)
            if len(rows)%25==0 or len(rows) in (601,602,603,608,610,801,802,1001,1002):
                summarize(r,rows)
                rank_stats(r,r/'analysis')
                performance(r,len(rows))
    try:
        note('importing_committed_checkpoint',source=PARENT.name,checkpoint=CUT)
        prepare(code)
        rows.extend(read(r/f'transactions/{i}.json') for i in range(1,CUT+1))
        free_gpus()
        d.mkdir()
        note('loading_retriever',commit=code)
        service=start_service(d)
        (d/'pid').write_text(str(service.pid))
        for _ in range(1800):
            if service.poll() is not None:raise RuntimeError('retriever failed to start')
            if (d/'dense_cpu_ready.json').exists():
                time.sleep(2)
                live=health()
                require(live['pid']==service.pid and live['replay']['passed'] and live['replay']['serial_parallel_identical']
                        and live['replay']['queries']==280 and live['replay']['documents']==840
                        and live['replay']==read(d/'retrieval_validation.json'),'retrieval replay')
                note('validated_retrieval',service=service.pid,replay=live['replay'])
                for name in ('mirror.json','retrieval_validation.json','dense_cpu_ready.json'):
                    shutil.copyfile(d/name,r/'provenance'/name)
                break
            time.sleep(1)
        else:raise TimeoutError('retriever start')
        trainer=subprocess.Popen([sys.executable,'-Bu','run.py','formal',fid,'--service',d.name,'--resume',str(CUT)],
            cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TIPS_FORMAL_APPROVAL=fid),
            stdin=subprocess.DEVNULL)
        note('restoring_checkpoint',trainer=trainer.pid,service=service.pid,checkpoint=CUT)
        # Hard correctness checks and stop rules run synchronously in the trainer.
        # Analysis I/O issues must not interrupt an in-flight optimizer transaction.
        while trainer.poll() is None:
            try:
                collect()
            except Exception:
                traceback.print_exc()
            time.sleep(10)
        collect()
        if trainer.returncode:
            raise RuntimeError('training stopped, exit code '+str(trainer.returncode))
        final_check(r,rows,code)
        note('trained',checkpoint_sha=sha(r/'checkpoints/1005/commit.json'))
        summary=summarize(r,rows)
        rank_stats(r,r/'analysis')
        performance(r,len(rows))
        check_assets()
        require(service.poll() is None and health()['pid']==service.pid,'retriever unavailable')
        gpu=idle()
        note('evaluating_final_480',gpu=gpu)
        env=dict(os.environ,TIPS_EVAL_APPROVAL='approved-480',TIPS_EVAL_GPU=gpu,
                 SEARCH_A1_GPU_TRACE_DIR=str(report/'eval_cuda'),TIPS_RUN=str(report))
        with (report/'evaluation.log').open('x') as log:
            subprocess.run(['bash','evaluate.sh',fid,fid],check=True,cwd=ROOT,env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        note('comparing')
        stats=compare(r,summary)
        note('completed',results=str(r/'analysis/REPORT.md'),paired=stats)
    except BaseException as e:
        traceback.print_exc()
        if trainer is not None and trainer.poll() is None:
            trainer.wait()
        stop=r/'STOP_REASON.json'
        reason=read(stop).get('stop_reason') if stop.exists() else str(e)[:450]
        note('stopped',reason=reason,automatic_retries=0)
        if rows and (r/'resources.jsonl').is_file():summarize(r,rows)
        raise
    finally:
        if service:close(service)

if __name__=='__main__':raise SystemExit('Use the guarded operations/cutover.py entry point only.')
