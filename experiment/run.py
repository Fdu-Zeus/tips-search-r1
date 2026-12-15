"""One explicit foreground invocation. Never schedule evaluations or follow-up training."""
import argparse,datetime,os,re,json,subprocess,sys,threading,time,uuid,socket
from pathlib import Path
from monitor import monitor,sample,GIB
from pin import ROOT,sha
from serve import start_service,health,close
from contextlib import contextmanager


def free_gpus():
    def query(q,fields):
        return subprocess.check_output(['nvidia-smi','--query-'+q+'='+fields,'--format=csv,noheader,nounits'],text=True).strip()
    cards=query('gpu','index,name,memory.total,memory.used').splitlines()
    tasks=query('compute-apps','pid,used_memory')
    if tasks or len(cards)!=8 or any('A100' not in s or int(s.split(',')[2])!=20480 or int(s.split(',')[3])>512 for s in cards):
        raise RuntimeError('GPU quota or occupancy changed')
    if sample()['working']>130*GIB:raise RuntimeError('insufficient RAM headroom')
    return cards


def check_assets():
    lock=json.loads((ROOT/'configs/assets.lock.json').read_text())
    for name,stat in lock['files'].items():
        p=ROOT.parent/name
        if p.stat().st_mtime_ns!=stat['mtime_ns'] or p.stat().st_size!=stat['bytes']:
            raise ValueError('pinned file changed '+name)
    return lock


def short_link(run,name):
    p=run/name
    p.mkdir(exist_ok=True)
    alias=Path('/tmp')/('ts'+uuid.uuid4().hex[:9])
    alias.symlink_to(p,target_is_directory=True)
    return alias


def git_version():
    env=dict(os.environ,GIT_CONFIG_GLOBAL='/dev/null',GIT_CONFIG_NOSYSTEM='1')
    def call(*args):
        return subprocess.check_output(['git',*args],env=env,text=True).strip()
    if call('status','--porcelain','--','vendor','support','tips','configs','tests','*.py','*.sh'):
        raise RuntimeError('uncommitted source')
    return call('rev-parse','HEAD')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','verification','formal','plan'])
    p.add_argument('run_id')
    p.add_argument('--resume',type=int,default=0)
    p.add_argument('--service')
    a=p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',a.run_id):raise ValueError('run_id')
    run=ROOT/'runs'/a.run_id
    fn=ROOT/'configs'/({'smoke':'smoke.json','verification':'verification.json'}.get(a.mode,'production.json'))
    cfg=json.loads(fn.read_text())
    if a.mode=='formal' and (cfg.get('approval')!='requires-verification' or
       os.environ.get('TIPS_FORMAL_APPROVAL')!=run.name or not cfg.get('alpha')):
        raise SystemExit('LOCKED: formal approval and fixed training-only alpha required')
    from tips.launch import resolve,guard
    from tips.state import dump,load
    if a.mode=='plan':
        print(json.dumps(resolve(run,cfg),indent=2))
        return
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('assertions required')
    if a.mode=='smoke' and a.resume: raise ValueError('no implicit smoke replay')
    if a.resume<0:raise ValueError('resume')
    if a.mode=='verification' and a.resume not in (0,2):raise ValueError('verification resume step')
    if a.mode=='formal' and not (ROOT/'reports/authorization'/f'{a.run_id}.json').is_file():
        raise PermissionError('missing passed preflight')
    until=2 if a.mode=='verification' and a.resume==0 else cfg['updates']
    from omegaconf import OmegaConf
    cards=free_gpus()
    lock=check_assets()
    cfg.update(run_id=run.name,commit=git_version(),assets=sha(ROOT/'configs/assets.lock.json'),
               revisions=lock['revisions'],python=sys.version)
    from tips.limits import approved
    approved(run,cfg)
    if a.resume:
        if cfg!=load(run/'config.json'):raise ValueError('resume config mismatch')
    else:
        run.mkdir(exist_ok=False)
        for name in ['logs','turns','transactions','cuda','checkpoints','exports']:
            (run/name).mkdir()
        dump(run/'config.json',cfg)
        dump(run/'resolved.json',resolve(run,cfg))
    os.environ.update(TIPS_RUN=str(run),TIPS_MODE=a.mode,TIPS_RESUME=str(a.resume))
    guard(OmegaConf.create(load(run/'resolved.json')))
    orig=run/'attempts'/str(time.time_ns())
    orig.mkdir(parents=True)
    stop=threading.Event()
    thread=threading.Thread(target=monitor,args=(run,stop))
    thread.start()
    service=None
    links=[]
    ts=time.time()
    try:
        if a.service:
            d=(ROOT/'runs'/a.service).resolve()
            assert d.parent==ROOT/'runs'
            live=health()
            assert live['pid']==int((d/'pid').read_text())
        else:
            service=start_service(orig)
            for _ in range(1200):
                if service.poll() is not None:raise RuntimeError('retriever exited')
                if (orig/'dense_cpu_ready.json').exists():
                    time.sleep(2)
                    break
                time.sleep(1)
            live=health()
            assert live['pid']==service.pid
        dump(orig/'start.json',dict(cards=cards,health=live,resume=a.resume,at=ts,resource=sample()))
        ray=short_link(orig,'ray')
        tmp=short_link(orig,'tmp')
        links=[ray,tmp]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',MASTER_PORT='29657',
            SEARCH_A1_GPU_TRACE_DIR=str(run/'cuda'),SEARCH_A1_RUN_NAME=run.name,
            RAY_TMPDIR=str(ray),TMPDIR=str(tmp),TMP=str(tmp),TEMP=str(tmp),
            RAY_worker_register_timeout_seconds='600',RAY_raylet_start_wait_time_s='300')
        with (orig/'train.log').open('x') as log:
            rc=subprocess.run([sys.executable,'-Bu','-m','tips.launch'],env=env,cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
        if rc:raise RuntimeError('trainer exit '+str(rc))
        for step in range(a.resume+1,until+1):
            rec=load(run/'transactions'/f'{step}.json')
            assert rec['status']=='updated' and rec['actual_updates']==step and rec['actor']['actor/adam_step']==step
        assert (run/'checkpoints'/str(until)/'commit.json').is_file()
        dump(orig/'end.json',dict(status='success',elapsed=time.time()-ts,actual_updates=until))
    except BaseException as exc:
        dump(orig/'failure.json',dict(reason=str(exc)[:350],elapsed=time.time()-ts,automatic_retries=0))
        raise
    finally:
        if service:close(service)
        stop.set()
        thread.join()
        for link in links:
            if link.is_symlink() and link.resolve().parent==orig:link.unlink()


if __name__=='__main__':main()
