"""Two separate trainer lifetimes, one isolated CPU retriever, no formal dispatch."""
import sys,os,subprocess,json,time,re,traceback
from pathlib import Path
from pin import ROOT
from serve import start_service,health,close
from run import check_assets,free_gpus

def main(name):
    assert re.fullmatch('verify_[A-Za-z0-9_-]+',name)
    r=ROOT/'runs'/name
    if r.exists():raise RuntimeError('independent preflight ID required')
    d=ROOT/'runs'/('retriever_'+name)
    d.mkdir(exist_ok=False)
    def note(stage):
        print(stage,time.time(),flush=True)
        p=d/'progress.tmp'
        p.write_text(json.dumps(dict(stage=stage,time=time.time(),pid=os.getpid())))
        p.replace(d/'progress.json')
    check_assets()
    free_gpus()
    service=None
    try:
        note('loading_cpu_retriever')
        service=start_service(d)
        (d/'pid').write_text(str(service.pid))
        for i in range(1800):
            if service.poll() is not None:raise RuntimeError('retriever exit')
            if (d/'dense_cpu_ready.json').exists():
                time.sleep(2)
                if health()['pid']!=service.pid:raise RuntimeError('wrong service')
                break
            time.sleep(1)
        else:raise TimeoutError('retriever start')
        for start,until in ((0,2),(2,3)):
            note('base' if not start else 'fresh_restart')
            result=subprocess.run([sys.executable,'-Bu','run.py','verification',name,
                '--service',d.name,'--resume',str(start)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
            if result.returncode:raise RuntimeError('verification failed at resume='+str(start))
            if service.poll() is not None:raise RuntimeError('service unavailable')
            tx=json.loads((r/'transactions'/f'{until}.json').read_text())
            if tx['actor']['actor/param_probe_delta']<=0 or not tx['actor']['actor/tips_pg_change']>0:
                raise RuntimeError('no update evidence')
            if not (r/'checkpoints'/str(until)/'commit.json').exists():raise RuntimeError('no durable checkpoint')
            if not start:
                note('step_2_saved')
                time.sleep(10)
        note('awaiting_evidence_check')
    except BaseException:
        note('failed')
        raise
    finally:
        if service:close(service)


if __name__=='__main__':main(sys.argv[1])
