"""Launch the two fixed NQ evaluations on separate idle devices, using one local retriever."""
import json, os, subprocess, sys, time, traceback, urllib.request
from pathlib import Path
from datetime import datetime, timezone
from serve import health
from operations.results import evaluation, paired, read, sha, table, write, OLD, ROOT

task=Path(__file__).resolve().parent
tag=task.name
svc=ROOT/'runs'/tag
def note(event,**extra):
    d=dict(time=datetime.now(timezone.utc).isoformat(),event=event,**extra)
    with (task/'events.jsonl').open('a') as f: print(json.dumps(d),file=f)
    print(d,flush=True)
def require(condition,msg):
    if not condition: raise RuntimeError(msg)
def gpu_free(g):
    return not subprocess.check_output(['nvidia-smi','-i',g,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
def output(i):
    return ROOT/'evaluation'/f'search_a1_deterministic_step{i}_budget2_{tag}'
def archive(i):
    left,new=evaluation(output(i))
    old_path=OLD.parent/OLD.name.replace('step1005','step'+str(i))
    right,old=evaluation(old_path)
    require(old['sha256']['trajectories.jsonl']=={335:'b4901e476b6b0247d1d0f79b674ca5a190c970cce4e87c3b297765bffe1bd103',670:'ddcf5985ac74c0fe5190e73df0c2a81f315683dd204579c1666e55628b861e4d'}[i],'baseline changed')
    require(read(output(i)/'manifest.json')['checkpoint_metadata_unchanged'],'checkpoint modified')
    require(new['config']==old['config']==read(ROOT/'runs/tips_grpo_b64_20261214_c600/analysis/comparison.json')['tips']['config'],'config differs')
    pairs,stats=paired(left,right)
    d=task/str(i)
    table(d/'paired_480.csv',pairs)
    write(d/'comparison.json',dict(tips=new,archived=old,paired=stats,config_differences={},
            sample_hash=sha(ROOT/'configs/eval480.json'),causal_inference=False))
    note('verified',step=i,pairs=stats,correct=new['metrics']['correct_count'])
def main():
    require(os.getenv('TIPS_EVAL_APPROVAL')=='approved-480' and not (task/'events.jsonl').exists(),'unapproved or repeated')
    require(sha(ROOT/'support/evaluate_route_a1.py')=='77a21afa8ea542d606cc2caef4bf8671a6852a5442b6c32b207624a5d910faf9','original evaluator changed')
    service_pid=int((svc/'pid').read_text())
    note('waiting_for_retriever')
    started=time.monotonic()
    running={};queue=[335,670]
    try:
        while not (svc/'dense_cpu_ready.json').exists():
            require(time.monotonic()-started<2700 and Path('/proc',str(service_pid)).exists(),'service failed or timeout')
            time.sleep(4)
        for attempt in range(30):
            try: status=health();break
            except OSError: time.sleep(2)
        else: raise RuntimeError('retriever health')
        val=status['replay']
        require(status['pid']==service_pid and val['passed'] and val['serial_parallel_identical'] and val['queries']==280 and val['documents']==840 and val==read(svc/'retrieval_validation.json'),'retriever replay')
        note('ready',load_s=status['load_seconds'])
        started=time.monotonic()
        while queue or running:
            require(time.monotonic()-started<5400,'time budget exhausted')
            for gpu,(i,p) in list(running.items()):
                if p.poll() is not None:
                    del running[gpu]
                    note('finished',step=i,rc=p.returncode)
                    if not p.returncode: archive(i)
            for gpu in ('6','7'):
                if not queue or gpu in running or not gpu_free(gpu): continue
                i=queue.pop(0)
                checkpoint=(ROOT.parent/'tips_search_r1_perf/runs/tips_grpo_b64_20261213_c100' if i==335 else ROOT/'runs/tips_grpo_b64_20261214_c600')/'exports'/str(i)
                d=task/str(i); d.mkdir()
                require(not output(i).exists(),'refusing overwrite')
                require(health()['pid']==service_pid,'service changed')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TIPS_RUN=str(d),SEARCH_A1_GPU_TRACE_DIR=str(d/'eval_cuda'))
                with (task/f'{i}.log').open('x') as log:
                    p=subprocess.Popen([sys.executable,'-Bu',str(task/'evaluate_intermediate.py'),'--phase','a1','--step',str(i),'--budget','2','--obs','512','--tag',tag,'--checkpoint',str(checkpoint)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                note('started',step=i,gpu=gpu)
                running[gpu]=(i,p)
            if queue or running:time.sleep(4)
        require(all((task/str(i)/'comparison.json').is_file() for i in (335,670)),'evaluation incomplete')
        note('completed')
    finally:
        for i,p in running.values():
            p.wait(timeout=3600)
        if int((svc/'pid').read_text())==service_pid: (svc/'STOP').touch(exist_ok=False)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        traceback.print_exc()
        note('stopped',cause=str(exc)[:180])
        raise
