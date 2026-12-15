"""Short identical-work hardware diagnostic in the exclusive handoff gap.
No model, distributed initialization, training state or decoding RNG is involved.
"""
import json,subprocess,time,sys,statistics
from pathlib import Path

def device_samples():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,clocks.sm',
        '--format=csv,noheader,nounits'],text=True)
    return [r.split(', ') for r in raw.strip().splitlines()]

def profile():
    idle=[device_samples()]
    time.sleep(1)
    idle.append(device_samples())
    import torch
    if torch.cuda.device_count()!=8:raise ValueError('unexpected allocation')
    contexts=[]
    for i in range(8):
        with torch.cuda.device(i):
            a=torch.full((4096,4096),.03125,device='cuda',dtype=torch.bfloat16)
            b=torch.full_like(a,.0625)
            c=torch.empty_like(a)
            for j in range(12):torch.mm(a,b,out=c)
            torch.cuda.synchronize()
            contexts.append((a,b,c))
    elapsed=[[] for _ in contexts]
    for repeat in range(5):
        timers={}
        for k in range(8):
            i=(k+3*repeat)%8
            with torch.cuda.device(i):
                a,b,c=contexts[i]
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for j in range(192):torch.mm(a,b,out=c)
                end.record()
                timers[i]=start,end
        for i,(a,b) in timers.items():
            b.synchronize()
            elapsed[i].append(a.elapsed_time(b))
            if contexts[i][-1][0,0].item()!=8:raise ValueError('invalid GEMM output')
    med=[statistics.median(r) for r in elapsed]
    others=statistics.median(med[i] for i in [0,1,4,5,6,7])
    return dict(n=4096,dtype='bf16',matmuls=192,repeats=5,idle_device_counters=idle,
                elapsed_ms=elapsed,median_ms=med,relative_to_other_six=[x/others for x in med],
                note='Per-rank compute comparison only. Shared physical counters do not prove the cause.')
if __name__=='__main__':print(json.dumps(profile()),flush=True)
