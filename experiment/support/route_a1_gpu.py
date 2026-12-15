"""Write actual process CUDA allocator statistics; keep platform vGPU limits intact."""
import json,os,time
from pathlib import Path
def trace(phase):
    target=os.getenv('SEARCH_A1_GPU_TRACE_DIR')
    if not target:return
    import torch
    if not torch.cuda.is_initialized():return
    device=torch.cuda.current_device()
    visible=os.getenv('CUDA_VISIBLE_DEVICES','').split(',')
    logical=visible[device] if device<len(visible) else str(device)
    path=Path(target)/f'worker_{os.getpid()}_gpu{logical}.json';path.parent.mkdir(parents=True,exist_ok=True)
    prior={}
    if path.exists():
        try:prior=json.loads(path.read_text())
        except Exception:pass
    report={'pid':os.getpid(),'logical_gpu':logical,'phase':phase,'timestamp_unix':time.time(),
        'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),
        'peak_allocated_bytes':max(prior.get('peak_allocated_bytes',0),torch.cuda.max_memory_allocated()),
        'peak_reserved_bytes':max(prior.get('peak_reserved_bytes',0),torch.cuda.max_memory_reserved())}
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(report)+'\n');temp.replace(path)
    print('A1_CUDA_PROCESS_METRICS',json.dumps(report),flush=True)
