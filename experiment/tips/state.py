"""Same-world FSDP flat-shard resume. Only committed, self-produced checkpoints."""
import hashlib
import json
import os
import random
from pathlib import Path
import time
import torch
import numpy as np
from pin import sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'shared/models/Qwen2.5-3B'


def dump(path,value):
    path=Path(path)
    tmp=path.with_suffix('.partial')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None)


def restore_rng(x):
    random.setstate(x['python'])
    np.random.set_state(x['numpy'])
    torch.set_rng_state(x['cpu'])
    if x['gpu'] is not None:
        torch.cuda.set_rng_state(x['gpu'])


def checked_run(run):
    p=Path(run).resolve()
    if p.parent!=ROOT/'runs' or not (p/'config.json').is_file():
        raise ValueError('invalid isolated run')
    return p


def release_cached_run_file(p):
    """Hint only. No truncation, unlink or global cache changes. Never touch shared assets."""
    path=Path(p).resolve(strict=True)
    checked_run(path.parents[2])
    if path.parents[1].name not in ('checkpoints','exports') or path.suffix not in ('.pt','.safetensors'):
        raise ValueError('unexpected run file')
    with path.open('rb') as fp:
        os.posix_fadvise(fp.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    return path.stat().st_size


def release_export_cache(path):
    n=sum(release_cached_run_file(f) for f in path.glob('*.safetensors'))
    print('TIPS_RELEASED_SNAPSHOT_CACHE',path.name,n,flush=True)


def release_restored_cache(worker):
    path=getattr(worker,'_tips_checkpoint_file',None)
    if path is None:return
    # The Adam moments formerly referenced a read-only mapping of this rank's file.
    # Wait for their first transfer to GPU before advising eviction of host pages.
    torch.cuda.current_stream().synchronize()
    n=release_cached_run_file(path)
    del worker._tips_checkpoint_file
    print('TIPS_RELEASED_RESTORE_CACHE',worker.rank,n,flush=True)


def export(run,step,group):
    out=checked_run(run)/'exports'/str(step)
    stage=out.with_suffix('.partial')
    stage.mkdir(parents=True,exist_ok=False)
    group.save_checkpoint(str(stage),None)
    files={p.name:sha(p) for p in stage.iterdir() if p.is_file()}
    if not any(k.endswith('.safetensors') for k in files) or 'config.json' not in files:
        raise ValueError('missing HF export')
    dump(stage/'source.json',dict(step=step,source='updated_actor',files=files,config=sha(run/'config.json')))
    stage.rename(out)
    from tips.limits import refresh_interval
    if step%refresh_interval(load(run/'config.json'))!=0:
        release_export_cache(out)


def verify_export(run,step):
    p=checked_run(run)/'exports'/str(step)
    x=load(p/'source.json')
    from tips.lineage import snapshot_config
    if (step<=0 or x['source']!='updated_actor' or x['step']!=step or
        x['config']!=snapshot_config(run,step) or
        x['files']!={f.name:sha(f) for f in p.iterdir() if f.name!='source.json' and f.is_file()}):
        raise ValueError('teacher source or digest mismatch')
    return p


def save_blob(obj,p):
    with p.open('xb') as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    digest=sha(p)
    with p.open('rb') as f:
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    return digest


def read_blob(p,digest):
    if sha(p)!=digest:
        raise ValueError('checkpoint digest mismatch')
    # Trusted, owner-only local run. NumPy and Python RNG tuples require pickle.
    return torch.load(p,map_location='cpu',weights_only=False,mmap=True)


def worker_state(worker,path,step,digests=None):
    """Save/load the local flat parameters in place, keeping FSDP aliasing intact."""
    rank=worker.rank
    p=Path(path)/f'rank{rank}.pt'
    model=worker.actor_module_fsdp
    opt=worker.actor_optimizer
    sched=worker.actor_lr_scheduler
    sm=worker.rollout_sharding_manager
    params=dict(model.named_parameters())
    if digests is None:
        assert all(not p.is_cuda for p in params.values())
        assert sched.last_epoch==step and len(opt.state)>0
        obj=dict(step=step,rank=rank,world=worker.world_size,params={n:p.detach() for n,p in params.items()},
                 optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng(),
                 generation=sm.gen_random_states,training=sm.torch_random_states)
        return dict(rank=rank,digest=save_blob(obj,p),size=p.stat().st_size,
                    adam_steps=sorted({int(x['step']) for x in opt.state.values() if 'step' in x}))
    from verl.utils.fsdp_utils import offload_fsdp_param_and_grad
    offload_fsdp_param_and_grad(model,offload_grad=True)
    obj=read_blob(p,digests[str(rank)])
    if (obj['step'],obj['rank'],obj['world'])!=(step,rank,worker.world_size) or params.keys()!=obj['params'].keys():
        raise ValueError('rank/step/layout mismatch')
    with torch.no_grad():
        for name,param in params.items():
            v=obj['params'][name]
            if param.shape!=v.shape or param.dtype!=v.dtype:
                raise ValueError(name)
            param.copy_(v)
    opt.load_state_dict(obj['optimizer'])
    sched.load_state_dict(obj['scheduler'])
    sm.gen_random_states=obj['generation']
    sm.torch_random_states=obj['training']
    restore_rng(obj['rng'])
    assert sched.last_epoch==step
    if not all(torch.equal(p.detach(),obj['params'][n]) for n,p in params.items()):
        raise RuntimeError('actor mismatch after restore')
    restored=opt.state_dict()
    if restored['param_groups']!=obj['optimizer']['param_groups'] or set(restored['state'])!=set(obj['optimizer']['state']):
        raise RuntimeError('optimizer group mismatch')
    for k,state in restored['state'].items():
        for key in ['step','exp_avg','exp_avg_sq']:
            if not torch.equal(state[key],obj['optimizer']['state'][k][key]):
                raise RuntimeError('optimizer moment mismatch')
    if sched.state_dict()!=obj['scheduler'] or not torch.equal(torch.get_rng_state(),obj['rng']['cpu']):
        raise RuntimeError('scheduler or CPU random state mismatch')
    if obj['rng']['gpu'] is not None and not torch.equal(torch.cuda.get_rng_state(),obj['rng']['gpu']):
        raise RuntimeError('CUDA random state mismatch')
    if not torch.equal(sm.gen_random_states,obj['generation']):raise RuntimeError('rollout RNG mismatch')
    worker._tips_checkpoint_file=p
    print('TIPS_RESTORE_VERIFIED',rank,step,len(params),len(opt.state),flush=True)
    return rank


def commit(run,group,step,teacher,alpha,order):
    out=run/'checkpoints'/str(step)
    stage=out.with_suffix('.partial')
    stage.mkdir(parents=True,exist_ok=False)
    ranks=group.tips_state(str(stage),step)
    assert sorted(x['rank'] for x in ranks)==list(range(8))
    assert all(x['adam_steps']==[step] for x in ranks),ranks
    driver=save_blob(dict(rng=rng(),order=order),stage/'driver.pt')
    dump(stage/'commit.json',dict(step=step,teacher=teacher,alpha=alpha,config=sha(run/'config.json'),
        ranks=ranks,driver=driver,teacher_sha=sha(run/'exports'/str(teacher)/'source.json') if teacher else sha(ROOT/'configs/assets.lock.json')))
    stage.rename(out)
    return sum(x['size'] for x in ranks)


def resume(run,group,step):
    p=run/'checkpoints'/str(step)
    md=load(p/'commit.json')
    expected=sha(run/'config.json')
    if (run/'provenance/lineage.json').is_file():
        from tips.lineage import source_config
        expected=source_config(run,step,expected)
    if md['step']!=step or md['config']!=expected or step>=load(run/'config.json')['updates']:
        raise ValueError('incompatible resume')
    if any(int(x.stem)>step for x in (run/'transactions').glob('*.json')):
        raise ValueError('newer or unresolved update exists; no implicit replay')
    teacher=md['teacher']
    source=verify_export(run,teacher)/'source.json' if teacher else ROOT/'configs/assets.lock.json'
    from tips.limits import refresh_interval
    cfg=load(run/'config.json')
    interval=refresh_interval(cfg)
    assert md['alpha']==cfg['alpha'] and md['teacher_sha']==sha(source) and teacher==interval*(step//interval)
    if teacher:
        release_export_cache(source.parent)
    ranks=group.tips_state(str(p),step,{str(x['rank']):x['digest'] for x in md['ranks']})
    assert sorted(ranks)==list(range(8))
    obj=read_blob(p/'driver.pt',md['driver'])
    restore_rng(obj['rng'])
    dump(run/f'restored_{step}.json',dict(step=step,commit_sha=sha(p/'commit.json'),ranks=sorted(ranks),
        teacher=teacher,alpha=md['alpha'],driver_sha=md['driver'],next_offset=step*cfg['prompts']))
    return obj['order'],md['alpha']
