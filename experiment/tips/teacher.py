"""Local teacher only. Causal scoring in token space, with no generation API."""
import gc
import math
import time
import unicodedata
from pathlib import Path
import torch


def candidates(tokenizer, values):
    if isinstance(values,str):
        values=[values]
    answers={}
    for text in ([] if values is None else values):
        if not isinstance(text,str):
            continue
        text=' '.join(unicodedata.normalize('NFC',text).split())
        if text:
            # Treat differently spelled EM-equivalent strings as distinct events.
            ids=tuple(tokenizer.encode('<answer>'+text+'</answer>',add_special_tokens=False))
            if ids and not set(ids).intersection(tokenizer.all_special_ids):
                answers.setdefault(ids,text)
    if not answers:
        raise ValueError('no valid alias')
    return list(answers)


def states(prompt, response, events):
    return [tuple(prompt)] + [tuple(prompt+response[:e['after']]) for e in events if e['http']]


def make_requests(data,tokenizer):
    b=data.batch
    req=[]
    for i,e in enumerate(data.non_tensor_batch['tips_events']):
        p=b['prompts'][i]
        prompt=p[b['attention_mask'][i,:len(p)].bool()].tolist()
        aliases=candidates(tokenizer,data.non_tensor_batch['reward_model'][i]['ground_truth']['target'])
        req.append((states(prompt,b['responses'][i].tolist(),e),aliases))
    return req


def freeze(model):
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def potential(model, context, aliases, limit=4096):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('teacher must be frozen')
    if not aliases or not context:
        raise ValueError('empty state or aliases')
    # Reserve the same answer budget across aliases. No gold truncation.
    budget=limit-max(map(len,aliases))
    if budget<1:
        raise ValueError('answer does not fit')
    prefix=tuple(context[-budget:])
    logps=[]
    for alias in aliases:
        if not alias:
            raise ValueError('zero token target')
        seq=torch.tensor([prefix+tuple(alias)],device=next(model.parameters()).device)
        hidden=model.model(input_ids=seq[:,:-1],use_cache=False).last_hidden_state
        logits=model.lm_head(hidden[:,-len(alias):]).float()
        lp=logits.log_softmax(-1).gather(-1,seq[:,-len(alias):,None]).sum()
        logps.append(lp.double())
    value=torch.stack(logps).logsumexp(0).item()
    if not math.isfinite(value):
        raise FloatingPointError('teacher failed')
    return value


def version_for(step, interval=200):
    if step<1 or interval<1:
        raise ValueError('invalid step')
    return (step-1)//interval*interval


def verified_source(run,step,version):
    from tips.state import BASE, verify_export
    from tips.limits import refresh_interval
    from tips.state import load
    cfg=Path(run)/'config.json'
    interval=refresh_interval(load(cfg)) if cfg.is_file() else 200
    if version!=version_for(step,interval):
        raise ValueError('stale or future teacher')
    return BASE if version==0 else verify_export(Path(run),version)


def score(worker,run,step,version,requests):
    """ONE_TO_ALL dispatch. Only rank 0 uses the device between reference and actor."""
    if worker.rank!=0:
        return None
    from transformers import AutoModelForCausalLM
    from tips.state import rng,restore_rng
    from pin import sha
    init=time.perf_counter()
    from tips.snapshot_cache import verify_version,finish
    from tips.state import load
    from tips.limits import refresh_interval
    cfg=load(Path(run)/'config.json')
    interval=refresh_interval(cfg)
    if version!=version_for(step,interval):
        raise ValueError('stale or future teacher')
    verified_before=getattr(worker,'_tips_verified_key',None) is not None
    path,snapshot_key,slot=verify_version(worker,run,version)
    digest=sha(path/('source.json' if version else 'download_manifest.json'))
    verify_s=time.perf_counter()-init
    if any(p.is_cuda for p in worker.actor_module_fsdp.parameters()):
        raise RuntimeError('actor must be offloaded before teacher')
    before=rng()
    start=time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cache_hit=slot is not None
    if slot is None:
        model=freeze(AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True).cuda())
    else:
        model=slot['model'].cuda()
        worker._tips_frozen=None
    load_s=time.perf_counter()-start
    # Compare scores around the very first CPU round trip for each new snapshot.
    cache_probe=None
    if version and not verified_before:
        states0,aliases0=requests[0]
        probe=[potential(model,c,aliases0) for c in states0]
        model.cpu().cuda()
        repeated=[potential(model,c,aliases0) for c in states0]
        if repeated!=probe:raise RuntimeError('teacher CPU round trip changed Phi')
        cache_probe=len(probe)
    vals,cache=[],{}
    truncated=0
    for contexts,aliases in requests:
        row=[]
        for ctx in contexts:
            key=(version,tuple(ctx),tuple(aliases))
            if key not in cache:
                truncated+=int(len(ctx)+max(map(len,aliases))>4096)
                cache[key]=potential(model,ctx,aliases)
            row.append(cache[key])
        vals.append(row)
    assert not any(p.grad is not None for p in model.parameters())
    torch.cuda.synchronize()
    peak=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    unique=len(cache)
    kept=finish(worker,model,path,snapshot_key,step%interval==0 or step==cfg['updates'],slot is None)
    del model,cache,slot
    gc.collect()
    torch.cuda.empty_cache()
    restore_rng(before)
    return dict(phis=vals,source=str(path),source_sha=digest,verify_s=verify_s,version=version,unique_states=unique,truncated=truncated,
                host_cache_hit=cache_hit,verified_before=verified_before,kept_on_host=kept,load_s=load_s,
                roundtrip_checked_states=cache_probe,
                dtype='bf16',peak=peak,seconds=time.perf_counter()-start,forward_count=sum(
                len(key_aliases) for _,key_aliases in set((c,tuple(a)) for cs,a in requests for c in cs)))
