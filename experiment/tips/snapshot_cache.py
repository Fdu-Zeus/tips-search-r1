"""One host-resident frozen teacher per version. No sharing with the actor."""
import os
from pathlib import Path
from pin import sha
from tips.state import BASE,load,verify_export,release_export_cache

def signature(directory):
    entries=[]
    for p in sorted(directory.iterdir()):
        if p.is_symlink():
            raise ValueError('symlink in exported teacher')
        if not p.is_file():continue
        s=p.stat()
        entries.append((p.name,s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))
    return tuple(entries)


def check_source(run,version,previous):
    """A cache hit requires the same committed version and unchanged source files."""
    if version<=0:raise ValueError('only actor snapshots can be cached')
    p=Path(run)/'exports'/str(version)
    from tips.lineage import snapshot_config
    receipt=load(Path(run)/'checkpoints'/str(version)/'commit.json')
    digest=sha(p/'source.json')
    if (receipt['step']!=version or receipt['teacher']!=version or
        receipt['teacher_sha']!=digest or receipt['config']!=snapshot_config(Path(run),version)):
        raise ValueError('uncommitted teacher')
    current=(str(p),version,digest,signature(p))
    if previous is None:
        if verify_export(Path(run),version)!=p or current[-1]!=signature(p):
            raise ValueError('teacher changed while verifying')
    elif current!=previous:
        raise ValueError('cached snapshot mutated')
    return p,current


def verify_version(worker,run,version):
    # Validate version/order separately in tips.teacher. Version zero is the
    # original pinned Base, which does not need repeated shard SHA verification.
    if not version:
        return BASE,None,None
    slot=getattr(worker,'_tips_frozen',None)
    if slot and slot['key'][1]!=version:raise ValueError('stale cached teacher')
    key=getattr(worker,'_tips_verified_key',None)
    if key and key[1]!=version:raise ValueError('stale teacher fingerprint')
    p,current=check_source(run,version,key)
    if slot and slot['key']!=current:raise ValueError('teacher memory key mismatch')
    worker._tips_verified_key=current
    return p,current,slot


def can_retain():
    # Only keep the 5.8 GiB CPU replica if the other file cache is bounded.
    # Leave the independent 224 GiB retriever protection in force.
    path=Path('/sys/fs/cgroup/memory/memory.stat')
    stats={k:int(v) for k,v in (l.split() for l in path.read_text().splitlines())}
    return stats['total_active_file'] < 13*2**30


def finish(worker,model,path,key,last,cold):
    if key is None:return False
    if signature(path)!=key[-1]:raise ValueError('teacher mutated during scoring')
    if cold:release_export_cache(path)
    if last:
        worker._tips_frozen=None
        worker._tips_verified_key=None
        return False
    if not can_retain():
        worker._tips_frozen=None
        return False
    resident=model.cpu()
    if resident.training or any(x.is_cuda or x.requires_grad for x in resident.parameters()):
        raise RuntimeError('unexpected retained teacher placement')
    worker._tips_frozen={'model':resident,'key':key}
    return True
