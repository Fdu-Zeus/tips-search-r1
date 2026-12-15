"""Release unused PyTorch 2.4 pinned host allocations at safe phase boundaries."""
import ctypes,json
from pathlib import Path
import torch
_library=None
_release=None
def _memory():
    root=Path("/sys/fs/cgroup/memory")
    stat={k:int(v) for k,v in (line.split() for line in (root/"memory.stat").read_text().splitlines())}
    return {"cgroup_bytes":int((root/"memory.usage_in_bytes").read_text()),"pinned_shmem_bytes":stat.get("total_shmem",stat.get("shmem",0)),"file_cache_bytes":stat.get("total_cache",stat.get("cache",0))}
def release_unused_pinned_host_cache(phase):
    global _library,_release
    if not torch.cuda.is_initialized():return None
    # Waiting completes recorded async-copy events; live allocations remain owned.
    torch.cuda.synchronize()
    if _release is None:
        if torch.__version__.split("+")[0]!="2.4.0":
            raise RuntimeError("Host allocator binding was verified only against PyTorch 2.4.0")
        library=Path(torch.__file__).resolve().parent/"lib/libtorch_cuda.so"
        _library=ctypes.CDLL(str(library))
        _release=getattr(_library,"_ZN2at4cuda31CachingHostAllocator_emptyCacheEv")
        _release.argtypes=[]
        _release.restype=None
    before=_memory()
    _release()
    after=_memory()
    record={"phase":phase,"rank":torch.distributed.get_rank() if torch.distributed.is_initialized() else None,"before":before,"after":after}
    print("A1_UNUSED_PINNED_HOST_CACHE_RELEASED",json.dumps(record),flush=True)
    return record
