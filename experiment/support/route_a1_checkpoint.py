"""Bounded cache writes of new Route-A1 Hugging Face checkpoints."""
import json,os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def save_actor(model, directory, state_dict, max_shard_size="1GB"):
    import transformers.modeling_utils as modeling_utils
    base=Path(directory).resolve()
    assert base.is_relative_to(ROOT.resolve()), base
    original=modeling_utils.safe_save_file
    writes=[]
    def save_and_release(tensors, filename, **kwargs):
        path=Path(filename).resolve()
        assert path.is_relative_to(base), path
        original(tensors, str(path), **kwargs)
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
            os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        record={"file":path.name,"bytes":path.stat().st_size,"tensor_count":len(tensors)}
        writes.append(record)
        print("A1_CHECKPOINT_SHARD_FLUSHED",json.dumps(record),flush=True)
    modeling_utils.safe_save_file=save_and_release
    try:
        model.save_pretrained(str(base),state_dict=state_dict,safe_serialization=True,max_shard_size=max_shard_size)
    finally:
        modeling_utils.safe_save_file=original
    assert writes, "Checkpoint writer interception must be active"
    print("A1_BOUNDED_CHECKPOINT_COMPLETE",json.dumps({"files":len(writes),"bytes":sum(x["bytes"] for x in writes),"max_shard_size":max_shard_size}),flush=True)
    return writes
