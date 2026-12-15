"""Process-local fixed KV allocation for single-GPU deterministic evaluation."""
from contextlib import contextmanager
import gc,json
@contextmanager
def fixed_single_gpu_kv(bytes_limit):
    import torch
    from vllm.executor.gpu_executor import GPUExecutor
    original=GPUExecutor.determine_num_available_blocks
    assert 64*1024**2<=bytes_limit<=4*1024**3
    def determine(executor):
        worker=executor.driver_worker
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        worker.model_runner.profile_run()
        torch.cuda.synchronize()
        free,total=torch.cuda.mem_get_info()
        assert total==20*1024**3,('expected platform 20 GiB vGPU quota',total)
        peak=torch.cuda.max_memory_allocated()
        budget=int(total*worker.cache_config.gpu_memory_utilization)
        reserve=1024**3
        if peak+bytes_limit+reserve>budget:
            raise RuntimeError(f'CUDA out of memory: bounded evaluation budget {budget}, model/profile peak {peak}, KV {bytes_limit}, reserve {reserve}')
        block=worker.get_cache_block_size_bytes()
        assert block>0
        gpu_blocks=bytes_limit//block
        assert gpu_blocks*worker.cache_config.block_size>=worker.model_config.max_model_len
        cpu_blocks=worker.cache_config.swap_space_bytes//block
        if worker.model_runner.lora_manager:worker.model_runner.remove_all_loras()
        gc.collect();torch.cuda.empty_cache()
        report={'kv_budget_bytes':bytes_limit,'cache_block_bytes':block,'gpu_blocks':gpu_blocks,
            'effective_kv_bytes':gpu_blocks*block,'model_profile_peak_torch_bytes':peak,
            'reported_vgpu_total_bytes':total,'overall_engine_budget_bytes':budget,
            'reserve_bytes':reserve,'policy':'Fixed KV budget, real forward profile, platform allocation limits retained'}
        executor._route_a_cache_report=report
        print('BOUNDED_EVAL_KV_CACHE',json.dumps(report),flush=True)
        return gpu_blocks,cpu_blocks
    GPUExecutor.determine_num_available_blocks=determine
    try:yield
    finally:GPUExecutor.determine_num_available_blocks=original
