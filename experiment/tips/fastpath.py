"""Profile each local generation. A full-trajectory log-prob pass is still mandatory."""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch


def require(value, message):
    if not value:
        raise RuntimeError(message)


def audit_step(step):
    return step == int(os.environ['TIPS_RESUME']) + 1


def event(worker, values):
    path = Path(os.environ['TIPS_RUN']) / 'performance' / f'rank{worker.rank}.jsonl'
    with path.open('a') as out:
        out.write(json.dumps(dict(rank=worker.rank, at=time.time(), **values), allow_nan=False) + '\n')


def check_rng(worker, before, gen):
    from tips.state import rng
    after = rng()
    equal = (before['python'] == after['python'] and
             all(np.array_equal(a, b) for a, b in zip(before['numpy'], after['numpy'])) and
             torch.equal(before['cpu'], after['cpu']) and
             (before['gpu'] is None and after['gpu'] is None or
              torch.equal(before['gpu'], after['gpu'])) and
             (gen is None or torch.equal(gen, worker.rollout_sharding_manager.gen_random_states)))
    require(equal, 'Intermediate log-prob pass consumed RNG')


def snapshot(worker):
    from tips.state import rng
    g = worker.rollout_sharding_manager.gen_random_states
    return rng(), None if g is None else g.clone()


def metadata(config):
    return dict(micro_batch_size=config.log_prob_micro_batch_size,
                max_token_len=config.log_prob_max_token_len_per_gpu,
                use_dynamic_bsz=config.log_prob_use_dynamic_bsz, temperature=config.temperature)


def intermediate(worker, output, step):
    # This experiment has no sequence parallelism. Per-turn old_log_probs are
    # discarded by run_llm_loop, which only consumes responses and meta_info.
    require(worker.actor.ulysses_sequence_parallel_size == 1, 'requires SP=1')
    output.meta_info.update(metadata(worker.config.rollout))
    if audit_step(step):
        inputs = {k: v.clone() for k, v in output.batch.items()}
        meta = dict(output.meta_info)
        before, gen = snapshot(worker)
        started = time.monotonic()
        with worker.ulysses_sharding_manager:
            legacy = worker.ulysses_sharding_manager.preprocess_data(output)
            scores = worker.actor.compute_log_prob(data=legacy)
            legacy.batch['old_log_probs'] = scores
            legacy = worker.ulysses_sharding_manager.postprocess_data(legacy)
        require(scores.shape == legacy.batch['responses'].shape and torch.isfinite(scores).all(),
                'invalid intermediate probability')
        check_rng(worker, before, gen)
        require(not worker.actor.actor_module.training, 'legacy actor mode changed')
        require(legacy.meta_info == meta and set(legacy.batch.keys()) == set(inputs) | {'old_log_probs'}
                and all(torch.equal(legacy.batch[k], v) for k, v in inputs.items()),
                'intermediate pass changed generation output')
        del legacy.batch['old_log_probs']
        return legacy, time.monotonic() - started
    # compute_log_prob used to leave the actor in eval mode.
    worker.actor.actor_module.eval()
    return output, 0.


def log_turn(worker, output, step, start, generated, tail_start, shadow_seconds):
    responses = output.batch['responses']
    lengths = (responses != worker.tokenizer.pad_token_id).sum(dim=1)
    event(worker, dict(kind='turn', step=step, rows=responses.size(0), tokens=int(lengths.sum()),
          max_tokens=int(lengths.max()), gen_s=generated-start, gen_end=generated,
          post_s=time.perf_counter()-tail_start, shadow_s=shadow_seconds,
          old_log_probs_returned='old_log_probs' in output.batch.keys()))


def validate_final(worker, step, data, actual):
    expected = metadata(worker.config.rollout)
    require(all(data.meta_info.get(k) == v for k, v in expected.items()), 'lost rollout metadata')
    require(torch.isfinite(actual).all(), 'invalid final old log probabilities')
    error = None
    if audit_step(step) or audit_step(step-1):
        # Re-evaluate the completed trajectory with the original actor and identical
        # packing. No sampling, changes to parameters, optimizer or data order.
        before, gen = snapshot(worker)
        reference = worker.actor.compute_log_prob(data=data)
        check_rng(worker, before, gen)
        error = (actual-reference).abs().max().item()
        require(torch.equal(actual, reference), f'full probability mismatch {error}')
    event(worker, dict(kind='final', step=step, rows=actual.size(0), max_error=error))


def validate_records(run, step, turns):
    # Only the first shadow batch and first fully optimized batch need cross-rank proof.
    if not (audit_step(step) or audit_step(step-1)):
        return
    from tips.state import dump
    proof = []
    for rank in range(8):
        path = run/'performance'/f'rank{rank}.jsonl'
        rows = [q for q in map(json.loads,path.read_text().splitlines()) if q['step']==step]
        scores = [q for q in rows if q['kind']=='final']
        calls = [q for q in rows if q['kind']=='turn']
        require(len(scores)==1 and scores[0]['rows']==40 and scores[0]['max_error']==0,
                'final log-prob validation incomplete')
        require(len(calls)==turns and all(not q['old_log_probs_returned'] and
                (q['shadow_s']>0)==audit_step(step) for q in calls), 'turn validation incomplete')
        proof.append(dict(rank=rank, turns=turns, max_error=0., rows=40,
                          shadow_seconds=sum(q['shadow_s'] for q in calls)))
    dump(run/'performance'/f'validated_{step}.json',
         dict(step=step, before_optimizer=True, shadow=audit_step(step), ranks=proof))
