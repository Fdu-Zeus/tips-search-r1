#!/usr/bin/env python3
"""Single-GPU greedy evaluation; no actor/reference/optimizer initialization."""
import argparse,collections,json,os,time
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from verl import DataProto
from verl.utils.dataset.rl_dataset import RLHFDataset,collate_fn
from verl.trainer.main_ppo import RewardManager
from search_r1.llm_agent.generation import GenerationConfig,LLMGenerationManager
ROOT=Path(os.environ['ROOT']).resolve().parent
B=ROOT/'search_agent_rl'
EXPERIMENT=Path(os.environ['ROOT']).resolve()
def dataset(tokenizer,max_prompt):
    from pin import sha
    ids_file=EXPERIMENT/'configs/eval480.json'
    if sha(ids_file)!='bf042d058f27260b4859a9a7d0aab28146cfd7aab9bc6484649161ad43ad2030':
        raise ValueError('unexpected fixed ID file')
    fixed=json.loads(ids_file.read_text())
    audit=B/'results/project_b_eval_sample_audit.json'
    if audit.exists() and fixed!=json.loads(audit.read_text())['common_ids_in_dataset_order']:
        raise ValueError('historical ID mismatch')
    d=RLHFDataset(str(ROOT/'shared/datasets/search_r1/nq_search/test_500.parquet'),
        tokenizer,max_prompt_length=max_prompt,filter_prompts=True,
        cache_dir=str(EXPERIMENT/'runtime/cache/eval'),truncation='error')
    ids=[d[i]['extra_info']['source_id'] for i in range(len(d))]
    selected=[i for i,sid in enumerate(ids) if sid in set(fixed)]
    from torch.utils.data import Subset
    result=Subset(d,selected)
    actual=[ids[i] for i in selected]
    assert actual==fixed,(len(actual),len(fixed))
    return result,fixed
class GreedyRollout:
    def __init__(self,model,tokenizer,max_model_len,memory):
        from vllm import LLM,SamplingParams
        from route_a_vllm_cache import fixed_single_gpu_kv
        with fixed_single_gpu_kv(2*1024**3):
            self.engine=LLM(model=str(model),tokenizer=str(tokenizer),
                dtype='bfloat16',tensor_parallel_size=1,seed=42,
                gpu_memory_utilization=memory,max_model_len=max_model_len,
                max_num_seqs=32,max_num_batched_tokens=max(4096,max_model_len),
                enforce_eager=True,disable_log_stats=True,swap_space=2,
                enable_prefix_caching=False)
        self.cache_report=self.engine.llm_engine.model_executor._route_a_cache_report
        self.params=SamplingParams(temperature=0,top_p=1,top_k=-1,min_p=0,
            n=1,best_of=1,max_tokens=500,seed=42,detokenize=False)
        self.pad=self.engine.get_tokenizer().pad_token_id
        self.invocations=0
        __import__('route_a1_gpu').trace('greedy_after_init')
    def generate_sequences(self,b):
        assert b.meta_info.get('do_sample') is False,'non-greedy evaluation request'
        assert self.params.temperature==0 and self.params.n==1
        prompts=[{'prompt_token_ids':ids[mask.bool()].tolist()} for ids,mask in zip(b.batch['input_ids'],b.batch['attention_mask'])]
        generated=self.engine.generate(prompts,self.params,use_tqdm=False)
        ids=[x.outputs[0].token_ids for x in generated]
        width=max(1,max(len(x) for x in ids))
        tensor=torch.full((len(ids),width),self.pad,dtype=torch.long)
        for i,x in enumerate(ids):tensor[i,:len(x)]=torch.tensor(x,dtype=torch.long)
        self.invocations+=1
        __import__('route_a1_gpu').trace('greedy_after_generation')
        return DataProto.from_dict({'responses':tensor},meta_info={'do_sample':False,'temperature':0,'validate':True})
def verify_milestone(args):
    """Accept only the two committed, pre-registered Actor exports in their original runs."""
    from pin import sha
    from run import check_assets
    from serve import health
    from tips.lineage import PARENT, CHILD
    def check(ok, name):
        if not ok:
            raise ValueError(name)
    def load(f):
        return json.loads(f.read_text())
    expected = {
        335: (PARENT, '14f4e88d553738f5ff8dbe896753be97881a73a436a2b0591ecdec5e92f60280',
              '6a82b9390be3a61b9f3353b9aec89476f68019182d0026ad2d2649ac8fbd115c'),
        670: (CHILD, 'bc9a92145f16c6efa33eb42d1ecf52e641c6183a3fcefd6ec4a0171933ff2129',
              '8969478f4d28402ef01f30fbede6ad2c814db794a316f5b38dc1d4c59f257413')
    }
    step = args.step
    check(step in expected, 'Only the two intermediate evaluations are authorized here')
    run, cfg_sha, commit_sha = expected[step]
    check_assets()
    check(sha(EXPERIMENT/'configs/eval480.json') == 'bf042d058f27260b4859a9a7d0aab28146cfd7aab9bc6484649161ad43ad2030', 'fixed NQ sample')
    check(sha(EXPERIMENT/'vendor/verl/utils/reward_score/qa_em.py') == '1c9f5e2b2f868dc265b943d27d783baf6f275ca6f9ec854235fc29b0c0fde039','scorer')
    check(sha(run/'config.json') == cfg_sha and load(run/'config.json')['mode']=='formal','configuration')
    cp=run/'checkpoints'/str(step)
    check(sha(cp/'commit.json') == commit_sha, 'checkpoint manifest')
    ck=load(cp/'commit.json')
    check(ck['step']==step and ck['config']==cfg_sha and ck['teacher']==step//200*200, 'commit')
    check(len(ck['ranks'])==8 and {x['rank'] for x in ck['ranks']}==set(range(8)), 'all checkpoint ranks')
    for x in ck['ranks']:
        check(x['adam_steps']==[step] and (cp/('rank'+str(x['rank'])+'.pt')).stat().st_size==x['size'], 'optimizer step')
    tx=load(run/'transactions'/f'{step}.json')
    check(tx['status']=='updated' and tx['step']==tx['actual_updates']==tx['actor']['actor/adam_step']==step, 'transaction')
    path=run/'exports'/str(step)
    check(args.checkpoint.resolve()==path and not path.is_symlink(), 'export location')
    source=load(path/'source.json')
    check(source['step']==step and source['config']==cfg_sha and source['source']=='updated_actor','Actor source')
    files=[f for f in path.iterdir() if f.is_file() and f.name!='source.json']
    check(len(files)==23 and len(list(path.glob('*.safetensors')))==14 and not any(f.is_symlink() for f in files), 'weight inventory')
    check(source['files']=={f.name:sha(f) for f in files},'export digests')
    audit = dict(step=step,run_id=run.name,config_sha256=cfg_sha,checkpoint_sha256=commit_sha,
                 export_sha256=sha(path/'source.json'),export=source,verified_files=len(files),
                 export_bytes=sum(f.stat().st_size for f in files),scorer_sha256=sha(EXPERIMENT/'vendor/verl/utils/reward_score/qa_em.py'))
    with (Path(os.environ['TIPS_RUN'])/'export_check.json').open('x') as record:
        json.dump(audit,record,indent=2)
    print('VERIFIED_TIPS_ACTOR',step,len(files),flush=True)
    return health

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--budget',type=int,choices=[0,1,2,4],default=2)
    p.add_argument('--step',type=int,default=1005);p.add_argument('--phase',choices=['e3','a1','phase_i_baseline','phase_i_cost'],default='e3')
    p.add_argument('--preflight',action='store_true');p.add_argument('--tag',default='20261009_v1')
    p.add_argument('--obs',type=int,choices=[256,512],default=None)
    args=p.parse_args()
    from route_a1_common import OUT,read
    max_prompt,start,obs=(4096,2048,args.obs or read(OUT/'chosen_smoke.json').get('obs',512)) if args.phase=='a1' else (2048,512,256)
    model_name='Qwen2.5-3B' if args.phase=='a1' else 'Qwen2.5-1.5B-Instruct' if args.phase.startswith('phase_i_') else 'Qwen2.5-1.5B'
    model_tokenizer=ROOT/'shared/models'/model_name
    tok=AutoTokenizer.from_pretrained(model_tokenizer,local_files_only=True)
    data,fixed=dataset(tok,max_prompt)
    if args.preflight:
        print(json.dumps({'status':'passed','rows':len(data),'ids_match_historical_order':True,'max_prompt':max_prompt,'tokenizer':str(model_tokenizer)}));return
    if not args.checkpoint or not (args.checkpoint/'config.json').is_file():p.error('completed HF checkpoint required')
    run=f'search_{args.phase}_deterministic_step{args.step}_budget{args.budget}_{args.tag}'
    import re
    if os.getenv('TIPS_EVAL_APPROVAL')!='approved-480' or args.phase!='a1' or args.budget!=2 or obs!=512:
        p.error('separate approval for A1 protocol evaluation required')
    if not re.fullmatch('[A-Za-z0-9_-]+',args.tag):p.error('unsafe tag')
    health=verify_milestone(args)
    chosen=[int(x) for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x]
    assert len(chosen)==1 and chosen[0] in (6,7), 'light evaluation restricted to independently idle GPU 6/7'
    import subprocess
    busy=subprocess.check_output(['nvidia-smi','-i',str(chosen[0]),'--query-compute-apps=pid','--format=csv,noheader'],text=True).split()
    if any(pid!=str(os.getpid()) for pid in busy):
        raise RuntimeError('GPU appears in use')
    health()
    out=EXPERIMENT/'evaluation'/run
    if out.exists():raise RuntimeError(f'refusing overwrite {out}')
    out.mkdir(parents=True);trajectory=out/'trajectories.jsonl'
    weights=[*args.checkpoint.glob('*.safetensors'),args.checkpoint/'config.json']
    before={str(x):(x.stat().st_size,x.stat().st_mtime_ns) for x in weights}
    manifest={'run':run,'status':'running','checkpoint':str(args.checkpoint),'budget':args.budget,'seed':42,
        'generation':{'do_sample':False,'temperature':0,'top_p':1,'top_k':-1,'n':1,'best_of':1,'max_tokens':500},
        'same_480_source_ids':fixed,'batch_size':32,'gpu':os.getenv('CUDA_VISIBLE_DEVICES'),
        'policy_note':'Budget 0 executes the same final generation/parser path, with no retriever calls; prompt format is identical.',
        'source':str(EXPERIMENT/'vendor'),'max_prompt_length':max_prompt,'max_start_length':start,'max_obs_length':obs,'weight_file_snapshot_before':before}
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save();started=time.monotonic()
    try:
        actor=GreedyRollout(args.checkpoint,model_tokenizer,max_prompt+500,.60)
        manifest['vllm_cache_allocation']=actor.cache_report;save()
        cfg=GenerationConfig(max_turns=args.budget,max_start_length=start,max_prompt_length=max_prompt,
            max_response_length=500,max_obs_length=obs,num_gpus=1,
            search_url='http://127.0.0.1:18761/retrieve' if args.phase=='a1' else 'http://127.0.0.1:8000/retrieve',topk=3)
        manager=LLMGenerationManager(tok,actor,cfg,is_validation=True)
        from record_eval_retrieval import RetrievalAudit
        retrieval_audit=RetrievalAudit(manager,tok,obs,out/'retrieval_events.jsonl')
        reward=RewardManager(tok,0,search_cost_lambda=0,trajectory_file=trajectory)
        for i,d in enumerate(DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_fn)):
            batch=DataProto.from_single_dict(d);retrieval_audit.set_batch(batch);gen=batch.pop(batch_keys=['input_ids','attention_mask','position_ids'])
            gen.meta_info={'eos_token_id':tok.eos_token_id,'pad_token_id':tok.pad_token_id,'do_sample':False,'validate':True,'recompute_log_prob':False}
            result=manager.run_llm_loop(gen,gen.batch['input_ids'][:,-start:].clone())
            result.batch=result.batch.apply(lambda x:x.long())
            merged=batch.union(result);reward(merged)
            print('EVAL_PROGRESS',min((i+1)*32,480),'/480',flush=True)
        rows=[json.loads(l) for l in trajectory.open()]
        assert [r['source_id'] for r in rows]==fixed
        assert all(0<=r['search_calls']<=args.budget for r in rows)
        after={str(x):(x.stat().st_size,x.stat().st_mtime_ns) for x in weights};assert before==after,'checkpoint metadata changed'
        calls=collections.Counter(r['search_calls'] for r in rows)
        metrics={'correct_count':int(sum(r['answer_score'] for r in rows)),'answer_em':sum(r['answer_score'] for r in rows)/480,
            'avg_search_calls':sum(r['search_calls'] for r in rows)/480,'avg_turns':sum(r['turns'] for r in rows)/480,
            'zero_search_rate':calls[0]/480,'one_search_rate':calls[1]/480,
            'two_or_more_search_rate':sum(v for k,v in calls.items() if k>=2)/480,
            'search_distribution':dict(calls),'rows':480,'elapsed_seconds':time.monotonic()-started,'generation_invocations':actor.invocations}
        metrics['retrieval']=retrieval_audit.metrics(rows)
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
        manifest.update(status='done',metrics=metrics,checkpoint_metadata_unchanged=True)
        print('DETERMINISTIC_EVAL_DONE',json.dumps(metrics),flush=True)
    except BaseException as e:manifest.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:save()
if __name__=='__main__':main()
