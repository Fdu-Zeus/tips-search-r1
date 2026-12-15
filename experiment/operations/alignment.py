"""Check packed BF16 teacher-forced actor logs on saved preflight responses only."""
from results import ROOT,read,require,write
from run import check_assets
from tips.state import BASE,checked_run
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.torch_functional import logprobs_from_logits
from verl.trainer.ppo.core_algos import compute_policy_loss
from transformers import AutoTokenizer,AutoModelForCausalLM
import json,torch,sys,os,subprocess
from pathlib import Path

def check(name):
    run=checked_run(ROOT/'runs'/name)
    require(read(run/'config.json')['mode']=='verification' and
            read(run/'transactions/1.json')['actor']['actor/lr_used']==0,'pre-update actor needed')
    check_assets()
    devices=os.environ['CUDA_VISIBLE_DEVICES']
    require(devices in {'6','7'},'unexpected GPU')
    busy=subprocess.check_output(['nvidia-smi','-i',devices,
        '--query-compute-apps=pid','--format=csv,noheader'],text=True).split()
    require(all(pid==str(os.getpid()) for pid in busy),'GPU busy')
    x=torch.load(run/'tensors_1.pt',weights_only=True,map_location='cpu')
    width=x['responses'].size(1)
    mask=x['info_mask'][:,-width:].bool()
    rows=read(run/'turns/1.json')
    ids=[int(y['trajectory_id'].split(':')[2]) for y in rows]
    require(sorted(ids)==list(range(320)),'row permutation')
    ps=[json.loads(line) for p in sorted(run.glob('probe_rank*.jsonl'))
        for line in p.read_text().splitlines() if json.loads(line)['step']==1]
    def retained(j):
        return ids[2*j]%2==0 and ids[2*j+1]==ids[2*j]+1
    def missing(j):
        return int(x['tips_bonus'][2*j:2*j+2].count_nonzero())-ps[j]['nonzero']
    largest=max(range(len(ps)),key=lambda j:ps[j]['max_abs_logp_error'])
    clipped=max(range(len(ps)),key=missing)
    unchanged=next(j for j in range(len(ps)) if retained(j))
    selected=sorted(set([largest,clipped,unchanged]))
    print('microbatches',selected,flush=True)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    ds=RLHFDataset(str(ROOT.parent/'shared/datasets/search_r1/nq_search/train.parquet'),tok,
        max_prompt_length=4096,filter_prompts=True,cache_dir=str(ROOT/'runtime/cache/alignment'),truncation='error')
    idx={str(e['index']):j for j,e in enumerate(ds.dataframe.extra_info)}
    model=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,torch_dtype=torch.float32,
        attn_implementation='flash_attention_2',low_cpu_mem_usage=True).eval().requires_grad_(False)
    # Match actor FSDP mixed precision: FP32 buffers (including rotary frequencies), BF16 params.
    for p in model.parameters():p.data=p.data.bfloat16()
    model.cuda()
    def tokens(i):
        y=ds[idx[rows[i]['uid']]]
        prompt=y['input_ids'][-2048:]
        prompt=prompt[prompt!=tok.pad_token_id]
        reply=x['responses'][i][x['attention_mask'][i,-width:].bool()]
        require(len(prompt)+len(reply)==int(x['attention_mask'][i].sum()),'prompt mismatch')
        return torch.cat((prompt,reply)),len(prompt)
    @torch.no_grad()
    def replay(pair,alter=None):
        ts,ln=zip(*(tokens(i) for i in pair))
        if alter is not None:
            ts=list(ts)
            ts[alter]=torch.full_like(ts[alter],42)
        pos=torch.cat([torch.arange(len(t)) for t in ts]).view(1,-1).cuda()
        seq=torch.cat(ts).view(1,-1).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=model(input_ids=seq,position_ids=pos,use_cache=False).logits[0]
            lp=logprobs_from_logits(z,torch.roll(seq[0],-1)).float().cpu()
        res=torch.zeros((2,width))
        for j,p in enumerate(lp.split([len(t) for t in ts])):res[j,:len(p)-ln[j]]=p[ln[j]-1:-1]
        return res
    tests=[]
    for j in selected:
        pair=[2*j,2*j+1]
        p=ps[j]
        now=replay(pair)
        # Vary only the neighbour's contents at a fixed length.
        neighbour=max(float((now[k]-replay(pair,1-k)[k]).abs().max()) for k in [0,1])
        old=x['old_log_probs'][pair]
        m=mask[pair]
        errors=(now-old).abs()[m]
        before=[]
        for i in pair:
            offset=ids[i]//2*2
            group=[ids.index(offset),ids.index(offset+1)]
            before.append(replay(group)[ids[i]%2])
        replay_old_error=float((torch.stack(before)-old).abs()[m].max())
        new=now.requires_grad_()
        a=x['advantages'][pair]
        b=x['tips_bonus'][pair]
        def grad(adv):
            loss,cf,_=compute_policy_loss(old,new,adv,m,.2)
            return torch.autograd.grad(loss/20,new)[0]
        g,c=grad(a),grad(a-b)
        diff=(g-c).abs()
        obs=dict(micro=j,original_ids=[ids[i] for i in pair],retained=retained(j),
            cross_example_effect=neighbour,old_replay_error=replay_old_error,
            observed_max=p['max_abs_logp_error'],replay_max=float(errors.max()),
            observed_mean=p['mean_abs_logp_error'],replay_mean=float(errors.mean()),
            expected_nonzero=p['nonzero'],replay_nonzero=int(diff.count_nonzero()),
            credit_tokens=int(b.count_nonzero()),lost_due_to_clipping=int(((b!=0)&(g==0)&(c==0)).sum()),
            max_grad_error=abs(p['max_pg_change']-float(diff.max())))
        print(json.dumps(obs),flush=True)
        tests.append(obs)
    passed=all(t['cross_example_effect']==0 and t['old_replay_error']<1.e-5 and
        abs(t['observed_max']-t['replay_max'])<1.e-5 and abs(t['observed_mean']-t['replay_mean'])<1.e-5 and
        t['expected_nonzero']==t['replay_nonzero'] and t['max_grad_error']<1.e-9 and
        t['lost_due_to_clipping']+t['replay_nonzero']==t['credit_tokens'] for t in tests)
    write(run/'packing_check.json',dict(tests=tests,passed=passed))
    require(passed,'packing replay needs investigation')

if __name__=='__main__':check(sys.argv[1])
