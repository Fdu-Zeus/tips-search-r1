import json,math,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from tips.teacher import candidates,potential,freeze,version_for,states
from tips.credit import assign,pilot
from tips.events import post
from verl.trainer.ppo import core_algos as core
from verl import DataProto
from search_r1.llm_agent.generation import LLMGenerationManager,GenerationConfig
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
tok=AutoTokenizer.from_pretrained(ROOT.parent/'shared/models/Qwen2.5-3B',local_files_only=True)
torch.manual_seed(42)

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(5,5)
        self.lm_head=nn.Identity()
        self.inputs=[]
    def model(self,input_ids,use_cache):
        self.inputs.append(input_ids.tolist()[0])
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))

class TeacherTest(unittest.TestCase):
    def test_joint_and_alias(self):
        m=freeze(Tiny())
        l=m.emb.weight.log_softmax(-1)
        a=float(l[1,2]+l[2,3]); b=float(l[1,0])
        self.assertAlmostEqual(potential(m,[1],[(2,3)]),a,places=5)
        self.assertAlmostEqual(potential(m,[1],[(2,3),(0,)]),math.log(math.exp(a)+math.exp(b)),places=5)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.parameters()))
        with self.assertRaises(ValueError):potential(Tiny(),[1],[(1,)])
    def test_extreme_and_left_clip(self):
        m=freeze(Tiny())
        m.emb.weight[:,1:]=-1e5
        self.assertTrue(math.isfinite(potential(m,[4,3,2,0],[(1,),(2,3)],4)))
        self.assertEqual(m.inputs,[[2,0],[2,0,2]])
        with self.assertRaises(ValueError):potential(m,[0],[(1,2)],2)
    def test_normalize(self):
        a=candidates(tok,[' New   York ','New York',None,'','NY','Cafe\u0301','Café'])
        self.assertEqual(len(a),3)
        self.assertEqual(tok.decode(a[0]),'<answer>New York</answer>')
        with self.assertRaises(ValueError):candidates(tok,[None,'  ',7])
    def test_version(self):
        self.assertEqual([version_for(i) for i in [1,200,201,400,401]],[0,0,200,200,400])
        from tips.teacher import verified_source
        with self.assertRaises(ValueError):verified_source(ROOT,201,0)
    def test_pilot(self):
        self.assertLessEqual(pilot([1,-2,50])*50,.5)
        with self.assertRaises(ValueError):pilot([0.])
    def test_states(self):
        self.assertEqual(states([9],[1,2,3,4],[dict(http=True,after=2)]),[(9,),(9,1,2)])

class Replay:
    def __init__(self,seq):self.seq=iter(seq)
    def generate_sequences(self,b):
        assert set(b.batch.keys())=={'input_ids','attention_mask','position_ids'}
        assert not b.non_tensor_batch
        xs=next(self.seq)
        assert len(b.batch)==len(xs)
        return DataProto.from_dict({'responses':tok(xs,padding=True,return_tensors='pt',add_special_tokens=False).input_ids})

def loop(seq,obs=512,empty=False):
    cfg=GenerationConfig(2,2048,4096,500,obs,1,search_url='http://127.0.0.1:18761/retrieve')
    manager=LLMGenerationManager(tok,Replay(seq),cfg)
    def http(q):
        return {'result':[[] if empty else [{'document':{'contents':'title\n'+('evidence '*80)}}] for _ in q]}
    manager._batch_search=http
    x=tok(['question']*len(seq[0]),return_tensors='pt').input_ids
    b=DataProto.from_dict({'input_ids':x,'attention_mask':torch.ones_like(x),'position_ids':torch.zeros_like(x)})
    out=manager.run_llm_loop(b,x.clone())
    for i,ev in enumerate(out.non_tensor_batch['tips_events']):
        w=out.batch['responses'].shape[1]
        m=out.batch['info_mask'][i,-w:]
        for e in ev:
            assert m[e['start']:e['end']].all() and not m[e['end']:e['after']].any()
    return out

S='<think>x</think><search>query</search>'
A='<answer>Paris</answer>'
class Boundary(unittest.TestCase):
    def test_mixed(self):
        b=loop([[A,S,S],[A,S],[A]])
        self.assertEqual(list(b.non_tensor_batch['search_calls']),[0,1,2])
        self.assertEqual(b.meta_info['tips_posts'],2)
        self.assertEqual([len(x) for x in b.non_tensor_batch['tips_events']],[1,2,3])
    def test_empty_and_invalid(self):
        b=loop([['<search>  </search>','<search>abc'],[A,A]],empty=True)
        x,y=b.non_tensor_batch['tips_events']
        self.assertTrue(x[0]['empty_query'] and x[0]['http'] and x[0]['empty_result'])
        self.assertFalse(y[0]['http'])
        self.assertEqual(y[0]['action'],'invalid')
    def test_failed_tool_stops(self):
        import requests
        with patch('requests.post',side_effect=requests.Timeout),self.assertRaises(requests.Timeout):
            post('http://127.0.0.1:18761/retrieve',{'queries':['x']})
    def test_truncated_incomplete(self):
        b=loop([[S],[A]],obs=9)
        e=b.non_tensor_batch['tips_events'][0][0]
        self.assertTrue(e['observation_truncated'])
        self.assertEqual(e['after']-e['end'],9)
        self.assertNotIn('</information>',tok.decode(b.batch['responses'][0,e['end']:e['after']]))
    def test_cap_and_no_final(self):
        b=loop([[' a'*500],[S],[S]])
        e=b.non_tensor_batch['tips_events'][0]
        self.assertTrue(e[0]['capped'])
        self.assertFalse(e[-1]['http'])
        self.assertEqual(b.non_tensor_batch['search_calls'][0],1)
    def test_direct(self):
        b=loop([[A]])
        self.assertEqual(b.non_tensor_batch['search_calls'][0],0)
        self.assertEqual(b.meta_info['tips_posts'],1)

class Credit(unittest.TestCase):
    def setUp(self):
        self.mask=torch.tensor([[1,1,0,1,0,1,0]]*5)
        self.em=torch.zeros(5,7)
        self.ids=[7]*5
        self.e=[[dict(start=l,end=r,after=u,http=bool(k),action='search' if k else 'answer') for l,r,u,k in
                 [(0,2,3,1),(3,4,5,1),(5,6,6,0)]] for _ in self.ids]
        self.p=[[-5.,v,-2.] for v in [-1.,-5.,-3.,-3.,-3.]]
    def calc(self,alpha):
        return assign(self.em,self.mask,self.ids,self.e,self.p,alpha)[0]
    def test_zero(self):
        self.em[0,5]=1
        a=core.compute_grpo_outcome_advantage(self.em,torch.ones_like(self.mask),self.ids)[0]
        self.assertTrue(torch.equal(self.calc(0)['advantages'],a*self.mask))
    def test_cancellation_and_grad(self):
        data=self.calc(.125)
        r=data['token_level_rewards']
        self.assertTrue(torch.equal(r.sum(1),torch.full((5,),.625)))
        cancelled=core.compute_grpo_outcome_advantage(r,self.mask,self.ids)[0]
        self.assertFalse(cancelled.any())
        self.assertEqual(data['advantages'][0].tolist(),[.25,.25,0,-.25,0,0,0])
        self.assertEqual(data['advantages'][1].tolist(),[-.25,-.25,0,.25,0,0,0])
        self.assertEqual(data['tips_process'][0].tolist(),[0,.5,0,-.125,0,0,0])
        old=torch.full_like(r,-2.)
        logp=nn.Parameter(old.clone())
        opt=torch.optim.AdamW([logp],lr=1e-3,weight_decay=0)
        ref=old+.1
        def loss(adv):
            pg,cf,kl=core.compute_policy_loss(old,logp,adv,self.mask,.2)
            self.assertEqual((float(cf),float(kl)),(0.,0.))
            return pg+.001*(core.kl_penalty(logp,ref,'low_var_kl')*self.mask).sum()/self.mask.sum()
        before=torch.autograd.grad(loss(cancelled),logp)[0]
        objective=loss(data['advantages'])
        objective.backward()
        self.assertTrue(all(torch.isfinite(v).all() for v in [*data.values(),objective,logp.grad]))
        self.assertFalse(logp.grad[~self.mask.bool()].any())
        self.assertGreater((before-logp.grad).abs().max(),0)
        out={k:v.tolist() for k,v in data.items()}
        out.update(mask=self.mask.tolist(),grad=logp.grad.tolist(),grad_control=before.tolist(),em=self.em.tolist())
        opt.step()
        self.assertFalse(torch.equal(logp,old))
        out.update(max_parameter_change=float((logp-old).abs().max()),optimizer_step=int(opt.state[logp]['step']))
        (ROOT/'reports/cpu_tensors.json').write_text(json.dumps(out,indent=2))
    def test_reject(self):
        self.p[-1][0]=-6.
        with self.assertRaises(ValueError):self.calc(.125)
        self.mask[0,2]=1
        with self.assertRaises(ValueError):self.calc(.125)
    def test_interleaved(self):
        uid=[1,2]*5
        em=self.em.repeat_interleave(2,0)
        ev=[e for e in self.e for _ in range(2)]
        ph=[v for p in self.p for v in (p,[-9.,-8.,-7.])]
        a=assign(em,self.mask.repeat_interleave(2,0),uid,ev,ph,.125)[0]['advantages']
        self.assertTrue(torch.equal(a[::2],self.calc(.125)['advantages']))
        self.assertFalse(a[1::2].any())
    def test_clip(self):
        loss,cfrac,kl=core.compute_policy_loss(self.em,self.em+.6,self.mask.float(),self.mask,.2)
        self.assertAlmostEqual(float(loss),-1.2,places=5)
        self.assertEqual(float(cfrac),1)
