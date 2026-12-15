"""Local CPU tests, no server, sampling or optimizer step."""
import json,os,struct,tempfile,unittest
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
import torch
from pin import sha
from tips import state,teacher,fastpath,snapshot_cache
from tips.lineage import no_unresolved_updates, same_recipe,PARENT_ID,CHILD_ID,BASE_COMMIT
from local_corpus import Corpus
from test_core import Tiny,loop,Replay,A,S

class Identity:
    def __enter__(self):return self
    def __exit__(self,*exc):return False
    def preprocess_data(self,x):return x
    def postprocess_data(self,x):return x

class Fast(unittest.TestCase):
    def setUp(self):
        self.w=NS(rank=0,rollout_sharding_manager=NS(gen_random_states=torch.tensor([32])),
                  ulysses_sharding_manager=Identity(),config=NS(rollout=NS(log_prob_micro_batch_size=2,
                  log_prob_max_token_len_per_gpu=8192,log_prob_use_dynamic_bsz=False,temperature=1.)))
        self.calls=0
        def compute(data):
            self.calls+=1
            self.w.actor.actor_module.eval()
            return data.batch['responses'].float()*.001
        self.w.actor=NS(actor_module=Tiny(),ulysses_sequence_parallel_size=1,compute_log_prob=compute)
        self.output=NS(meta_info={},batch={'responses':torch.ones(2,5)})
        p=patch.dict(os.environ,TIPS_RESUME='100')
        p.start()
        self.addCleanup(p.stop)

    def test_three_turn_trace(self):
        legacy=Replay.generate_sequences
        for step in (101,102):
            seq=[[A,S,S],[A,S],[A]]
            def generate(worker,b):
                out=legacy(worker,b)
                out.meta_info.update(micro_batch_size=2,max_token_len=8192,use_dynamic_bsz=False,temperature=1.)
                out.batch['old_log_probs']=self.w.actor.compute_log_prob(out)
                return out
            with patch.object(Replay,'generate_sequences',generate):
                original=loop(seq)
            calls=self.calls
            def changed(worker,b):
                out,t=fastpath.intermediate(self.w,legacy(worker,b),step)
                self.assertEqual(t>0,step==101)
                self.assertNotIn('old_log_probs',out.batch.keys())
                return out
            with patch.object(Replay,'generate_sequences',changed):
                tested=loop(seq)
            self.assertEqual(self.calls-calls,3 if step==101 else 0)
            self.assertFalse(self.w.actor.actor_module.training)
            self.assertEqual(original.meta_info,tested.meta_info)
            self.assertEqual(original.non_tensor_batch['tips_events'].tolist(),tested.non_tensor_batch['tips_events'].tolist())
            for k,v in original.batch.items():self.assertTrue(torch.equal(v,tested.batch[k]),k)

    def test_reject_rng_change(self):
        compute=self.w.actor.compute_log_prob
        def changed(data):
            torch.rand(1)
            return compute(data)
        self.w.actor.compute_log_prob=changed
        with self.assertRaisesRegex(RuntimeError,'RNG'):fastpath.intermediate(self.w,self.output,101)

    def test_final_old_prob(self):
        out,_=fastpath.intermediate(self.w,self.output,102)
        actual=self.w.actor.compute_log_prob(out)
        with patch.object(fastpath,'event'):
            fastpath.validate_final(self.w,102,out,actual)
            with self.assertRaisesRegex(RuntimeError,'probability mismatch'):
                fastpath.validate_final(self.w,102,out,actual+1)
            calls=self.calls
            fastpath.validate_final(self.w,103,out,actual)
            self.assertEqual(self.calls,calls)

class Files(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.r=self.root/'runs/unit'
        self.r.mkdir(parents=True)
        state.dump(self.r/'config.json',dict(mode='formal',updates=1005,refresh=200))
        p=patch.object(state,'ROOT',self.root)
        p.start()
        self.addCleanup(p.stop)

    def test_wiki18_order(self):
        rows=[json.dumps(dict(id=str(i),contents='标题\n'+str(i))).encode()+b'\n' for i in range(3)]
        f=self.r/'docs'
        f.write_bytes(b''.join(rows))
        Path(str(f)+'.offsets.u64').write_bytes(struct.pack('<QQQ',0,len(rows[0]),len(rows[0])+len(rows[1])))
        corpus=Corpus(f)
        self.addCleanup(corpus.close)
        found=corpus.documents([([[.9,.7,.5],[.95,.6,.1]],[[2,1,0],[0,2,1]])],True)
        self.assertEqual(corpus.reads,3)
        self.assertEqual([[x['document']['id'] for x in y] for y in found],[['2','1','0'],['0','2','1']])
        self.assertEqual(found[0][1]['score'],.7)
        self.assertEqual(found[1][0]['document']['contents'],'标题\n0')
        with self.assertRaises(IndexError):corpus.get(3)
        with f.open('ab') as fh:fh.write(b'x')
        with self.assertRaisesRegex(RuntimeError,'changed'):corpus.documents([],False)

    def make_teacher(self,v):
        class Fake:
            def save_checkpoint(self,name,_):
                p=Path(name)
                (p/'model.safetensors').write_bytes(b'abc')
                state.dump(p/'config.json',{})
        state.export(self.r,v,Fake())
        d=self.r/'checkpoints'/str(v)
        d.mkdir(parents=True)
        p=self.r/'exports'/str(v)
        state.dump(d/'commit.json',dict(step=v,teacher=v,config=sha(self.r/'config.json'),teacher_sha=sha(p/'source.json')))
        return p

    def test_cache_and_tamper(self):
        p=self.make_teacher(200)
        w=NS()
        with patch.object(snapshot_cache,'verify_export',wraps=state.verify_export) as verify:
            _,key,_=snapshot_cache.verify_version(w,self.r,200)
            with patch.object(snapshot_cache,'can_retain',return_value=False):
                self.assertFalse(snapshot_cache.finish(w,teacher.freeze(Tiny()),p,key,False,True))
            self.assertIsNone(snapshot_cache.verify_version(w,self.r,200)[2])
            self.assertEqual(verify.call_count,1)
            with self.assertRaisesRegex(ValueError,'stale'):snapshot_cache.verify_version(w,self.r,400)
            (p/'model.safetensors').write_bytes(b'def')
            with self.assertRaisesRegex(ValueError,'mutated'):snapshot_cache.verify_version(w,self.r,200)
            with self.assertRaisesRegex(ValueError,'digest'):snapshot_cache.verify_version(NS(),self.r,200)

    def test_teacher_paths(self):
        self.make_teacher(200)
        self.make_teacher(400)
        model=Tiny()
        w=NS(rank=0,actor_module_fsdp=Tiny())
        def score(i):
            return teacher.score(w,self.r,i,teacher.version_for(i),[([(1,),(1,2)],[(2,3),(3,)])])
        with patch.object(Tiny,'cuda',lambda self:self),patch.object(snapshot_cache,'can_retain',return_value=True),\
                patch('torch.cuda.synchronize'),patch('torch.cuda.reset_peak_memory_stats'),\
                patch('transformers.AutoModelForCausalLM.from_pretrained',return_value=model) as create:
            base=score(200)
            first=score(201)
            hit=score(202)
            self.assertFalse(base['kept_on_host'])
            self.assertEqual(first['roundtrip_checked_states'],2)
            self.assertEqual(base['phis'],first['phis'])
            self.assertEqual(first['phis'],hit['phis'])
            self.assertTrue(hit['host_cache_hit'] and hit['verified_before'])
            self.assertFalse(score(400)['kept_on_host'])
            self.assertIsNone(w._tips_frozen)
            self.assertFalse(score(401)['verified_before'])
            self.assertEqual(create.call_count,3)

    def test_transaction_guard(self):
        tx=self.r/'transactions'
        tx.mkdir()
        state.dump(tx/'1.json',dict(step=1,status='updated',actual_updates=1,next_teacher=0,
                actor={'actor/adam_step':1.,'actor/optimizer_steps_this_batch':1.}))
        no_unresolved_updates(self.r,1)
        state.dump(tx/'2.json',dict(step=2,status='pending'))
        for step in (1,2):
            with self.assertRaises(ValueError):no_unresolved_updates(self.r,step)

    def test_training_protocol(self):
        p=dict(commit=BASE_COMMIT,run_id=PARENT_ID,batch=64)
        c=dict(commit='new',run_id=CHILD_ID,batch=64)
        same_recipe(p,c)
        with self.assertRaises(ValueError):same_recipe(p,dict(c,batch=128))
