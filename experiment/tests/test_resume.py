"""Only CPU state transitions. No search, trajectory generation or training."""
import json,os,tempfile,unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import torch
from tips import state
from tips.teacher import verified_source
from tips.launch import resolve
from pin import sha
from run import check_assets


class Recovery(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        self.run=self.root/'runs'/'unit'
        self.run.mkdir(parents=True)
        state.dump(self.run/'config.json',dict(updates=1005))
        s=patch.object(state,'ROOT',self.root)
        s.start()
        self.addCleanup(s.stop)

    def test_teacher_artifact(self):
        class Fake:
            def save_checkpoint(self,name,_):
                p=Path(name)
                (p/'actor.safetensors').write_bytes(b'test state')
                state.dump(p/'config.json',dict(unit=True))
        state.export(self.run,200,Fake())
        p=verified_source(self.run,201,200)
        self.assertEqual(p,self.run/'exports/200')
        with self.assertRaises(ValueError):verified_source(self.run,200,200)
        (p/'actor.safetensors').write_bytes(b'modified')
        with self.assertRaises(ValueError):verified_source(self.run,201,200)

    def test_rank_round_trip(self):
        net=torch.nn.Linear(3,2)
        opt=torch.optim.AdamW(net.parameters(),lr=1e-5)
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda x:1.)
        # Supply deterministic stand-in state; no optimizer update is run.
        for p in net.parameters():
            opt.state[p]=dict(step=torch.tensor(2.),exp_avg=torch.ones_like(p),exp_avg_sq=torch.ones_like(p))
        scheduler.last_epoch=2
        sm=SimpleNamespace(gen_random_states=torch.tensor([19]),torch_random_states=torch.tensor([23]))
        worker=SimpleNamespace(rank=0,world_size=1,actor_module_fsdp=net,actor_optimizer=opt,
                              actor_lr_scheduler=scheduler,rollout_sharding_manager=sm)
        initial=net.weight.detach().clone()
        r=state.worker_state(worker,self.run,2)
        expected=torch.rand(5)
        opt.state.clear()
        net.weight.detach().zero_()
        scheduler.last_epoch=0
        sm.gen_random_states=None
        # CPU mock for the device transfer only. Use production restore code.
        with patch('verl.utils.fsdp_utils.offload_fsdp_param_and_grad'):
            state.worker_state(worker,self.run,2,{'0':r['digest']})
            self.assertTrue(torch.equal(torch.rand(5),expected))
            self.assertTrue(torch.equal(net.weight,initial))
            self.assertEqual(int(sm.gen_random_states[0]),19)
            self.assertEqual(scheduler.last_epoch,2)
            self.assertEqual(opt.state[net.weight]['step'].item(),2)
            with self.assertRaises(ValueError):state.worker_state(worker,self.run,2,{'0':'invalid'})

    def test_pending_blocks_replay(self):
        p=self.run/'checkpoints/2'
        p.mkdir(parents=True)
        state.dump(p/'commit.json',dict(step=2,config=sha(self.run/'config.json')))
        (self.run/'transactions').mkdir()
        state.dump(self.run/'transactions/3.json',dict(status='pending'))
        with self.assertRaisesRegex(ValueError,'no implicit replay'):state.resume(self.run,None,2)


class Config(unittest.TestCase):
    def test_shape_and_lock(self):
        root=Path(__file__).resolve().parents[1]
        check_assets()
        for mode,n,k,micro in [('smoke',8,2,8),('formal',64,1005,16)]:
            cfg=state.load(root/'configs'/f'{mode}.json')
            x=resolve(root/'runs'/'preview',cfg)
            a=x['actor_rollout_ref']
            self.assertEqual(a['actor']['ppo_mini_batch_size'],n*5)
            self.assertEqual(x['trainer']['total_training_steps'],k+1)
            self.assertEqual(x['data']['train_batch_size'],n)
            self.assertEqual(a['actor']['ppo_micro_batch_size'],micro)
            self.assertEqual(a['actor']['optim']['total_training_steps'],1006)
            self.assertIsNone(x['data']['val_files'])
            self.assertIsNone(cfg['approval'])
            self.assertEqual(a['model']['path'],str(state.BASE))

    def test_pinned_eval_order(self):
        root=Path(__file__).resolve().parents[1]
        ids=state.load(root/'configs/eval480.json')
        self.assertEqual(len(set(ids)),480)
        self.assertEqual(ids,state.load(root.parent/'search_agent_rl/results/project_b_eval_sample_audit.json')['common_ids_in_dataset_order'])
