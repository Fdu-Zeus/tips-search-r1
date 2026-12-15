"""Local launch checks. No automatic fallback, external APIs, validation, resume or queues."""
from pathlib import Path
import os,sys,json
from omegaconf import OmegaConf
from pin import sha
from tips.state import ROOT,BASE,load,checked_run


def guard(c):
    run=checked_run(os.environ['TIPS_RUN'])
    cfg=load(run/'config.json')
    mode=cfg['mode']
    from tips.limits import approved,ALPHA,refresh_interval
    approved(run,cfg)
    if mode in ('verification','formal') and cfg['alpha']!=ALPHA:raise ValueError('fixed alpha required')
    if mode=='verification' and refresh_interval(cfg)!=2:raise ValueError('wrong schedule')
    if mode!=os.environ['TIPS_MODE'] or mode not in ('smoke','formal','verification'):
        raise ValueError('mode')
    if mode=='formal' and (cfg['approval']!='requires-verification' or
            os.environ.get('TIPS_FORMAL_APPROVAL')!=run.name or not cfg['alpha']):
        raise PermissionError('formal run locked')
    target=(8,5,2,1) if mode=='smoke' else (64,5,3,2) if mode=='verification' else (64,5,1005,2)
    if tuple(cfg[k] for k in ('prompts','rollouts','updates','micro_per_gpu'))!=target:
        raise ValueError('unapproved shape')
    if OmegaConf.to_container(c,resolve=True)!=load(run/'resolved.json'):
        raise ValueError('resolved configuration mismatch')
    a=c.actor_rollout_ref
    if not (Path(a.model.path)==BASE and a.actor.ppo_mini_batch_size==target[0]*5
        and a.actor.ppo_micro_batch_size==target[-1]*8 and c.trainer.total_training_steps==target[2]+1
        and c.data.train_batch_size==target[0] and a.rollout.n_agent==5 and a.rollout.n==1
        and c.max_turns==2 and not c.trainer.val_before_train and not c.trainer.val_after_train
        and c.trainer.test_freq<0 and c.trainer.save_freq<0 and c.reward_model.search_cost_lambda==0
        and a.actor.use_kl_loss and a.actor.state_masking and c.algorithm.adv_estimator=='grpo'
        and c.algorithm.gamma==1 and c.trainer.seed==42 and cfg['refresh']==200
        and c.data.train_files==str(ROOT.parent/'shared/datasets/search_r1/nq_search/train.parquet')):
        raise ValueError('protocol mismatch')
    if mode=='smoke' and cfg['alpha'] is not None:
        raise ValueError('smoke must calibrate using train only')
    if not (ROOT/'reports/cpu.log').is_file() or '\nOK\n' not in (ROOT/'reports/cpu.log').read_text():
        raise RuntimeError('no passing CPU tests')


def resolve(run,cfg):
    c=OmegaConf.load(ROOT/'configs/a1.yaml')
    a=c.actor_rollout_ref
    a.model.path=str(BASE)
    a.actor.ppo_mini_batch_size=cfg['prompts']*5
    a.actor.ppo_micro_batch_size=a.ref.log_prob_micro_batch_size=a.rollout.log_prob_micro_batch_size=8*cfg['micro_per_gpu']
    a.actor.optim.total_training_steps=1006
    c.data.train_batch_size=cfg['prompts']
    c.data.train_files=str(ROOT.parent/'shared/datasets/search_r1/nq_search/train.parquet')
    c.data.train_data_num=cfg['prompts']*cfg['updates'] if cfg['mode'] in ('smoke','verification') else None
    c.data.val_files=None
    c.trainer.val_before_train=c.trainer.val_after_train=False
    c.trainer.test_freq=c.trainer.save_freq=-1
    c.trainer.total_training_steps=cfg['updates']+1
    c.trainer.project_name='tips_search_r1'
    c.trainer.experiment_name=run.name
    c.trainer.default_local_dir=str(run/'checkpoints')
    c.trainer.trajectory_dir=str(run/'logs')
    c.retriever.url='http://127.0.0.1:18761/retrieve'
    c.critic.model.path=str(BASE)
    c.reward_model.model.path=str(BASE)
    return OmegaConf.to_container(c,resolve=True)

if __name__=='__main__':
    from verl.trainer.main_ppo import main
    run=checked_run(os.environ['TIPS_RUN'])
    config=OmegaConf.create(load(run/'resolved.json'))
    guard(config)
    main(config)
