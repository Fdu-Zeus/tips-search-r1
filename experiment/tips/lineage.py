"""A single explicitly pinned parent and a single optimizer boundary."""
from pin import ROOT,sha
import json

FIRST=ROOT.parent/'tips_search_r1/runs/tips_grpo_b64_20261212_v1'
PARENT_ID='tips_grpo_b64_20261213_c100'
CHILD_ID='tips_grpo_b64_20261214_c600'
BASE_COMMIT='b28f359f43679966a6b76af5521b748cda3c8abd'
CUT=600
PARENT_ROOT=ROOT.parent/'tips_search_r1_perf'
STOP_SHA='3fe99fc57453bf232fa5fe55b7c16e8cb53e928e57bc21c5c63a446729144f05'
CK_SHA='44bcfd433f961271c43e1992e348b02b2f7708f348cf2dfa4a2434e6c67989b8'
PARENT=PARENT_ROOT/'runs'/PARENT_ID
CHILD=ROOT/'runs'/CHILD_ID
VERIFICATION='verify_b64_20261212_v2'
TEST_SHA='f20d10397ef6dfcaa156d698bb3f7a2b65b8c56147a86dcce0aa2810d1f0e0e9'
def read(p):
    return json.loads(p.read_text())

def ensure(ok,msg):
    if not ok:raise ValueError(msg)

def no_unresolved_updates(run,last):
    tx=run/'transactions'
    ensure({p.name for p in tx.iterdir()}=={str(i)+'.json' for i in range(1,last+1)},
           'missing, new or uncommitted transaction')
    for i in range(1,last+1):
        row=read(tx/f'{i}.json')
        ensure(row.get('status')=='updated' and row['step']==i==row['actual_updates']
               and row['actor']['actor/adam_step']==i and row['actor']['actor/optimizer_steps_this_batch']==1
               and not row.get('stop_reason') and 'next_teacher' in row,'uncommitted transaction')
    ensure(not (run/'tool_failures.jsonl').exists() and not (run/'STOP_REASON.json').exists(),'source failure')

def same_recipe(parent,child):
    fields={'run_id','commit'}
    ensure({k:v for k,v in parent.items() if k not in fields}==
           {k:v for k,v in child.items() if k not in fields},'training config change')
    ensure(parent['run_id']==PARENT_ID and child['run_id']==CHILD_ID and parent['commit']==BASE_COMMIT,
           'unexpected continuation identity')

def validate_link(run,cfg,gate):
    ensure(run==CHILD and run.resolve()==CHILD,'wrong child')
    link=run/'provenance/lineage.json'
    ensure(gate.get('lineage_sha')==sha(link),'lineage digest')
    seal=read(link)
    ensure(seal['parent']==PARENT_ID and seal['child']==CHILD_ID and seal['step']==CUT
           and seal['parent_config']==sha(PARENT/'config.json') and seal['child_config']==sha(run/'config.json')
           and seal['child_commit']==cfg['commit'] and read(run/'config.json')==cfg
           and seal['parent_approval']==sha(PARENT/'provenance/approval.json')
           and seal['checkpoint']==sha(PARENT/f'checkpoints/{CUT}/commit.json')==
               sha(run/f'checkpoints/{CUT}/commit.json')
           and seal['verification_sha']==gate['verification_sha']==TEST_SHA
           and seal['assets']==cfg['assets']==sha(ROOT/'configs/assets.lock.json')
           and seal['parent_tx']==sha(PARENT/f'transactions/{CUT}.json')
           and seal['resolved_sha']==sha(run/'resolved.json'),'version or boundary drift')
    ensure(seal['checkpoint']==CK_SHA and seal['failure_sha']==STOP_SHA and
           seal['teacher_sha']==sha(run/'exports/600/source.json')==read(run/'checkpoints/600/commit.json')['teacher_sha'],
           'unverified teacher or source')
    same_recipe(read(PARENT/'config.json'),cfg)

def source_config(run,step,current):
    if step!=CUT:return current
    gate=read(ROOT/'reports/authorization'/f'{run.name}.json')
    validate_link(run,read(run/'config.json'),gate)
    stopped_source()
    no_unresolved_updates(run,CUT)
    return sha(PARENT/'config.json')

def stopped_source():
    status=read(PARENT_ROOT/'reports/operations'/PARENT_ID/'status.json')
    ensure(status['stage']=='stopped' and status['completed']==607 and
           read(PARENT/'latest.json')==read(PARENT/'transactions/607.json') and
           sha(PARENT/'STOP_REASON.json')==sha(PARENT/'transactions/608.json')==STOP_SHA and
           read(PARENT/'STOP_REASON.json')['actual_updates']==608 and
           sha(PARENT/'checkpoints/600/commit.json')==CK_SHA and
           {p.name for p in (PARENT/'transactions').iterdir()}=={f'{i}.json' for i in range(1,609)}
           and sha(PARENT/'provenance/lineage.json')==read(PARENT/'provenance/approval.json')['lineage_sha'],
           'unexpected stop or prior run moved')

def snapshot_config(run,version):
    if run==CHILD and version==CUT:
        gate=read(ROOT/'reports/authorization'/f'{run.name}.json')
        validate_link(run,read(run/'config.json'),gate)
        return sha(PARENT/'config.json')
    return sha(run/'config.json')
