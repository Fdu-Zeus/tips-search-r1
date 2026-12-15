"""Read, validate and import a committed checkpoint without changing any source files."""
import hashlib,json,os,re,shutil,sys,time
from pathlib import Path
from pin import ROOT,sha
from run import check_assets,git_version
from tips.lineage import (PARENT_ID,CHILD_ID,PARENT_ROOT,PARENT,CHILD,VERIFICATION,
        BASE_COMMIT,TEST_SHA,CUT,no_unresolved_updates,ensure,same_recipe,read)
from tips.limits import ALPHA,approved
from results import write,evaldir
from pipeline import git
from tips.lineage import STOP_SHA,stopped_source,FIRST
from stage600 import attach,STORE

SOURCE_CONFIG='14f4e88d553738f5ff8dbe896753be97881a73a436a2b0591ecdec5e92f60280'
SOURCE_APPROVAL='73cd66462a21b2f3bf4864ecd820a6d918176b77db104b3c140105715412340e'
SERVICE=ROOT/'runs'/('retriever_'+CHILD_ID)
STATUS=PARENT_ROOT/'reports/operations'/PARENT_ID/'status.json'
REPORT=ROOT/'reports/operations'/CHILD_ID
HANDOFF=ROOT/'reports/cutover'
GATE=ROOT/'reports/authorization'/(CHILD_ID+'.json')
CPU=ROOT/'reports/cpu.log'
PREFIX=PARENT/'provenance'
VERIFY=PARENT_ROOT/'runs'/VERIFICATION/'verification.json'

def fresh():
    for p in (CHILD,GATE,REPORT,SERVICE,evaldir(CHILD),ROOT/'runs'/VERIFICATION):
        ensure(not os.path.lexists(p),'occupied destination '+str(p))

def check_code():
    code=git_version()
    ensure(git('status','--porcelain')=='' and git('merge-base',code,BASE_COMMIT)==BASE_COMMIT,
           'unclean or unrelated code')
    return code

def evidence():
    ensure(__debug__ and Path.cwd()==ROOT and os.environ['CUDA_VISIBLE_DEVICES']=='','wrong execution context')
    ensure(sha(PARENT/'config.json')==SOURCE_CONFIG and sha(PREFIX/'approval.json')==SOURCE_APPROVAL,
           'parent provenance drift')
    proof=read(VERIFY)
    source=read(PREFIX/'approval.json')
    ensure(sha(VERIFY)==TEST_SHA==sha(PREFIX/'verification.json')==source['verification_sha']
           and proof['passed'] and proof['tests']==source['tests'] and source['passed']
           and proof['commit']==source['preflight_commit'] and source['commit']==BASE_COMMIT
           and source['formal_id']==PARENT_ID and source['source_tar_sha']==sha(PREFIX/'source.tar')
           and source['production_sha']==sha(ROOT/'configs/production.json'),'missing original preflight')
    for f in ('assets.lock.json','eval480.json','production.json'):
        ensure(sha(ROOT/'configs'/f)==sha(PREFIX/f),'fixed input changed '+f)
    ensure('\nOK\n' in CPU.read_text() and 'FAILED (' not in CPU.read_text(),'CPU tests')
    ensure(shutil.disk_usage(ROOT).free>1250*2**30 and shutil.disk_usage('/tmp').free>24*2**30,
           'storage reserve')
    check_assets()
    ensure(read(ROOT/'reports/probe_replay.json')['passed'],'archived diagnostic failed')
    return proof,source

def plan():
    from tips.launch import resolve
    proof,source=evidence()
    cfg=read(ROOT/'configs/production.json')
    cfg.update(run_id=CHILD_ID,commit=check_code(),assets=sha(ROOT/'configs/assets.lock.json'),
               revisions=check_assets()['revisions'],python=sys.version)
    same_recipe(read(PARENT/'config.json'),cfg)
    ensure((cfg['mode'],cfg['alpha'],cfg['refresh'],cfg['updates'],cfg['prompts'],cfg['rollouts'],
            cfg['micro_per_gpu'],cfg['save_every'])==('formal',ALPHA,200,1005,64,5,2,50),'protocol')
    resolved=resolve(CHILD,cfg)
    old=read(PARENT/'resolved.json')
    old['trainer'].update(experiment_name=CHILD_ID,default_local_dir=str(CHILD/'checkpoints'),
                          trajectory_dir=str(CHILD/'logs'))
    ensure(resolved==old,'resolved changes outside output locations')
    return cfg,resolved

def complete(run,step):
    row=read(run/f'transactions/{step}.json')
    path=run/'checkpoints'/str(step)
    names={'commit.json','driver.pt'}|{f'rank{r}.pt' for r in range(8)}
    ensure(path.is_dir() and not path.is_symlink() and not path.with_suffix('.partial').exists()
           and {p.name for p in path.iterdir()}==names and
           all(p.is_file() and not p.is_symlink() for p in path.iterdir()),'incomplete checkpoint')
    md=read(path/'commit.json')
    ensure(md['step']==step==row['step']==row['actual_updates']==row['actor']['actor/adam_step']
           and row['actor']['actor/optimizer_steps_this_batch']==1 and row['status']=='updated'
           and row['checkpoint_s']>0 and row['next_teacher']==md['teacher']==step==CUT and row['teacher']['version']==400
           and md['alpha']==row['alpha']==ALPHA and md['config']==sha(run/'config.json')==SOURCE_CONFIG
           and md['teacher_sha']==sha(run/f'exports/{step}/source.json') and not row.get('stop_reason')
           and row['actor']['actor/grad_norm']>0 and row['actor']['actor/param_probe_delta']>0
           and row['checkpoint_bytes']==sum(x['size'] for x in md['ranks']),'invalid checkpoint transaction')
    ensure(sorted(x['rank'] for x in md['ranks'])==list(range(8)) and all(x['adam_steps']==[step]
           and x['size']==(path/f"rank{x['rank']}.pt").stat().st_size>0
           and re.fullmatch('[a-f0-9]{64}',x['digest']) for x in md['ranks'])
           and md['driver']==sha(path/'driver.pt'),'incomplete optimizer or driver')
    return md

def clean_boundary():
    stopped_source()
    return complete(PARENT,CUT)

def prepare(code):
    cfg,resolved=plan()
    ensure(cfg['commit']==code,'different continuation')
    proof,source=evidence()
    md=clean_boundary()
    report=REPORT
    r=CHILD
    r.mkdir()
    for name in ('logs','transactions','turns','cuda','performance','exports','checkpoints','analysis','provenance'):
        (r/name).mkdir()
    write(r/'config.json',cfg)
    write(r/'resolved.json',resolved)
    attach(r)
    shutil.copyfile(STORE/'verified.json',report/'verified_import.json')
    shutil.copyfile(PARENT/'STOP_REASON.json',report/'prior_stop_608.json')
    shutil.copyfile(PARENT/'provenance/lineage.json',report/'prior_lineage.json')
    shutil.copyfile(PARENT_ROOT/'reports/operations'/PARENT_ID/'status.json',report/'prior_status.json')
    shutil.copyfile(ROOT/'reports/probe_replay.json',report/'probe_replay.json')
    for i in range(1,CUT+1):
        f=Path('transactions')/f'{i}.json'
        shutil.copy2(PARENT/f,r/f)
        ensure(sha(PARENT/f)==sha(r/f),'transaction copy')
    no_unresolved_updates(r,CUT)
    clean_boundary()
    v=ROOT/'runs'/VERIFICATION
    v.mkdir()
    shutil.copyfile(VERIFY,v/'verification.json')
    (v/'ORIGIN.txt').write_text(f'Original preflight evidence at {VERIFY}\nSHA-256 {TEST_SHA}\n')
    for name in ('assets.lock.json','eval480.json','production.json','baseline.json','scorers.json','verification.json'):
        shutil.copyfile(PREFIX/name,report/name)
    shutil.copyfile(PREFIX/'approval.json',report/'parent_approval.json')
    shutil.copyfile(CPU,report/'cpu.log')
    git('archive','--format=tar','--output='+str(report/'source.tar'),code)
    link=dict(parent=PARENT_ID,child=CHILD_ID,step=CUT,parent_config=SOURCE_CONFIG,
        parent_approval=SOURCE_APPROVAL,parent_commit=BASE_COMMIT,child_commit=code,
        child_config=sha(r/'config.json'),checkpoint=sha(r/f'checkpoints/{CUT}/commit.json'),
        parent_tx=sha(PARENT/f'transactions/{CUT}.json'),resolved_sha=sha(r/'resolved.json'),
        verification_sha=TEST_SHA,assets=cfg['assets'],parent_path=str(PARENT),initial_data_offset=CUT*cfg['prompts'],failure_sha=STOP_SHA,teacher_sha=md['teacher_sha'],
        superseded=[601,608],first_path=str(FIRST),original_lineage_sha=sha(PREFIX/'lineage.json'),
        inherited_logs_and_turns=str(PARENT),source_stop=str(PARENT/'STOP_REASON.json'),cpu_sha=sha(CPU))
    write(report/'lineage.json',link)
    shutil.copytree(report,r/'provenance',ignore=shutil.ignore_patterns('events.jsonl','status.json','*.writing'),
                    dirs_exist_ok=True)
    gate=dict(formal_id=CHILD_ID,passed=proof['passed'],tests=proof['tests'],commit=code,assets=cfg['assets'],
         production_sha=source['production_sha'],verification_sha=TEST_SHA,verification_id=VERIFICATION,
         preflight_commit=proof['commit'],created_unix=time.time(),source_tar_sha=sha(report/'source.tar'),
         lineage_sha=sha(r/'provenance/lineage.json'),mode='Continuation only from parent step 600. Inherited preflight.',
         alpha=ALPHA,refresh=200)
    GATE.parent.mkdir(parents=True,exist_ok=True)
    with GATE.open('x') as out:json.dump(gate,out,indent=2)
    approved(r,cfg)
    for d in (report,r/'provenance'):shutil.copyfile(GATE,d/'approval.json')
    return code
