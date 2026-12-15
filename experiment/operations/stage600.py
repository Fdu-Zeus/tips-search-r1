"""Stage the only authorized parent snapshot. No source writes or parameter conversion."""
import json,os,hashlib,time
from pin import ROOT,sha
from pathlib import Path
SOURCE=ROOT.parent/'tips_search_r1_perf/runs/tips_grpo_b64_20261213_c100'
STORE=ROOT/'reports/import600'
CHECKPOINT='44bcfd433f961271c43e1992e348b02b2f7708f348cf2dfa4a2434e6c67989b8'
def copy(src,out,h):
    d=hashlib.sha256()
    with src.open('rb') as a,out.open('xb') as b:
        while chunk:=a.read(8*1024**2):
            d.update(chunk)
            if b.write(chunk)!=len(chunk):raise IOError('short copy')
        b.flush()
        os.fsync(b.fileno())
        os.posix_fadvise(b.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    if d.hexdigest()!=h or sha(out)!=h:raise RuntimeError('digest mismatch '+out.name)
    with out.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    print('verified',out.name,out.stat().st_size,flush=True)
def expected(root):
    md=root/'checkpoints/600/commit.json'
    if sha(md)!=CHECKPOINT:raise ValueError('unrecognized checkpoint')
    c=json.loads(md.read_text())
    teacher=root/'exports/600/source.json'
    if sha(teacher)!=c['teacher_sha']:raise ValueError('unrecognized teacher')
    s=json.loads(teacher.read_text())
    if not (s['config']==sha(SOURCE/'config.json')==c['config'] and
            c['step']==c['teacher']==s['step']==600 and s['source']=='updated_actor'):
        raise ValueError('source metadata')
    ranks={f"rank{x['rank']}.pt":x['digest'] for x in c['ranks'] if x['adam_steps']==[600]}
    if set(ranks)!={f'rank{i}.pt' for i in range(8)}:raise ValueError('Adam counters')
    return {'checkpoints':dict(ranks,**{'driver.pt':c['driver'],'commit.json':CHECKPOINT}),
        'exports':dict(s['files'],**{'source.json':c['teacher_sha']})}
def stage():
    files=expected(SOURCE)
    stats={}
    for kind,items in files.items():
        src=SOURCE/kind/'600'
        dst=STORE/kind/'600'
        dst.mkdir(parents=True)
        if {p.name for p in src.iterdir()}!=set(items):raise ValueError('file list')
        for name,digest in items.items():
            p=src/name
            if p.is_symlink() or not p.is_file() or p.parent!=src:raise ValueError('unexpected input')
            copy(p,dst/name,digest)
            st=(dst/name).stat()
            stats[kind+'/'+name]=[st.st_ino,st.st_size,st.st_mtime_ns]
    if expected(STORE)!=files:raise ValueError('changed during copy')
    with (STORE/'verified.json').open('x') as out:
        json.dump(dict(source=str(SOURCE),files=files,stats=stats,time=time.time()),out,indent=2)
    print('STAGING_COMPLETE',flush=True)
def attach(run):
    verified=json.loads((STORE/'verified.json').read_text())
    if not verified['files']==expected(STORE)==expected(SOURCE):raise ValueError('staged digest manifest')
    for kind,items in verified['files'].items():
        src=STORE/kind/'600'
        for name in items:
            p=src/name
            st=p.stat()
            if p.is_symlink() or verified['stats'][kind+'/'+name]!=[st.st_ino,st.st_size,st.st_mtime_ns]:
                raise ValueError('staged file changed')
        if (run/kind/'600').exists():raise FileExistsError(kind)
    for kind in verified['files']:
        (STORE/kind/'600').rename(run/kind/'600')
    if expected(run)!=verified['files']:raise ValueError('invalid import')
if __name__=='__main__':stage()
