"""A private byte-checked Wiki18 mirror, bounded reads and deterministic retrieval replay."""
import hashlib
import json
import mmap
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path
from statistics import median

from pin import ROOT, sha

GIB=2**30
SOURCE=ROOT.parent/'shared/datasets/search_r1/corpus/wiki-18.jsonl'
OFFSETS=Path(str(SOURCE)+'.offsets.u64')

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def identity(p):
    s=p.stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def discard(f):
    os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)

def mirror(directory):
    """Called once after the previous trainer and retriever have both exited."""
    lock=json.loads((ROOT/'configs/assets.lock.json').read_text())['files']
    info={}
    for src in [SOURCE,OFFSETS]:
        meta=lock[str(src.relative_to(ROOT.parent))]
        dest=directory/src.name
        key=identity(src)
        check(key[2:4]==(meta['bytes'],meta['mtime_ns']),'source changed')
        digest=hashlib.sha256()
        with src.open('rb',buffering=0) as inp,dest.open('xb',buffering=0) as out:
            while block:=inp.read(8*1024**2):
                digest.update(block)
                check(out.write(block)==len(block),'short write')
            os.fsync(out.fileno())
            discard(out)
        check(identity(src)==key and dest.stat().st_size==meta['bytes'] and
              digest.hexdigest()==meta['sha256']==sha(dest),'mirror digest')
        dest.chmod(0o400)
        with dest.open('rb') as f:discard(f)
        info[src.name]=dict(sha256=meta['sha256'],bytes=meta['bytes'])
    return info

class Corpus:
    def __init__(self,path):
        self.path=path
        self.idx=Path(str(path)+'.offsets.u64')
        self.keys=(identity(self.path),identity(self.idx))
        self.file=path.open('rb',buffering=0)
        self.offset_file=self.idx.open('rb',buffering=0)
        self.offsets=mmap.mmap(self.offset_file.fileno(),0,access=mmap.ACCESS_READ)
        self.count=len(self.offsets)//8
        self.size=path.stat().st_size
        self.reads=0
        os.posix_fadvise(self.file.fileno(),0,0,os.POSIX_FADV_RANDOM)

    def check_files(self):
        check(self.keys==(identity(self.path),identity(self.idx)),'corpus changed in place')

    def get(self,idx):
        if not 0<=idx<self.count:raise IndexError(idx)
        a=struct.unpack_from('<Q',self.offsets,idx*8)[0]
        b=struct.unpack_from('<Q',self.offsets,(idx+1)*8)[0] if idx+1<self.count else self.size
        check(0<=a<b<=self.size,'offset mismatch')
        raw=os.pread(self.file.fileno(),b-a,a)
        check(len(raw)==b-a,'short document')
        row=json.loads(raw)
        check(int(row['id'])==idx,'document ID')
        self.reads+=1
        return row

    def documents(self,neighbors,return_scores):
        self.check_files()
        docs={}
        result=[]
        for scores,indices in neighbors:
            for ss,ii in zip(scores,indices):
                matches=[]
                for score,num in zip(ss,ii):
                    i=int(num)
                    if i<0:continue
                    if i not in docs:docs[i]=self.get(i)
                    matches.append(dict(document=docs[i],score=float(score)) if return_scores else docs[i])
                result.append(matches)
        self.check_files()
        if self.reads>32768: # limit accumulation of random file pages
            discard(self.file)
            self.reads=0
        return result

    def close(self):
        self.offsets.close()
        self.offset_file.close()
        self.file.close()

def stage(outdir):
    check(shutil.disk_usage('/tmp').free>24*GIB,'scratch capacity')
    start=time.monotonic()
    cache=Path(tempfile.mkdtemp(prefix='tips_search_r1_wiki_',dir='/tmp'))
    info=mirror(cache)
    report=dict(directory=str(cache),files=info,seconds=time.monotonic()-start,host=os.uname().nodename)
    (outdir/'mirror.json').write_text(json.dumps(report,indent=2))
    return Corpus(cache/SOURCE.name),report

def archived_batches(run,step):
    # Source event order matches the HTTP list, before data-parallel rebalancing.
    groups={}
    with (run/'logs/agent_audit/retrieval_events.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if row['step']>step:break
            if row['step']==step:
                groups.setdefault(row['http_batch_latency_seconds'],[]).append(row)
    tx=json.loads((run/f'transactions/{step}.json').read_text())
    check(len(groups)==tx['posts'] and sum(map(len,groups.values()))==tx['queries'],'HTTP replay grouping')
    actions=[]
    with (run/'logs/agent_audit/action_events.jsonl').open() as f:
        for line in f:
            entry=json.loads(line)
            if entry['step']>step:break
            if entry['step']==step and entry['search_executed']:actions.append(entry)
    rows=[x for b in groups.values() for x in b]
    check(len(actions)==len(rows),'action count')
    for entry,row in zip(actions,rows):
        check(entry['trajectory_id']==row['trajectory_id'] and entry['content'].strip()==row['query'],'HTTP order')
        row['query']=entry['content']
    return list(groups.values())

def validate(search, parent, step=80):
    batches=archived_batches(parent,step)
    # No extra retrieval over the network and no training/evaluation labels used.
    def run_batch(workers):
        outputs=[]
        start=time.monotonic()
        for b in batches:
            docs,_=search([x['query'] for x in b],3,True,workers)
            outputs.extend(docs)
        return outputs,time.monotonic()-start
    run_batch(1)
    check_rows=[x['documents'] for b in batches for x in b]
    timings={1:[],2:[]}
    max_error=0.
    expected=None
    for n in [2,1,1,2]:
        rows,elapsed=run_batch(n)
        timings[n].append(elapsed)
        check(len(rows)==len(check_rows),'row count')
        if expected is None:expected=rows
        check(expected==rows,'parallel retrieval changed results or scores')
        for left,right in zip(rows,check_rows):
            check(len(left)==len(right)==3,'top-3 changed')
            for a,b in zip(left,right):
                check(a['document']==b['document'],'retrieved contents, ID or order changed')
                max_error=max(max_error,abs(a['score']-b['score']))
    check(max_error<1.e-5,'archived score mismatch')
    # Keep all CPU kernels at the same 16-query size and 8 threads; concurrency
    # is between chunks. Do not deploy a measured slowdown.
    workers=2 if median(timings[2])<=median(timings[1]) else 1
    return dict(passed=True,source_run=parent.name,step=step,queries=len(check_rows),
                documents=3*len(check_rows),max_score_error=max_error,serial_parallel_identical=True,
                timings_s=timings,chosen_workers=workers,archived_http_s=sum(b[0]['http_batch_latency_seconds'] for b in batches))
