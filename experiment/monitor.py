"""Cgroup-v1 sampler. File cache and working set are reported separately."""
import os,json,threading,time
from pathlib import Path
CG=Path('/sys/fs/cgroup')
GIB=1024**3


def sample():
    mem=CG/'memory'
    stat=dict((k,int(v)) for k,v in (s.split() for s in (mem/'memory.stat').read_text().splitlines()))
    cur=int((mem/'memory.usage_in_bytes').read_text())
    return dict(t=time.time(),usage=cur,rss=stat['total_rss'],cache=stat['total_cache'],
                working=cur-stat['total_inactive_file'],shmem=stat.get('total_shmem'),
                failcnt=int((mem/'memory.failcnt').read_text()),
                cpu_ns=int((CG/'cpuacct/cpuacct.usage').read_text()))


def monitor(run,stop):
    last=sample()
    with (run/'resources.jsonl').open('a') as f:
        while not stop.wait(2):
            x=sample()
            x['cpu_cores']=(x['cpu_ns']-last['cpu_ns'])/1e9/(x['t']-last['t'])
            f.write(json.dumps(x)+'\n')
            f.flush()
            last=x
