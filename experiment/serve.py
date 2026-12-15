"""Supervise one isolated local retriever. No external API, PID adoption or queue."""
import os,sys,socket,time,subprocess,threading,json,urllib.request,signal
from pathlib import Path
from monitor import monitor,sample
from pin import ROOT

def start_service(path):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',18761))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TIPS_RUN=str(path))
    return subprocess.Popen([sys.executable,'-Bu','support/dense_cpu_server.py'],env=env,
                            stdout=(path/'dense.log').open('x'),stderr=subprocess.STDOUT)

def health():
    with urllib.request.urlopen('http://127.0.0.1:18761/health',timeout=5) as r:
        x=json.load(r)
    if (x['status']!='ready' or x['index_type']!='IndexHNSWFlat' or x['documents']!=21015324
        or x['dimension']!=768 or x['encoder_device']!='cpu' or x['hnsw_upper_layer_neighbors']!=64
        or Path(x['model'])!=ROOT.parent/'shared/models/e5-base-v2'
        or Path(x['index'])!=ROOT.parent/'shared/datasets/search_r1/index/e5_hnsw64/e5_HNSW64.index'):
        raise RuntimeError('retrieval settings differ')
    return x

def close(p):
    if p.poll() is None:
        p.terminate()
        try:p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

if __name__=='__main__':
    path=ROOT/'runs'/sys.argv[1]
    if path.resolve().parent!=ROOT/'runs':raise ValueError('bad path')
    path.mkdir(exist_ok=False)
    stop=threading.Event()
    thread=threading.Thread(target=monitor,args=(path,stop))
    thread.start()
    p=None
    try:
        p=start_service(path)
        (path/'pid').write_text(str(p.pid))
        for _ in range(3600):
            if (path/'STOP').is_file():break
            if p.poll() is not None:raise RuntimeError(p.returncode)
            time.sleep(1)
    finally:
        stop.set()
        if p:close(p)
        thread.join()
