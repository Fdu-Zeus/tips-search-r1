"""Explicit, single-use recovery of the pinned step-600 checkpoint."""
import sys,socket
from bridge import plan,fresh,check_code,clean_boundary,STORE
from pipeline import continue_training
from run import free_gpus
from tips.lineage import ensure,CHILD_ID,CUT,read
def preview():
    fresh()
    clean_boundary()
    cfg,resolved=plan()
    ensure(read(STORE/'verified.json')['files']['checkpoints']['commit.json'],'copy receipt')
    with socket.socket() as sock:sock.bind(('127.0.0.1',18761))
    free_gpus()
    print('READY',CHILD_ID,CUT,cfg['commit'],flush=True)
    return cfg['commit']
if __name__=='__main__':
    code=preview()
    if sys.argv[1:]==['--resume-600',code]:continue_training(code)
    elif sys.argv[1:]!=['--preview']:raise SystemExit('Expected --preview or --resume-600 COMMIT')
