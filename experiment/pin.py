"""Validate relocation against historical manifests and create a content-addressed asset lock."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'shared/datasets/search_r1'
OLD=ROOT.parent/'search_agent_rl'
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    records={}
    def record(p,expected=None):
        digest=sha(p)
        assert expected is None or digest==expected,(p.name,digest,expected)
        records[p.relative_to(ROOT.parent).as_posix()]=dict(sha256=digest,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
        print(p.name,digest,flush=True)
        return digest
    rev={}
    for key,expected in [('Qwen2.5-3B','3aab1f1954e9cc14eb9509a215f9e5ca08227a9b'),('e5-base-v2','f52bf8ec8c7124536f0efb74aca902b2995e5bcd')]:
        d=ROOT.parent/'shared/models'/key
        meta=json.loads((d/'download_manifest.json').read_text())
        assert meta['revision']==expected and meta['status']=='done'
        rev[key]=expected
        for name,item in meta['files'].items():
            assert Path(name).name==name
            record(d/name,item.get('publisher_sha256') or item['sha256'])
    reference=json.loads((ROOT/'configs/assets.reference.json').read_text())
    for name,expected in reference['files'].items():
        if name not in records:
            record(ROOT.parent/name,expected['sha256'])
    if set(records)!=set(reference['files']):
        raise ValueError('unexpected assets')
    for name,item in records.items():
        expected=reference['files'][name]
        if item['bytes']!=expected['bytes'] or item['sha256']!=expected['sha256']:
            raise ValueError('asset mismatch: '+name)
    if not __debug__:
        raise RuntimeError('assertions required')
    rev['corpus']=json.loads((DATA/'corpus/download_manifest.json').read_text())['revision']
    p=DATA/'index/e5_hnsw64/e5_HNSW64.index'
    meta=json.loads((p.parent/'download_manifest.json').read_text())
    rev['index']=meta['revision']
    assert meta['status']=='done' and rev['index']=='94f3f2befbca1120d342b274b21237b86725b18c'
    assert records[p.relative_to(ROOT.parent).as_posix()]['sha256']==meta['assembled_index']['sha256']
    rev.update(tokenizer=rev['Qwen2.5-3B'],tips_audit='c8687e37cf899f7c20234ca666e616ef9f39be72',search_r1_record='598e61bd1d36895726d28a8d06b3a15bed19f5d3',nq_record='bcafb8dd07d453be3cbeeeb3f78be1841bddf92c')
    assert rev==reference['revisions']
    lock=ROOT/'configs/assets.lock.json'
    result=dict(revisions=rev,files=records)
    if lock.exists():
        assert json.loads(lock.read_text())==result
    else:
        with lock.open('x') as f:json.dump(result,f,indent=2)
if __name__=='__main__':main()
