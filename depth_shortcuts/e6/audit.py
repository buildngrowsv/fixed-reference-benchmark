"""Exact token-substring leakage and repetition check. Low-memory, single CPU."""
from pathlib import Path
import hashlib, json, time, os, subprocess, sys

DOMAINS=('english','code','welsh')
LENGTHS=(513,128,64,32,16,8,4,2)
def scan(paths, queries, n):
    # Only index held-out n-grams. Match exact bytes at all aligned training
    # positions within each row. Rows are independently fed into the decoder.
    size=4*n
    offsets=range(0,4*(514-n),4)
    hits={s[i:i+size]:0 for values in queries.values() for s in values for i in offsets}
    for path in paths:
        with path.open('rb') as stream:
            for k in range(32768):
                row=stream.read(513*4)
                if len(row)!=513*4: raise ValueError(path)
                for i in offsets:
                    key=row[i:i+size]
                    if key in hits: hits[key]+=1
                if k%4096==0 and time.monotonic()>deadline: raise TimeoutError('audit budget')
    result={}
    for domain,rows in queries.items():
        result[domain]=[]
        for row in rows:
            counts=[hits[row[i:i+size]] for i in offsets]
            result[domain].append(dict(matched=sum(c>0 for c in counts),max_count=max(counts),total=len(counts)))
    return result

if __name__=='__main__':
    deadline=time.monotonic()+3600*2
    root=Path(sys.argv[1])
    hashes=json.loads((root/'hashes.json').read_text())
    rows={}
    for d in DOMAINS:
        for split in ('val','train'):
            path=root/f'{d}.{split}.u32'
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=hashes[path.name]: raise ValueError(path)
        with (root/f'{d}.val.u32').open('rb') as stream:
            rows[d]=[stream.read(513*4) for _ in range(64)]
    paths=[root/f'{d}.train.u32' for d in DOMAINS]
    report=Path('report.json')
    obj=json.loads(report.read_text()) if report.exists() else {'data':hashes,'matches':{}}
    assert obj['data']==hashes
    for n in LENGTHS:
        if str(n) in obj['matches']: continue
        if Path('PAUSE').exists() or 'AC Power' not in subprocess.check_output(['pmset','-g','batt'],text=True).splitlines()[0]:
            sys.exit('paused')
        print(time.ctime(),'checking',n,flush=True)
        res=scan(paths,rows,n)
        obj['matches'][str(n)]=res
        obj['endpoint_rows_with_match']={k:{d:sum(v['matched']>0 for v in r[16:]) for d,r in rr.items()} for k,rr in obj['matches'].items()}
        temp=report.with_suffix('.tmp')
        temp.write_text(json.dumps(obj,sort_keys=True)+'\n')
        os.replace(temp,report)
        print(n,obj['endpoint_rows_with_match'][str(n)],flush=True)
    print('complete')
