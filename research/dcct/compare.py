"""Check semantic comparability of two sets of runs. No fitting or threshold selection."""
import json,sys,hashlib
from pathlib import Path
def keyed(path):
    out={}
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            k=r.get('circuit',''),r.get('key'),json.dumps(r.get('disconnected'),sort_keys=True)
            assert k not in out
            out[k]=r
    return out
if __name__=='__main__':
    for i in range(1,len(sys.argv),2):
        a,b=map(Path,sys.argv[i:i+2])
        x,y=keyed(a),keyed(b)
        print(a,b,len(x),len(y),'identical content by intervention',x==y)
        if x!=y:sys.exit(1)
